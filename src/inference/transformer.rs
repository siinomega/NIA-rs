use crate::backend::kernels::{add_gpu, Kernels};
use crate::backend::load_data::{GpuTensor, TensorStore};
use crate::backend::modelconfig::ModelConfig;
use crate::inference::attention::{append_kv_cache_gpu, attention_gpu, AttentionKernels, QKV};
use crate::inference::embedding::rms_norm;
use crate::inference::ffn::FFN;

use cudarc::{
    cublas::CudaBlas,
    driver::{CudaSlice, CudaStream},
};
use std::{io, sync::Arc};

pub struct TransformerLayer<'a> {
    pub qkv: QKV<'a>,
    pub wo: &'a GpuTensor,
    pub ffn: FFN<'a>,
    pub attn_norm: &'a GpuTensor,
    pub ffn_norm: &'a GpuTensor,

    pub k_cache: CudaSlice<f32>,
    pub v_cache: CudaSlice<f32>,
    pub scores: CudaSlice<f32>,
    pub cache_len: usize,

    pub kernels: &'a AttentionKernels,
    pub ops: &'a Kernels,
}

impl<'a> TransformerLayer<'a> {
    pub fn load(config: &mut ModelConfig, tensors: &'a TensorStore, layer: usize, kernels: &'a AttentionKernels, ops: &'a Kernels, stream: &Arc<CudaStream>) -> io::Result<Self> {
        let qkv = QKV::load(config, tensors, layer)?;
        let ffn = FFN::load(config, tensors, layer)?;

        let wo = tensors.get(&format!("blk.{layer}.attn_output.weight"))?;
        let attn_norm = tensors.get(&format!("blk.{layer}.attn_norm.weight"))?;
        let ffn_norm = tensors.get(&format!("blk.{layer}.ffn_norm.weight"))?;

        if config.embedding_length == 0 || qkv.head_count == 0 || qkv.head_count_kv == 0 || qkv.head_dim == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Dimensions Transformer invalides"));
        }

        let cache_capacity = config.context_length.checked_mul(qkv.head_count_kv).and_then(|n| n.checked_mul(qkv.head_dim))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Dimensions KV cache invalides"))?;
        let scores_capacity = config.context_length.checked_mul(qkv.head_count)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Dimensions scores invalides"))?;

        let k_cache = stream.alloc_zeros::<f32>(cache_capacity).map_err(io::Error::other)?;
        let v_cache = stream.alloc_zeros::<f32>(cache_capacity).map_err(io::Error::other)?;
        let scores = stream.alloc_zeros::<f32>(scores_capacity).map_err(io::Error::other)?;

        Ok(Self {
            qkv,
            wo,
            ffn,
            attn_norm,
            ffn_norm,
            k_cache,
            v_cache,
            scores,
            cache_len: 0,
            kernels,
            ops }
        )
    }


    pub fn forward(&mut self, config: &ModelConfig, stream: &Arc<CudaStream>, blas: &CudaBlas, x: &mut CudaSlice<f32>, pos: usize, pos_gpu: &CudaSlice<i32>) -> io::Result<()> {
        let embedding_length = x.len();

        if embedding_length == 0 || self.wo.len() % embedding_length != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "Dimension d'entrée invalide"));
        }

        if pos != self.cache_len {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "Position incohérente avec le KV cache"));
        }

        let y = rms_norm(config, stream, x, self.attn_norm, self.ops)?;
        let (q, k, v) = self.qkv.forward(&y, config.norm.rms_epsilon, stream, blas, self.kernels, self.ops)?;
        let (q_rot, k_rot) = self.qkv.rope(config, &q, &k, pos_gpu, stream, self.kernels)?;
        append_kv_cache_gpu(&mut self.k_cache, &mut self.v_cache, &k_rot, &v, pos, pos_gpu, self.qkv.head_count_kv, self.qkv.head_dim, stream, &self.kernels.cache_append)?;
        self.cache_len += 1;
        let attn = attention_gpu(&q_rot, &self.k_cache, &self.v_cache, &mut self.scores, self.qkv.head_count, self.qkv.head_count_kv, self.qkv.head_dim, self.cache_len, pos_gpu, stream, &self.kernels.attention)?;
        let wo_out = self.wo.dot(&attn, embedding_length, stream, blas, self.ops)?;
        add_gpu(x, &wo_out, stream, self.ops)?;
        let ffn_in = rms_norm(config, stream, x, self.ffn_norm, self.ops)?;
        let ffn_out = self.ffn.forward(&ffn_in, stream, blas, self.ops)?;
        add_gpu(x, &ffn_out, stream, self.ops)
    }
}
