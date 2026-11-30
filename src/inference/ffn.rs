use std::io;
use std::sync::Arc;
use cudarc::cublas::CudaBlas;
use cudarc::driver::{CudaSlice, CudaStream};
use crate::backend::kernels::{silu_mul_gpu, Kernels};
use crate::backend::load_data::{GpuTensor, TensorStore};
use crate::backend::modelconfig::ModelConfig;

pub struct FFN<'a> {
    pub w_gate: &'a GpuTensor,
    pub w_up: &'a GpuTensor,
    pub w_down: &'a GpuTensor,
}


impl<'a> FFN<'a> {
    pub fn load(config: &mut ModelConfig,tensors: &'a TensorStore, layer: usize) -> io::Result<Self> {
        
        let feed_forward_length = config.feed_forward_length;
        let embedding_length = config.embedding_length;

        let w_gate = tensors.get(&format!("blk.{layer}.ffn_gate.weight"))?;
        let w_up = tensors.get(&format!("blk.{layer}.ffn_up.weight"))?;
        let w_down = tensors.get(&format!("blk.{layer}.ffn_down.weight"))?;

        if w_gate.len() != feed_forward_length * embedding_length || w_up.len() != feed_forward_length * embedding_length || w_down.len() != embedding_length * feed_forward_length {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Dimensions FFN invalides"));
        }

        Ok(Self { w_gate, w_up, w_down })
    }

    pub fn forward(&self, x: &CudaSlice<f32>, stream: &Arc<CudaStream>, blas: &CudaBlas, ops: &Kernels) -> io::Result<CudaSlice<f32>> {
        let embedding_length = x.len();
        if embedding_length == 0 || self.w_gate.len() % embedding_length != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Dimensions FFN invalides"));
        }
        let feed_forward_length = self.w_gate.len() / embedding_length;
        if self.w_up.len() != self.w_gate.len() || self.w_down.len() != embedding_length * feed_forward_length {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Dimensions FFN incompatibles"));
        }

        let mut hidden = self.w_gate.dot(x, feed_forward_length, stream, blas, ops)?;
        let up = self.w_up.dot(x, feed_forward_length, stream, blas, ops)?;

        silu_mul_gpu(&mut hidden, &up, stream, ops)?;

        self.w_down.dot(&hidden, embedding_length, stream, blas, ops)
    }
}
