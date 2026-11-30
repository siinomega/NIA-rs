use std::io;
use std::sync::Arc;
use cudarc::driver::{CudaSlice, CudaStream};
use crate::gguf::parse::{ParseGGUF};
use crate::gguf::quant::QTensor;
use crate::backend::kernels::{rms_norm_gpu, Kernels};
use crate::backend::load_data::{GpuTensor, TensorStore};
use crate::backend::modelconfig::ModelConfig;

pub struct Embedding {
    table: QTensor,
}

impl Embedding {
    pub fn new(parser: &mut ParseGGUF) -> io::Result<Self> {
        Ok(Self { table: parser.load_raw("token_embd.weight")? })
    }

    pub fn retrieve_vector(&self, token_id: u32) -> io::Result<Vec<f32>> {
        let id = token_id as usize;
        if id >= self.table.rows {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("token {id} out of vocabulary ({} tokens)", self.table.rows),
            ));
        }

        let mut out = vec![0.0f32; self.table.cols];
        self.table.dequant_row(id, &mut out)?;
        Ok(out)
    }
}

pub fn rms_norm(config: &ModelConfig, stream: &Arc<CudaStream>, x: &CudaSlice<f32>, weight: &GpuTensor, ops: &Kernels) -> io::Result<CudaSlice<f32>> {
    if x.is_empty() || x.len() != weight.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Dimensions RMSNorm invalides"));
    }

    rms_norm_gpu(x, weight.as_f32()?, config.norm.rms_epsilon, stream, ops)
}

#[allow(dead_code)]
pub fn rms(tensors: &TensorStore) -> io::Result<&CudaSlice<f32>> {
    let tensor = tensors.get("blk.0.attn_norm.weight")?;
    tensor.as_f32()
}
