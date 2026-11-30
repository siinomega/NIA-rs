
use std::io;
use std::sync::Arc;
use cudarc::cublas::CudaBlas;
use cudarc::driver::{CudaSlice, CudaStream};
use ndarray::{Array1};
use crate::backend::kernels::Kernels;
use crate::backend::load_data::{GpuTensor, TensorStore};

pub struct LMHead<'a> {
    pub weights: &'a GpuTensor,
}

impl<'a> LMHead<'a> {
    #[allow(dead_code)]
    pub fn load_lm(tensors: &'a TensorStore) -> io::Result<Self> {
        let weights = tensors.get("output.weight")?;
        Ok(Self { weights })
    }

    pub fn forward_lm(&self, final_output: &CudaSlice<f32>, stream: &Arc<CudaStream>, blas: &CudaBlas, ops: &Kernels) -> io::Result<Array1<f32>> {
        let embedding_length = final_output.len();

        if embedding_length == 0 || self.weights.len() % embedding_length != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "Dimensions LM Head incompatibles"));
        }

        let vocab_size = self.weights.len() / embedding_length;

        let logits_gpu = self.weights.dot(final_output, vocab_size, stream, blas, ops)?;
        let logits = stream.clone_dtoh(&logits_gpu).map_err(io::Error::other)?;

        Ok(Array1::from_vec(logits))
    }
}
