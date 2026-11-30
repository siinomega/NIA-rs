use std::{collections::HashMap, io, sync::Arc};
use cudarc::cublas::{CudaBlas, Gemv, GemvConfig, sys};
use cudarc::driver::{CudaSlice, CudaStream};
use crate::backend::kernels::{gemv_f16, gemv_k, gemv_q8_0, Kernels};
use crate::gguf::parse::ParseGGUF;
use crate::gguf::quant::GgmlType;

pub struct TensorStore {
    tensors: HashMap<String, GpuTensor>,
}

pub enum GpuData {
    F32(CudaSlice<f32>),
    F16(CudaSlice<u16>),
    Q8_0 { qs: CudaSlice<u8>, d: CudaSlice<u16> },
    Q4K(CudaSlice<u8>),
    Q6K(CudaSlice<u8>),
}

pub struct GpuTensor {
    pub data: GpuData,
    pub rows: usize,
    pub cols: usize,
    pub shape: Vec<usize>,
}

impl TensorStore {
    fn load_tensor(parser: &mut ParseGGUF, stream: &Arc<CudaStream>, tensors: &mut HashMap<String, GpuTensor>, name: &str, optional: bool) -> io::Result<()> {
        let raw = match parser.load_raw(name) {
            Ok(raw) => raw,
            Err(e) if optional && e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e),
        };
        let (rows, cols) = (raw.rows, raw.cols);
        let data = match raw.dtype {
            GgmlType::Q8_0 if rows > 1 => {
                let mut qs = Vec::with_capacity(raw.data.len() / 34 * 32);
                let mut d = Vec::with_capacity(raw.data.len() / 34);
                for blk in raw.data.chunks_exact(34) {
                    d.push(u16::from_le_bytes([blk[0], blk[1]]));
                    qs.extend_from_slice(&blk[2..]);
                }
                GpuData::Q8_0 {
                    qs: stream.clone_htod(&qs).map_err(io::Error::other)?,
                    d: stream.clone_htod(&d).map_err(io::Error::other)?,
                }
            }
            GgmlType::F16 if rows > 1 => {
                let halves: Vec<u16> = raw.data.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
                GpuData::F16(stream.clone_htod(&halves).map_err(io::Error::other)?)
            }
            GgmlType::Q4_K if rows > 1 => GpuData::Q4K(stream.clone_htod(&raw.data).map_err(io::Error::other)?),
            GgmlType::Q6_K if rows > 1 => GpuData::Q6K(stream.clone_htod(&raw.data).map_err(io::Error::other)?),
            _ => GpuData::F32(stream.clone_htod(&raw.to_f32()?).map_err(io::Error::other)?),
        };
        tensors.insert(name.to_string(), GpuTensor { data, rows, cols, shape: vec![rows * cols] });
        Ok(())
    }

    pub fn load_all(parser: &mut ParseGGUF, stream: &Arc<CudaStream>, layer: usize) -> io::Result<Self> {
        let mut tensors = HashMap::new();
        for name in ["token_embd.weight", "output_norm.weight"] {
            Self::load_tensor(parser, stream, &mut tensors, name, false)?;
        }
        for name in ["output.weight", "rope_freqs.weight"] {
            Self::load_tensor(parser, stream, &mut tensors, name, true)?;
        }
        for block in 0..layer {
            for suffix in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_norm.weight", "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                let name = format!("blk.{block}.{suffix}");
                Self::load_tensor(parser, stream, &mut tensors, &name, false)?;
            }
            for suffix in ["attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_q_norm.weight", "attn_k_norm.weight"] {
                let name = format!("blk.{block}.{suffix}");
                Self::load_tensor(parser, stream, &mut tensors, &name, true)?;
            }
        }
        Ok(Self { tensors })
    }

    pub fn get(&self, name: &str) -> io::Result<&GpuTensor> {
        let key = if name == "output.weight" && !self.tensors.contains_key(name) { "token_embd.weight" } else { name };
        self.tensors.get(key).ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Tensor introuvable: {name}")))
    }

    pub fn get_optional(&self, name: &str) -> Option<&GpuTensor> {
        self.tensors.get(name)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name) || (name == "output.weight" && self.tensors.contains_key("token_embd.weight"))
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn total_bytes(&self) -> usize {
        self.tensors.values().map(GpuTensor::num_bytes).sum()
    }
}


impl GpuTensor {
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    pub fn num_bytes(&self) -> usize {
        match &self.data {
            GpuData::F32(d) => d.num_bytes(),
            GpuData::F16(d) => d.num_bytes(),
            GpuData::Q8_0 { qs, d } => qs.num_bytes() + d.num_bytes(),
            GpuData::Q4K(w) | GpuData::Q6K(w) => w.num_bytes(),
        }
    }


    pub fn as_f32(&self) -> io::Result<&CudaSlice<f32>> {
        match &self.data {
            GpuData::F32(d) => Ok(d),
            _ => Err(io::Error::new(io::ErrorKind::InvalidData, "Tenseur f32 attendu")),
        }
    }

    pub fn dot(&self, x: &CudaSlice<f32>, rows: usize, stream: &Arc<CudaStream>, blas: &CudaBlas, kernels: &Kernels) -> io::Result<CudaSlice<f32>> {
        let cols = x.len();
        if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(self.len()) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "Dimensions matvec invalides"));
        }
        match &self.data {
            GpuData::Q8_0 { qs, d } => gemv_q8_0(qs, d, x, rows, cols, stream, kernels),
            GpuData::F16(w) => gemv_f16(w, x, rows, cols, stream, kernels),
            GpuData::Q4K(w) => gemv_k(&kernels.gemv_q4_k, 144, w, x, rows, cols, stream),
            GpuData::Q6K(w) => gemv_k(&kernels.gemv_q6_k, 210, w, x, rows, cols, stream),
            GpuData::F32(w) => {
                let m = i32::try_from(cols).map_err(io::Error::other)?;
                let n = i32::try_from(rows).map_err(io::Error::other)?;
                let mut output = stream.alloc_zeros::<f32>(rows).map_err(io::Error::other)?;
                let config = GemvConfig { trans: sys::cublasOperation_t::CUBLAS_OP_T, m, n, alpha: 1.0, lda: m, incx: 1, beta: 0.0, incy: 1 };
                unsafe { blas.gemv(config, w, x, &mut output).map_err(io::Error::other)?; }
                Ok(output)
            }
        }
    }
}
