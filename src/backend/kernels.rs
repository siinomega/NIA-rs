use std::{fs, io::{self, Error, ErrorKind}, sync::Arc};
use std::path::Path;
use cudarc::{driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg}, nvrtc::compile_ptx};

const CUDA_SOURCE: &str = r#"

__device__ __forceinline__ float half_to_float(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}


extern "C" __global__ void silu_mul_kernel(
    float* gate,
    const float* up,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        float g = gate[i];
        gate[i] = g / (1.0f + expf(-g)) * up[i];
    }
}

extern "C" __global__ void add_kernel(
    float* x,
    const float* y,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        x[i] += y[i];
    }
}

"#;

const BLOCK_SIZE: u32 = 256;


pub struct Kernels {
    _module: Arc<CudaModule>,

    pub gemv_q8_0: CudaFunction,
    pub gemv_f16: CudaFunction,
    pub gemv_q4_k: CudaFunction,
    pub gemv_q6_k: CudaFunction,
    pub rms_norm: CudaFunction,
    pub silu_mul: CudaFunction,
    pub add: CudaFunction,
}

impl Kernels {
    pub fn load(context: &Arc<CudaContext>) -> io::Result<Self> {
        let ptx = compile_ptx(CUDA_SOURCE)
            .map_err(|e| Error::other(format!("Compilation CUDA échouée : {e}")))?;

        let gemv_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src")
            .join("backend")
            .join("kernels")
            .join("gemv.cu");

        let gemv_source = fs::read_to_string(&gemv_path)
            .map_err(|e| Error::other(format!(
                "Lecture de norm.cu échouée ({}): {e}",
                gemv_path.display()
            )))?;

        let norm_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src")
            .join("backend")
            .join("kernels")
            .join("norm.cu");

        let norm_source = fs::read_to_string(&norm_path)
            .map_err(|e| Error::other(format!(
                "Lecture de norm.cu échouée ({}): {e}",
                norm_path.display()
            )))?;

        let ptx_gemv = compile_ptx(&gemv_source)
            .map_err(|e| Error::other(format!("Compilation de gemv.cu échouée : {e}")))?;

        let ptx_norm = compile_ptx(&norm_source)
            .map_err(|e| Error::other(format!("Compilation de norm.cu échouée : {e}")))?;

        let module = context
            .load_module(ptx)
            .map_err(|e| Error::other(format!("Chargement du module CUDA échoué : {e}")))?;

        let gemv_module = context
            .load_module(ptx_gemv)
            .map_err(|e| Error::other(format!("Chargement de gemv.cu échoué : {e}")))?;

        let norm_module = context
            .load_module(ptx_norm)
            .map_err(|e| Error::other(format!("Chargement de norm.cu échoué : {e}")))?;

        let load = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| Error::other(format!("Kernel {name} introuvable : {e}")))
        };

        let load_gemv = |name: &str| {
            gemv_module
                .load_function(name)
                .map_err(|e| Error::other(format!("Kernel {name} introuvable : {e}")))
        };

        let load_norm = |name: &str| {
            norm_module
                .load_function(name)
                .map_err(|e| Error::other(format!("Kernel {name} introuvable : {e}")))
        };

        Ok(Self {
            gemv_q8_0: load_gemv("gemv_q8_0_kernel")?,
            gemv_f16: load_gemv("gemv_f16_kernel")?,
            gemv_q4_k: load_gemv("gemv_q4_k_kernel")?,
            gemv_q6_k: load_gemv("gemv_q6_k_kernel")?,
            rms_norm: load_norm("rms_norm_kernel")?,
            silu_mul: load("silu_mul_kernel")?,
            add: load("add_kernel")?,
            _module: module,
        })
    }
}


fn check_i32(value: usize, name: &str) -> io::Result<i32> {
    i32::try_from(value).map_err(|_| {
        Error::new(ErrorKind::InvalidInput, format!("{name} dépasse la limite i32"))
    })
}

fn grid(threads: usize) -> io::Result<LaunchConfig> {
    let blocks = threads.div_ceil(BLOCK_SIZE as usize);
    let blocks = u32::try_from(blocks)
        .ok()
        .filter(|&b| b > 0)
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "Taille de kernel invalide"))?;

    Ok(LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (BLOCK_SIZE, 1, 1),
        shared_mem_bytes: 0,
    })
}


pub fn gemv_q8_0(qs: &CudaSlice<u8>, d: &CudaSlice<u16>, x: &CudaSlice<f32>, rows: usize, cols: usize, stream: &Arc<CudaStream>, kernels: &Kernels) -> io::Result<CudaSlice<f32>> {
    if cols % 32 != 0 || qs.len() != rows * cols || d.len() != rows * (cols / 32) || x.len() != cols {
        return Err(Error::new(ErrorKind::InvalidData, "Dimensions Q8_0 invalides"));
    }

    let rows_i = check_i32(rows, "rows")?;
    let cols_i = check_i32(cols, "cols")?;
    let cfg = grid(rows * 32)?;

    let mut y = unsafe { stream.alloc::<f32>(rows) }.map_err(Error::other)?;

    let mut builder = stream.launch_builder(&kernels.gemv_q8_0);
    builder.arg(qs);
    builder.arg(d);
    builder.arg(x);
    builder.arg(&mut y);
    builder.arg(&rows_i);
    builder.arg(&cols_i);

    unsafe { builder.launch(cfg) }
        .map_err(|e| Error::other(format!("Échec du kernel gemv Q8_0 : {e}")))?;

    Ok(y)
}

pub fn gemv_f16(w: &CudaSlice<u16>, x: &CudaSlice<f32>, rows: usize, cols: usize, stream: &Arc<CudaStream>, kernels: &Kernels) -> io::Result<CudaSlice<f32>> {
    if w.len() != rows * cols || x.len() != cols {
        return Err(Error::new(ErrorKind::InvalidData, "Dimensions F16 invalides"));
    }

    let rows_i = check_i32(rows, "rows")?;
    let cols_i = check_i32(cols, "cols")?;
    let cfg = grid(rows * 32)?;

    let mut y = stream.alloc_zeros::<f32>(rows).map_err(Error::other)?;

    let mut builder = stream.launch_builder(&kernels.gemv_f16);
    builder.arg(w);
    builder.arg(x);
    builder.arg(&mut y);
    builder.arg(&rows_i);
    builder.arg(&cols_i);

    unsafe { builder.launch(cfg) }
        .map_err(|e| Error::other(format!("Échec du kernel gemv F16 : {e}")))?;

    Ok(y)
}

pub fn gemv_k(func: &CudaFunction, block_bytes: usize, w: &CudaSlice<u8>, x: &CudaSlice<f32>, rows: usize, cols: usize, stream: &Arc<CudaStream>) -> io::Result<CudaSlice<f32>> {
    if cols % 256 != 0 || w.len() != rows * (cols / 256) * block_bytes || x.len() != cols {
        return Err(Error::new(ErrorKind::InvalidData, "Dimensions K-quant invalides"));
    }

    let rows_i = check_i32(rows, "rows")?;
    let cols_i = check_i32(cols, "cols")?;
    let cfg = grid(rows * 32)?;

    let mut y = unsafe { stream.alloc::<f32>(rows) }.map_err(Error::other)?;

    let mut builder = stream.launch_builder(func);
    builder.arg(w);
    builder.arg(x);
    builder.arg(&mut y);
    builder.arg(&rows_i);
    builder.arg(&cols_i);

    unsafe { builder.launch(cfg) }
        .map_err(|e| Error::other(format!("Échec du kernel gemv K-quant : {e}")))?;

    Ok(y)
}


pub fn rms_norm_gpu(x: &CudaSlice<f32>, weight: &CudaSlice<f32>, eps: f32, stream: &Arc<CudaStream>, kernels: &Kernels) -> io::Result<CudaSlice<f32>> {
    let dim = weight.len();

    if dim == 0 || x.is_empty() || x.len() % dim != 0 {
        return Err(Error::new(ErrorKind::InvalidData, "Dimensions RMSNorm invalides"));
    }

    let groups = u32::try_from(x.len() / dim)
        .map_err(|_| Error::new(ErrorKind::InvalidInput, "Trop de groupes RMSNorm"))?;
    let dim_i = check_i32(dim, "dim")?;

    let cfg = LaunchConfig {
        grid_dim: (groups, 1, 1),
        block_dim: (BLOCK_SIZE, 1, 1),
        shared_mem_bytes: 0,
    };

    let mut out = unsafe { stream.alloc::<f32>(x.len()) }.map_err(Error::other)?;

    let mut builder = stream.launch_builder(&kernels.rms_norm);
    builder.arg(&mut out);
    builder.arg(x);
    builder.arg(weight);
    builder.arg(&dim_i);
    builder.arg(&eps);

    unsafe { builder.launch(cfg) }
        .map_err(|e| Error::other(format!("Échec du kernel RMSNorm : {e}")))?;

    Ok(out)
}

pub fn silu_mul_gpu(gate: &mut CudaSlice<f32>, up: &CudaSlice<f32>, stream: &Arc<CudaStream>, kernels: &Kernels) -> io::Result<()> {
    if gate.len() != up.len() {
        return Err(Error::new(ErrorKind::InvalidData, "Dimensions SiLU invalides"));
    }

    let n = check_i32(gate.len(), "Taille SiLU")?;
    let cfg = grid(gate.len())?;

    let mut builder = stream.launch_builder(&kernels.silu_mul);
    builder.arg(gate);
    builder.arg(up);
    builder.arg(&n);

    unsafe { builder.launch(cfg) }
        .map_err(|e| Error::other(format!("Échec du kernel SiLU : {e}")))?;

    Ok(())
}

pub fn add_gpu(x: &mut CudaSlice<f32>, y: &CudaSlice<f32>, stream: &Arc<CudaStream>, kernels: &Kernels) -> io::Result<()> {
    if x.len() != y.len() {
        return Err(Error::new(ErrorKind::InvalidData, "Dimensions du résiduel invalides"));
    }

    let n = check_i32(x.len(), "Taille du résiduel")?;
    let cfg = grid(x.len())?;

    let mut builder = stream.launch_builder(&kernels.add);
    builder.arg(x);
    builder.arg(y);
    builder.arg(&n);

    unsafe { builder.launch(cfg) }
        .map_err(|e| Error::other(format!("Échec du kernel add : {e}")))?;

    Ok(())
}
