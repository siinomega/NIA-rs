use std::{io::{self, Error, ErrorKind}, sync::Arc, };
use std::path::Path;
use cudarc::{driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg, }, nvrtc::compile_ptx, };
use crate::backend::kernels::{rms_norm_gpu, Kernels};
use crate::backend::load_data::{GpuTensor, TensorStore};
use crate::backend::modelconfig::ModelConfig;


pub struct AttentionKernels {
    _module: Arc<CudaModule>,

    pub add_bias: CudaFunction,
    pub rope: CudaFunction,
    pub cache_append: CudaFunction,
    pub attention: CudaFunction,
}

impl AttentionKernels {
    pub fn load(context: &Arc<CudaContext>) -> io::Result<Self> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src")
            .join("backend")
            .join("cuda")
            .join("kernels")
            .join("rope.cu");

        let src = std::fs::read_to_string(path)?;

        let ptx = compile_ptx(src)
            .map_err(|e| Error::other(format!("Compilation CUDA échouée : {e}")))?;

        let module = context
            .load_module(ptx)
            .map_err(|e| Error::other(format!("Chargement du module CUDA échoué : {e}")))?;

        let add_bias = module
            .load_function("add_bias_kernel")
            .map_err(|e| Error::other(format!("Kernel add_bias introuvable : {e}")))?;

        let rope = module
            .load_function("rope_kernel")
            .map_err(|e| Error::other(format!("Kernel RoPE introuvable : {e}")))?;

        let cache_append = module
            .load_function("cache_append_kernel")
            .map_err(|e| Error::other(format!("Kernel cache_append introuvable : {e}")))?;

        let attention = module
            .load_function("attention_kernel")
            .map_err(|e| Error::other(format!("Kernel attention introuvable : {e}")))?;

        Ok(Self {
            _module: module,
            add_bias,
            rope,
            cache_append,
            attention,
        })
    }
}


fn check_i32(value: usize, name: &str) -> io::Result<i32> {
    i32::try_from(value).map_err(|_| {
        Error::new(
            ErrorKind::InvalidInput,
            format!("{name} dépasse la limite i32"),
        )
    })
}

fn launch_config(n: usize) -> io::Result<LaunchConfig> {
    let n = u32::try_from(n).map_err(|_| {
        Error::new(ErrorKind::InvalidInput, "Taille de kernel trop grande")
    })?;

    if n == 0 {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Impossible de lancer un kernel avec zéro élément",
        ));
    }

    Ok(LaunchConfig::for_num_elems(n))
}


pub fn add_bias_gpu(output: &mut CudaSlice<f32>, bias: &CudaSlice<f32>,stream: &Arc<CudaStream>, kernel: &CudaFunction, ) -> io::Result<()> {
    if output.len() != bias.len() {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "Les dimensions du biais ne correspondent pas à la sortie",
        ));
    }

    let n = check_i32(output.len(), "Taille du biais")?;
    let cfg = launch_config(output.len())?;

    let mut builder = stream.launch_builder(kernel);

    builder.arg(output);
    builder.arg(bias);
    builder.arg(&n);

    unsafe { builder.launch(cfg) }
        .map_err(|e| Error::other(format!("Échec du kernel add_bias : {e}")))?;

    Ok(())
}


pub struct QKV<'a> {
    pub q: &'a GpuTensor,
    pub k: &'a GpuTensor,
    pub v: &'a GpuTensor,

    pub q_bias: Option<&'a GpuTensor>,
    pub k_bias: Option<&'a GpuTensor>,
    pub v_bias: Option<&'a GpuTensor>,

    pub rope_factors: Option<&'a GpuTensor>,

    pub q_norm: Option<&'a GpuTensor>,
    pub k_norm: Option<&'a GpuTensor>,

    pub head_count: usize,
    pub head_count_kv: usize,
    pub head_dim: usize,
}

impl<'a> QKV<'a> {
    pub fn load(config: &ModelConfig, tensors: &'a TensorStore, layer: usize, ) -> io::Result<Self> {
        let prefix = format!("blk.{layer}.attn_");

        let q = tensors.get(&format!("{prefix}q.weight"))
            .map_err(|e| Error::other(format!("Poids Q introuvables : {e}")))?;

        let k = tensors.get(&format!("{prefix}k.weight"))
            .map_err(|e| Error::other(format!("Poids k introuvables : {e}")))?;

        let v = tensors.get(&format!("{prefix}v.weight"))
            .map_err(|e| Error::other(format!("Poids v introuvables : {e}")))?;

        let head_count = config.attention.head_count;
        let head_count_kv = config.attention.head_count_kv;
        let embedding_length = config.embedding_length;

        if head_count == 0 || head_count_kv == 0 || embedding_length == 0 {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "Dimensions d'attention invalides",
            ));
        }

        if head_count % head_count_kv != 0 {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "head_count doit être divisible par head_count_kv",
            ));
        }

        let head_dim = if config.attention.key_length > 0 {
            config.attention.key_length
        } else {
            let denominator = head_count
                .checked_mul(embedding_length)
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    Error::new(ErrorKind::InvalidData, "Dimensions Q invalides")
                })?;

            if q.len() % denominator != 0 {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    "Impossible de déduire head_dim à partir des poids Q",
                ));
            }

            q.len() / denominator
        };

        if head_dim == 0 {
            return Err(Error::new(ErrorKind::InvalidData, "head_dim vaut zéro"));
        }

        let q_rows = head_count
            .checked_mul(head_dim)
            .ok_or_else(|| Error::new(ErrorKind::InvalidData, "Dimensions Q trop grandes"))?;

        let kv_rows = head_count_kv
            .checked_mul(head_dim)
            .ok_or_else(|| Error::new(ErrorKind::InvalidData, "Dimensions K/V trop grandes"))?;

        if q.len() != q_rows * embedding_length
            || k.len() != kv_rows * embedding_length
            || v.len() != kv_rows * embedding_length
        {
            return Err(Error::new(
                ErrorKind::InvalidData,
                format!(
                    "Dimensions Q/K/V incohérentes : Q={}, K={}, V={}, embedding={}, heads={}, kv_heads={}, head_dim={}",
                    q.len(),
                    k.len(),
                    v.len(),
                    embedding_length,
                    head_count,
                    head_count_kv,
                    head_dim
                ),
            ));
        }

        let q_bias = tensors.get_optional(&format!("{prefix}q.bias"));
        let k_bias = tensors.get_optional(&format!("{prefix}k.bias"));
        let v_bias = tensors.get_optional(&format!("{prefix}v.bias"));
        let rope_factors = tensors.get_optional("rope_freqs.weight");

        if let Some(bias) = q_bias {
            if bias.len() != q_rows {
                return Err(Error::new(ErrorKind::InvalidData, "Taille de Q bias invalide"));
            }
        }

        if let Some(bias) = k_bias {
            if bias.len() != kv_rows {
                return Err(Error::new(ErrorKind::InvalidData, "Taille de K bias invalide"));
            }
        }

        if let Some(bias) = v_bias {
            if bias.len() != kv_rows {
                return Err(Error::new(ErrorKind::InvalidData, "Taille de V bias invalide"));
            }
        }

        let q_norm = tensors.get_optional(&format!("{prefix}q_norm.weight"));
        let k_norm = tensors.get_optional(&format!("{prefix}k_norm.weight"));

        for norm in [q_norm, k_norm].into_iter().flatten() {
            if norm.len() != head_dim {
                return Err(Error::new(ErrorKind::InvalidData, "Taille de QK-norm invalide"));
            }
        }

        Ok(Self {
            q,
            k,
            v,
            q_bias,
            k_bias,
            v_bias,
            rope_factors,
            q_norm,
            k_norm,
            head_count,
            head_count_kv,
            head_dim,
        })
    }
    
    pub fn forward(&self, hidden_state: &CudaSlice<f32>, rms_epsilon: f32, stream: &Arc<CudaStream>, blas: &cudarc::cublas::CudaBlas, kernels: &AttentionKernels, ops: &Kernels, ) -> io::Result<(CudaSlice<f32>, CudaSlice<f32>, CudaSlice<f32>)> {
        let embedding_length = hidden_state.len();

        if embedding_length == 0 {
            return Err(Error::new(ErrorKind::InvalidInput, "hidden_state est vide"));
        }

        let mut q = self.q.dot(
            hidden_state,
            self.head_count * self.head_dim,
            stream,
            blas,
            ops,
        )?;

        let mut k = self.k.dot(
            hidden_state,
            self.head_count_kv * self.head_dim,
            stream,
            blas,
            ops,
        )?;

        let mut v = self.v.dot(
            hidden_state,
            self.head_count_kv * self.head_dim,
            stream,
            blas,
            ops,
        )?;

        if let Some(bias) = self.q_bias {
            add_bias_gpu(&mut q, bias.as_f32()?, stream, &kernels.add_bias)?;
        }

        if let Some(bias) = self.k_bias {
            add_bias_gpu(&mut k, bias.as_f32()?, stream, &kernels.add_bias)?;
        }

        if let Some(bias) = self.v_bias {
            add_bias_gpu(&mut v, bias.as_f32()?, stream, &kernels.add_bias)?;
        }

        // RMSNorm par tête : un groupe de head_dim éléments par tête.
        if let Some(norm) = self.q_norm {
            q = rms_norm_gpu(&q, norm.as_f32()?, rms_epsilon, stream, ops)?;
        }

        if let Some(norm) = self.k_norm {
            k = rms_norm_gpu(&k, norm.as_f32()?, rms_epsilon, stream, ops)?;
        }

        Ok((q, k, v))
    }


    pub fn rope(&self, config: &ModelConfig, q: &CudaSlice<f32>, k: &CudaSlice<f32>, pos_gpu: &CudaSlice<i32>, stream: &Arc<CudaStream>, kernels: &AttentionKernels, ) -> io::Result<(CudaSlice<f32>, CudaSlice<f32>)> {
        let arch = config.arch.as_str();

        let neox = match arch {
            "qwen2" | "qwen3" => true,
            "llama" => false,
            _ => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    format!("Architecture RoPE non prise en charge : {arch}"),
                ));
            }
        };

        let dims = if config.rope.dimension_count > 0 {
            config.rope.dimension_count
        } else {
            self.head_dim
        };

        if dims > self.head_dim || dims % 2 != 0 {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "rope.dimension_count doit être paire et ne pas dépasser head_dim",
            ));
        }

        let freq_base = config.rope.freq_base;

        let scaling_type = config.rope.scaling_type.as_deref().unwrap_or("none");

        let rope_scale = match scaling_type {
            "none" => 1.0_f32,
            "linear" => config.rope.scaling_factor.ok_or_else(|| {
                Error::new(
                    ErrorKind::InvalidData,
                    "rope.scaling_factor absent pour un scaling linéaire",
                )
            })?,
            other => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    format!("Type de scaling RoPE non pris en charge : {other}"),
                ));
            }
        };

        if rope_scale <= 0.0 || !rope_scale.is_finite() {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "rope_scale doit être positif et fini",
            ));
        }

        let q_out = apply_rope_gpu(
            q,
            self.rope_factors,
            self.head_dim,
            dims,
            pos_gpu,
            freq_base,
            rope_scale,
            neox,
            stream,
            &kernels.rope,
        )?;

        let k_out = apply_rope_gpu(
            k,
            self.rope_factors,
            self.head_dim,
            dims,
            pos_gpu,
            freq_base,
            rope_scale,
            neox,
            stream,
            &kernels.rope,
        )?;

        Ok((q_out, k_out))
    }
}


#[allow(clippy::too_many_arguments)]
fn apply_rope_gpu(input: &CudaSlice<f32>,
                  factors: Option<&GpuTensor>,
                  head_dim: usize, dims: usize,
                  pos_gpu: &CudaSlice<i32>, freq_base: f32,
                  rope_scale: f32, neox: bool,
                  stream: &Arc<CudaStream>, kernel: &CudaFunction, ) -> io::Result<CudaSlice<f32>> {
    if head_dim == 0 || input.len() % head_dim != 0 {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "Taille de Q/K incompatible avec head_dim",
        ));
    }

    if dims > head_dim || dims % 2 != 0 {
        return Err(Error::new(ErrorKind::InvalidData, "Dimensions RoPE invalides"));
    }

    let n = check_i32(input.len(), "Taille de RoPE")?;
    let head_dim_i = check_i32(head_dim, "head_dim")?;
    let dims_i = check_i32(dims, "dims")?;
    let neox_i: i32 = if neox { 1 } else { 0 };

    let mut output = unsafe { stream.alloc::<f32>(input.len()) }
        .map_err(|e| Error::other(format!("Allocation RoPE échouée : {e}")))?;

    // Sans facteurs le kernel ne lit jamais ce pointeur : on évite une allocation par appel.
    let factors_gpu = match factors {
        Some(f) => f.as_f32()?,
        None => input,
    };

    let use_factors: i32 = if factors.is_some() { 1 } else { 0 };
    let cfg = launch_config(input.len())?;

    let mut builder = stream.launch_builder(kernel);
    
    builder.arg(&mut output);
    builder.arg(input);
    builder.arg(factors_gpu);
    builder.arg(&n);
    builder.arg(&head_dim_i);
    builder.arg(&dims_i);
    builder.arg(pos_gpu);
    builder.arg(&freq_base);
    builder.arg(&rope_scale);
    builder.arg(&neox_i);
    builder.arg(&use_factors);

    unsafe { builder.launch(cfg) }
        .map_err(|e| Error::other(format!("Échec du kernel RoPE : {e}")))?;

    Ok(output)
}

pub fn append_kv_cache_gpu(
    k_cache: &mut CudaSlice<f32>,
    v_cache: &mut CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    position: usize,
    pos_gpu: &CudaSlice<i32>,
    head_count_kv: usize,
    head_dim: usize,
    stream: &CudaStream,
    kernel: &CudaFunction,
) -> io::Result<()> {
    let kv_size = head_count_kv
        .checked_mul(head_dim)
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "Taille K/V invalide"))?;

    if kv_size == 0 || k.len() != kv_size || v.len() != kv_size {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "Les dimensions du token K/V sont incorrectes",
        ));
    }

    let start = position
        .checked_mul(kv_size)
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "Position du cache invalide"))?;

    let end = start
        .checked_add(kv_size)
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "Fin du cache invalide"))?;

    if end > k_cache.len() || end > v_cache.len() {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Capacité insuffisante du cache K/V GPU",
        ));
    }

    let kv_size_i = check_i32(kv_size, "kv_size")?;
    check_i32(position, "position")?;
    let cfg = launch_config(kv_size)?;

    let mut builder = stream.launch_builder(kernel);
    builder.arg(k_cache);
    builder.arg(v_cache);
    builder.arg(k);
    builder.arg(v);
    builder.arg(&kv_size_i);
    builder.arg(pos_gpu);

    unsafe { builder.launch(cfg) }
        .map_err(|e| Error::other(format!("Échec du kernel cache K/V : {e}")))?;

    Ok(())
}

pub fn attention_gpu(
    q: &CudaSlice<f32>,
    k_cache: &CudaSlice<f32>,
    v_cache: &CudaSlice<f32>,
    scores: &mut CudaSlice<f32>,
    head_count: usize,
    head_count_kv: usize,
    head_dim: usize,
    sequence_length: usize,
    pos_gpu: &CudaSlice<i32>,
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
) -> io::Result<CudaSlice<f32>> {
    if head_count == 0
        || head_count_kv == 0
        || head_dim == 0
        || sequence_length == 0
    {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Dimensions d'attention nulles",
        ));
    }

    if head_count % head_count_kv != 0 {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "head_count doit être divisible par head_count_kv",
        ));
    }

    let q_size = head_count
        .checked_mul(head_dim)
        .ok_or_else(|| Error::new(ErrorKind::InvalidData, "Taille de Q invalide"))?;

    let kv_size = head_count_kv
        .checked_mul(head_dim)
        .ok_or_else(|| Error::new(ErrorKind::InvalidData, "Taille K/V invalide"))?;

    let cache_size = sequence_length
        .checked_mul(kv_size)
        .ok_or_else(|| Error::new(ErrorKind::InvalidData, "Taille du cache invalide"))?;

    if q.len() != q_size {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "La taille de Q ne correspond pas aux dimensions d'attention",
        ));
    }

    if k_cache.len() < cache_size || v_cache.len() < cache_size {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "Le cache GPU est trop petit pour la séquence demandée",
        ));
    }

    let max_seq = scores.len() / head_count;

    if sequence_length > max_seq {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "Le tampon de scores est trop petit pour la séquence demandée",
        ));
    }

    let heads_i = check_i32(head_count, "head_count")?;
    let kv_heads_i = check_i32(head_count_kv, "head_count_kv")?;
    let head_dim_i = check_i32(head_dim, "head_dim")?;
    check_i32(sequence_length, "sequence_length")?;
    let max_seq_i = check_i32(max_seq, "max_seq")?;

    let mut output = stream
        .alloc_zeros::<f32>(q_size)
        .map_err(|e| Error::other(format!("Allocation attention échouée : {e}")))?;


    let cfg = LaunchConfig {
        grid_dim: (u32::try_from(head_count).map_err(Error::other)?, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    let mut builder = stream.launch_builder(kernel);
    builder.arg(q);
    builder.arg(k_cache);
    builder.arg(v_cache);
    builder.arg(&mut output);
    builder.arg(scores);
    builder.arg(&heads_i);
    builder.arg(&kv_heads_i);
    builder.arg(&head_dim_i);
    builder.arg(pos_gpu);
    builder.arg(&max_seq_i);

    unsafe { builder.launch(cfg) }
        .map_err(|e| Error::other(format!("Échec du kernel attention : {e}")))?;

    Ok(output)
}


pub fn weight_output_gpu(
    tensors: &TensorStore,
    layer: usize,
    attention_output: &CudaSlice<f32>,
    stream: &Arc<CudaStream>,
    blas: &cudarc::cublas::CudaBlas,
    ops: &Kernels,
) -> io::Result<CudaSlice<f32>> {
    let name = format!("blk.{layer}.attn_output.weight");

    let weight = tensors.get(&name)
        .map_err(|e| Error::other(format!("Poids introuvables : {name} : {e}")))?;

    if attention_output.is_empty() {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "La sortie d'attention est vide",
        ));
    }

    let rows = weight.len() / attention_output.len();

    if rows == 0 || rows * attention_output.len() != weight.len() {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "Dimensions de attn_output.weight incompatibles",
        ));
    }

    weight.dot(attention_output, rows, stream, blas, ops)
}
