use std::io;
use std::io::Error;
use crate::gguf::parse::{get_metadata_val, GgufValue, ParseGGUF};

pub struct ModelConfig {
    pub name: String,
    pub arch: String,

    pub vocab_size: usize,
    pub context_length: usize,

    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub block_count: usize,

    pub attention: AttentionConfig,
    pub rope: RopeConfig,
    pub norm: NormConfig,

    pub activation: Activation,
}

pub struct AttentionConfig {
    pub head_count: usize,
    pub head_count_kv: usize,
    pub key_length: usize,
    pub value_length: usize,
}

pub struct RopeConfig {
    pub dimension_count: usize,
    pub freq_base: f32,
    pub scaling_type: Option<String>,
    pub scaling_factor: Option<f32>,
}

pub struct NormConfig {
    pub rms_epsilon: f32,
}


pub enum Activation {
    SiLU,
    GELU,
    ReLU,
    Unknown(String),
}


impl ModelConfig {
    pub fn from_gguf(parser: &ParseGGUF) -> io::Result<Self> {
        let name = match get_metadata_val(parser, "general.name") {
            Some(GgufValue::String(v)) => v.to_string(),
            _ => return Err(Error::new(
                io::ErrorKind::InvalidData,
                "ERREUR1",
            )),
        };

        let arch = match get_metadata_val(parser, "general.architecture") {
            Some(GgufValue::String(v)) => v.to_string(),
            _ => return Err(Error::new(
                io::ErrorKind::InvalidData,
                "ERREUR2",
            )),
        };

        let vocab_size_name = format!("{}.vocab_size", arch);
        let vocab_size = match get_metadata_val(parser, &vocab_size_name) {
            Some(GgufValue::U8(v)) => v as usize,
            Some(GgufValue::U16(v)) => v as usize,
            Some(GgufValue::U32(v)) => v as usize,
            Some(GgufValue::U64(v)) => usize::try_from(v).map_err(|_| {
                Error::new(
                    io::ErrorKind::InvalidData,
                    "vocab_size dépasse la capacité de usize",
                )
            })?,
            _ => match get_metadata_val(parser, "tokenizer.ggml.tokens") {
                Some(GgufValue::Array(tokens)) => tokens.len(),
                _ => {
                    return Err(Error::new(
                        io::ErrorKind::InvalidData,
                        "Impossible de déterminer vocab_size",
                    ));
                }
            },
        };


        let context_length_name = format!("{}.context_length", &arch);
        let context_length  = match get_metadata_val(parser, &context_length_name) {
            Some(GgufValue::U8(v)) => v as usize,
            Some(GgufValue::U16(v)) => v as usize,
            Some(GgufValue::U32(v)) => v as usize,
            Some(GgufValue::U64(v)) => v as usize,
            _ => return Err(Error::new(
                io::ErrorKind::InvalidData,
                "ERREUR4",
            )),
        };
        let embedding_length_name = format!("{}.embedding_length", &arch);
        let embedding_length  = match get_metadata_val(parser, &embedding_length_name) {
            Some(GgufValue::U8(v)) => v as usize,
            Some(GgufValue::U16(v)) => v as usize,
            Some(GgufValue::U32(v)) => v as usize,
            Some(GgufValue::U64(v)) => v as usize,
            _ => return Err(Error::new(
                io::ErrorKind::InvalidData,
                "ERREUR5",
            )),
        };
        let feed_forward_length = format!("{}.feed_forward_length", &arch);
        let feed_forward_length = match get_metadata_val(parser, &feed_forward_length) {
            Some(GgufValue::U8(v)) => v as usize,
            Some(GgufValue::U16(v)) => v as usize,
            Some(GgufValue::U32(v)) => v as usize,
            Some(GgufValue::U64(v)) => v as usize,
            _ => return Err(Error::new(
                io::ErrorKind::InvalidData,
                "ERREUR6",
            )),
        };
        let block_count_name = format!("{}.block_count", &arch);
        let block_count = match get_metadata_val(parser, &block_count_name) {
            Some(GgufValue::U8(v)) => v as usize,
            Some(GgufValue::U16(v)) => v as usize,
            Some(GgufValue::U32(v)) => v as usize,
            Some(GgufValue::U64(v)) => v as usize,
            _ => return Err(Error::new(
                io::ErrorKind::InvalidData,
                "ERREUR7",
            )),
        };

        let attention = AttentionConfig::attention_config(&parser, &arch)?;
        let rope = RopeConfig::rope_config(&parser, &arch)?;
        let norm = NormConfig::norm_config(&parser, &arch)?;
        let activation = Activation::from_name(&name);

        Ok(ModelConfig {
            name,
            arch,
            vocab_size,
            context_length,
            embedding_length,
            feed_forward_length,
            block_count,
            attention,
            rope,
            norm,
            activation,
        })
    }
}

impl AttentionConfig {
    pub fn attention_config(parser: &ParseGGUF, arch: &str) -> io::Result<AttentionConfig> {
        let head_count_name = format!("{}.attention.head_count", &arch);
        let head_count = match get_metadata_val(parser, &head_count_name) {
            Some(GgufValue::U8(v)) => v as usize,
            Some(GgufValue::U16(v)) => v as usize,
            Some(GgufValue::U32(v)) => v as usize,
            Some(GgufValue::U64(v)) => v as usize,
            _ => return Err(Error::new(
                io::ErrorKind::InvalidData,
                "ERREUR8",
            )),
        };
        let head_count_kv_name = format!("{}.attention.head_count_kv", &arch);
        let head_count_kv = match get_metadata_val(parser, &head_count_kv_name) {
            Some(GgufValue::U8(v)) => v as usize,
            Some(GgufValue::U16(v)) => v as usize,
            Some(GgufValue::U32(v)) => v as usize,
            Some(GgufValue::U64(v)) => v as usize,
            _ => return Err(Error::new(
                io::ErrorKind::InvalidData,
                "ERREUR9",
            )),
        };


        let key_length_name = format!("{}.attention.key_length", arch);

        let key_length = match get_metadata_val(parser, &key_length_name) {
            Some(GgufValue::U8(v)) => v as usize,
            Some(GgufValue::U16(v)) => v as usize,
            Some(GgufValue::U32(v)) => v as usize,
            Some(GgufValue::U64(v)) => usize::try_from(v).map_err(|_| {
                Error::new(
                    io::ErrorKind::InvalidData,
                    "key_length dépasse la capacité de usize",
                )
            })?,
            _ => {
                let head_count_name = format!("{}.attention.head_count", arch);
                let embedding_length_name = format!("{}.embedding_length", arch);

                let head_count = match get_metadata_val(parser, &head_count_name) {
                    Some(GgufValue::U8(v)) => v as usize,
                    Some(GgufValue::U16(v)) => v as usize,
                    Some(GgufValue::U32(v)) => v as usize,
                    Some(GgufValue::U64(v)) => usize::try_from(v).map_err(|_| {
                        Error::new(
                            io::ErrorKind::InvalidData,
                            "head_count dépasse la capacité de usize",
                        )
                    })?,
                    _ => {
                        return Err(Error::new(
                            io::ErrorKind::InvalidData,
                            "Impossible de déterminer head_count",
                        ));
                    }
                };

                let embedding_length = match get_metadata_val(parser, &embedding_length_name) {
                    Some(GgufValue::U8(v)) => v as usize,
                    Some(GgufValue::U16(v)) => v as usize,
                    Some(GgufValue::U32(v)) => v as usize,
                    Some(GgufValue::U64(v)) => usize::try_from(v).map_err(|_| {
                        Error::new(
                            io::ErrorKind::InvalidData,
                            "embedding_length dépasse la capacité de usize",
                        )
                    })?,
                    _ => {
                        return Err(Error::new(
                            io::ErrorKind::InvalidData,
                            "Impossible de déterminer embedding_length",
                        ));
                    }
                };

                if head_count == 0 || embedding_length % head_count != 0 {
                    return Err(Error::new(
                        io::ErrorKind::InvalidData,
                        "Dimensions incompatibles pour calculer key_length",
                    ));
                }

                embedding_length / head_count
            }
        };



        let value_length_name = format!("{}.attention.value_length", arch);
        let value_length = match get_metadata_val(parser, &value_length_name) {
            Some(GgufValue::U8(v)) => v as usize,
            Some(GgufValue::U16(v)) => v as usize,
            Some(GgufValue::U32(v)) => v as usize,
            Some(GgufValue::U64(v)) => usize::try_from(v).map_err(|_| {
                Error::new(
                    io::ErrorKind::InvalidData,
                    "value_length dépasse la capacité de usize",
                )
            })?,
            _ => key_length,
        };

        Ok(AttentionConfig {
            head_count,
            head_count_kv,
            key_length,
            value_length,
        })
    }
}

impl Activation {
    pub fn from_name(name: &str) -> Self {
        match name.to_lowercase().as_str() {
            "silu" | "swish" => Activation::SiLU,
            "gelu" => Activation::GELU,
            "relu" => Activation::ReLU,
            _ => Activation::Unknown(name.to_string()),
        }
    }
}

impl NormConfig {
    pub fn norm_config(parser: &ParseGGUF, arch: &str) -> io::Result<NormConfig> {
        let rms_epsilon_name = format!("{}.attention.layer_norm_rms_epsilon", &arch);
        let rms_epsilon = match get_metadata_val(parser, &rms_epsilon_name) {
            Some(GgufValue::F32(v)) => v,
            Some(GgufValue::F64(v)) => v as f32,
            _ => return Err(Error::new(
                io::ErrorKind::InvalidData,
                "ERREURXXX",
            )),
        };
        Ok(NormConfig {
            rms_epsilon
        })
    }
}

impl RopeConfig {
    pub fn rope_config(parser: &ParseGGUF, arch: &str) -> io::Result<RopeConfig> {
        
        let dimension_count_name = format!("{}.rope.dimension_count", arch);
        let dimension_count = match get_metadata_val(parser, &dimension_count_name) {
            Some(GgufValue::U8(v)) => v as usize,
            Some(GgufValue::U16(v)) => v as usize,
            Some(GgufValue::U32(v)) => v as usize,
            Some(GgufValue::U64(v)) => usize::try_from(v).map_err(|_| {
                Error::new(
                    io::ErrorKind::InvalidData,
                    "rope.dimension_count dépasse la capacité de usize",
                )
            })?,
            _ => 0,
        };
        

        let freq_base = match get_metadata_val(parser, "rope.freq_base") {
            Some(GgufValue::F32(v)) => v,
            Some(GgufValue::F64(v)) => v as f32,
            _ => return Err(Error::new(
                io::ErrorKind::InvalidData,
                "ERREURVV",
            )),
        };

        let scaling_type_name = format!("{arch}.rope.scaling.type");
        let scaling_type = match get_metadata_val(parser, &scaling_type_name) {
            Some(GgufValue::String(v)) => Some(v),
            _ => None,
        };

        let scaling_factor_name = format!("{arch}.rope.scaling.factor");
        let scaling_factor = match get_metadata_val(parser, &scaling_factor_name) {
            Some(GgufValue::F32(v)) => Some(v),
            Some(GgufValue::F64(v)) => Some(v as f32),
            _ => None,
        };

        Ok(RopeConfig {
            dimension_count,
            freq_base,
            scaling_type,
            scaling_factor,
        })
    }
}

