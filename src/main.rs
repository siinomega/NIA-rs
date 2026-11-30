
mod gguf;
mod tokenizer;
pub mod utils;
pub mod backend;
pub mod inference;
mod api;

use clap::Parser;
use colored::Colorize;
use std::io;
use std::io::Write;
use std::process::exit;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use cudarc::cublas::CudaBlas;
use cudarc::driver::{CudaSlice, CudaStream};
use cudarc::driver::CudaContext;
use crate::utils::interface::*;
use inference::embedding::{rms_norm, Embedding};
use inference::lmhead::LMHead;
use crate::gguf::parse::*;
use crate::tokenizer::Tokenizer;
use crate::inference::sampler::{Sampler, SamplerConfig};
use inference::generation::ChatTemplate;
use inference::transformer::TransformerLayer;
use inference::attention::AttentionKernels;
use crate::backend::kernels::Kernels;
use crate::backend::load_data::TensorStore;
use crate::backend::modelconfig::ModelConfig;
use crate::backend::graph::GraphExecutor;

#[derive(Parser, Debug)]
struct Args {
    #[arg(short, long, value_name = "FILE")]
    model: String,
    #[arg(long)]
    full: bool,
    #[arg(long, short)]
    version: bool,
    #[arg(long, short = 'l')]
    list_tensors: bool,
    #[arg(long)]
    keys: bool,
    #[arg(short, long)]
    data: bool,
    #[arg(short, long)]
    info: bool,
    #[arg(short, long, value_name = "TENSOR")]
    tensor: Option<String>,
    #[arg(long, default_value_t = 4096)]
    ctx: usize,
    #[arg(long)]
    temp: Option<f32>,
    #[arg(short = 'k', long)]
    top_k: Option<usize>,
    #[arg(short = 'p', long)]
    top_p: Option<f32>,
    #[arg(long)]
    min_p: Option<f32>,
    #[arg(long)]
    repetition_penalty: Option<f32>,
    #[arg(long)]
    seed: Option<u64>,
}

fn main() -> io::Result<()> {
    ctrlc::set_handler(move || {
        exit(0);
    }).expect("Error setting Ctrl-C handler");

    if std::env::args().any(|arg| arg == "--help" || arg == "-h") {
        print_help();
        return Ok(());
    }

    let args = Args::parse();

    let defaults = SamplerConfig::default();
    let sampler_config = SamplerConfig {
        temperature: args.temp.unwrap_or(defaults.temperature),
        top_k: args.top_k.unwrap_or(defaults.top_k),
        top_p: args.top_p.unwrap_or(defaults.top_p),
        min_p: args.min_p.unwrap_or(defaults.min_p),
        repetition_penalty: args.repetition_penalty.unwrap_or(defaults.repetition_penalty),
        seed: args.seed.or(defaults.seed),
    };

    let mut parser = match ParseGGUF::open(&args.model) {
        Ok(parser) => parser,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            println!("{}", BANNER);
            eprintln!("\n{} {}", "Error!".red().bold(), format!("Model file not found: {}", args.model).red());
            return Ok(());
        }
        Err(error) => return Err(error),
    };

    let mut config = ModelConfig::from_gguf(&parser)?;

    if let Err(error) = parser.correct_gguf(&args.model) {
        println!("{}", BANNER);
        eprintln!("\n{} {}", "Error:".red().bold(), error);
        return Ok(());
    }

    let inspection_mode = args.tensor.is_some() || args.version || args.list_tensors || args.keys || args.data || args.info;

    if !inspection_mode {
        print_menu(&config.name);
        run_model(&mut config, &mut parser, args.ctx, sampler_config)?;
    }

    if let Some(tens) = &args.tensor {
        let _tensor = parser.load_tensor(tens, args.full, false)?;
        if !args.full {
            println!("\n{} Use --full to display full tensor DATA", "Notice !!".purple());
        }
    }

    if args.version {
        println!("{}", BANNER);
    }

    if args.list_tensors {
        let tensors = parser.read_tensor_info()?;
        if args.full {
            for ts in tensors.iter() {
                println!("{:#?}", ts);
            }
        } else {
            print_tensor_list(parser.tensor_infos());
        }
    }


    if args.keys {
        print_keys_list(&mut parser)?;
    }

    if args.info {
        println!("{}", BANNER);
        parser.basic_data()?;
    }

    if args.data {
        println!("{}", BANNER);
        for (key, value) in parser.metadata()? {
            print_value(&key, &value);
        }
    }

    Ok(())
}

struct DecodeState {
    x: CudaSlice<f32>,
    pos_gpu: CudaSlice<i32>,
    graph: Option<GraphExecutor>,
    graph_failed: bool,
}

fn forward_token(config: &ModelConfig, embedding: &Embedding, layers: &mut [TransformerLayer<'_>], stream: &Arc<CudaStream>, blas: &CudaBlas, state: &mut DecodeState, token_id: u32, pos: usize) -> io::Result<()> {
    let vector = embedding.retrieve_vector(token_id)?;
    stream.memcpy_htod(&vector, &mut state.x).map_err(io::Error::other)?;
    let pos_i = i32::try_from(pos).map_err(io::Error::other)?;
    stream.memcpy_htod(&[pos_i][..], &mut state.pos_gpu).map_err(io::Error::other)?;

    if let Some(graph) = &state.graph {
        graph.launch().map_err(io::Error::other)?;
        for layer in layers.iter_mut() {
            layer.cache_len += 1;
        }
        return Ok(());
    }

    if pos > 0 && !state.graph_failed {
        let DecodeState { x, pos_gpu, .. } = state;
        let captured = GraphExecutor::capture(stream, || {
            for layer in layers.iter_mut() {
                layer.forward(config, stream, blas, x, pos, pos_gpu)?;
            }
            Ok::<(), io::Error>(())
        });

        match captured {
            Ok(graph) => {
                graph.launch().map_err(io::Error::other)?;
                state.graph = Some(graph);
                return Ok(());
            }
            Err(e) => {
                eprintln!("{}", format!("[CUDA Graph indisponible, exécution normale : {e:?}]").yellow());
                state.graph_failed = true;
                for layer in layers.iter_mut() {
                    layer.cache_len = pos;
                }
            }
        }
    }

    for layer in layers.iter_mut() {
        layer.forward(config, stream, blas, &mut state.x, pos, &state.pos_gpu)?;
    }

    Ok(())
}
fn run_model(config: &mut ModelConfig, parser: &mut ParseGGUF, max_ctx: usize, sampler_config: SamplerConfig) -> io::Result<()> {
    let chat_template = ChatTemplate::from_gguf(parser)?;
    let tokenizer = Tokenizer::load(parser)?;
    let ctx = CudaContext::new(0).map_err(io::Error::other)?;
    unsafe { ctx.disable_event_tracking() }
    let stream = ctx.new_stream().map_err(io::Error::other)?;
    let block_count = config.block_count;
    let (done, spinner) = loading();
    let tensors = TensorStore::load_all(parser, &stream, block_count)?;
    done.store(true, Ordering::Relaxed);
    spinner.join().unwrap();
    let blas = CudaBlas::new(stream.clone()).map_err(io::Error::other)?;
    let embedding = Embedding::new(parser)?;
    let out_norm_w = tensors.get("output_norm.weight")?;

    config.context_length = config.context_length.min(max_ctx).max(1);
    let context_length = config.context_length;
    let ops = Kernels::load(&ctx)?;
    let attn_kernels = AttentionKernels::load(&ctx)?;
    let mut layers = Vec::with_capacity(block_count);

    for i in 0..block_count {
        layers.push(TransformerLayer::load(config, &tensors, i, &attn_kernels, &ops, &stream)?);
    }

    let lm_head = LMHead::load_lm(&tensors)?;
    let mut state = DecodeState {
        x: stream.alloc_zeros::<f32>(config.embedding_length).map_err(io::Error::other)?,
        pos_gpu: stream.alloc_zeros::<i32>(1).map_err(io::Error::other)?,
        graph: None,
        graph_failed: false,
    };

    let mut sampler = Sampler::load(sampler_config).map_err(|e| {
        io::Error::new(io::ErrorKind::InvalidInput, format!("Sampler initialization failed: {e:?}"))
    })?;

    let mut previous_tokens: Vec<u32> = Vec::with_capacity(context_length);
    let mut stop_ids = Vec::new();

    for key in [
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.eot_token_id",
        "tokenizer.ggml.eom_token_id",
    ] {
        match get_metadata_val(parser, key) {
            Some(GgufValue::U32(id)) => stop_ids.push(id),
            Some(GgufValue::U64(id)) => {
                stop_ids.push(u32::try_from(id).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "Token ID invalide")
                })?);
            }
            None => {}
            _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "Type de token spécial invalide")),
        }
    }

    let encode = |input: &str, first: bool, prev_answer: &str| -> io::Result<Vec<u32>> {
        let Some(template) = &chat_template else {
            return tokenizer.encode(input, first);
        };

        let prompt = template.render_user(input, first, prev_answer)?;
        let mut ids = tokenizer.encode_with_special(&prompt, false)?;

        if first && tokenizer.add_bos {
            let bos = tokenizer.bos_id.ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "BOS introuvable")
            })?;

            if ids.first().copied() != Some(bos) {
                ids.insert(0, bos);
            }
        }

        Ok(ids)
    };

    let mut pos = 0usize;
    let mut rewrite: Option<(usize, String)> = None;

    loop {
        print!("\n> ");
        io::stdout().flush()?;

        let mut input = String::new();
        if io::stdin().read_line(&mut input)? == 0 {
            break;
        }

        let input = input.trim_end_matches(&['\r', '\n'][..]);
        if input.is_empty() {
            continue;
        }

        let prev_answer = match rewrite.take() {
            Some((start, answer)) if pos > 0 => {
                pos = start;
                previous_tokens.truncate(start);
                for layer in layers.iter_mut() {
                    layer.cache_len = start;
                }
                answer
            }
            _ => String::new(),
        };

        let mut tokens = encode(input, pos == 0, &prev_answer)?;

        if pos > 0 && pos + tokens.len() >= context_length {
            eprintln!("{}", "[contexte plein : nouvelle conversation]".yellow());
            pos = 0;
            previous_tokens.clear();
            tokens = encode(input, true, "")?;
        }

        if tokens.is_empty() {
            continue;
        }

        if tokens.len() >= context_length {
            eprintln!("{}", "Prompt trop long ou contexte insuffisant".red());
            continue;
        }

        if pos == 0 {
            previous_tokens.clear();
            for layer in layers.iter_mut() {
                layer.cache_len = 0;
            }
        }

        for &token_id in &tokens {
            forward_token(config, &embedding, &mut layers, &stream, &blas, &mut state, token_id, pos)?;
            previous_tokens.push(token_id);
            pos += 1;
        }

        let final_output = rms_norm(config, &stream, &state.x, out_norm_w, &ops)?;
        let mut logits = lm_head.forward_lm(&final_output, &stream, &blas, &ops)?;
        let mut decoder = tokenizer.decoder(true, true);
        let answer_start = pos;
        let mut answer = String::new();
        let mut think_closed = false;

        print!("\n{} ", "Generated:".green().bold());
        let mut stopped = false;
        let mut thinking = false;
        let decode_start = std::time::Instant::now();
        let mut generated = 0usize;

        loop {
            if pos >= context_length {
                break;
            }

            let next_token_id = sampler.sampler(&logits, &previous_tokens).map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("Sampler error: {e:?}"))
            })?;

            if stop_ids.contains(&next_token_id) {
                stopped = true;
                break;
            }

            previous_tokens.push(next_token_id);

            let piece = decoder.push(&[next_token_id])?;
            if piece.contains("<think>") {
                thinking = true;
            }

            print!("{}", if thinking { piece.bright_black().italic() } else { piece.normal() });

            if let Some(i) = piece.find("</think>") {
                thinking = false;
                think_closed = true;
                answer.clear();
                answer.push_str(&piece[i + "</think>".len()..]);
            } else if !thinking {
                answer.push_str(&piece);
            }

            io::stdout().flush()?;

            forward_token(config, &embedding, &mut layers, &stream, &blas, &mut state, next_token_id, pos)?;
            pos += 1;
            generated += 1;

            let normalized = rms_norm(config, &stream, &state.x, out_norm_w, &ops)?;
            logits = lm_head.forward_lm(&normalized, &stream, &blas, &ops)?;
        }

        if stopped && think_closed {
            rewrite = Some((answer_start, answer.trim_start_matches('\n').to_string()));
        }

        if !stopped {
            print!("{}", format!("\n[réponse tronquée : limite {context_length} atteinte]").purple());
        }

        println!();

        let secs = decode_start.elapsed().as_secs_f64();
        if generated > 0 {
            println!("\n{}", format!("[{:.1} tok/s]", generated as f64 / secs).purple());
        }
    }

    Ok(())
}
