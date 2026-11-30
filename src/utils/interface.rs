use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::{io, thread};
use std::io::Write;
use std::time::Duration;
use colored::Colorize;
use crate::gguf::parse::{GgufValue, ParseGGUF, TensorInfo};
use crate::gguf::quant::{GgmlType, QTensor};

const LABEL_WIDTH: usize = 12;
const MIN_VALUE_WIDTH: usize = 14;
const PREVIEW: usize = 50;


fn label(text: &str, width: usize) -> String {
    let styled = text.purple().bold().underline().to_string();
    let padding = width.saturating_sub(text.chars().count());
    format!("{styled}{}", " ".repeat(padding))
}

pub fn print_version() {
    println!("{}", BANNER);

    let label_width = 7;
    let value_width = 32;

    println!("┌{}┐", "─".repeat(label_width + value_width + 5));
    println!("│ {} │ {} │", format!("{:<label_width$}", "Author").purple().bold(), format!("{:<value_width$}", "sin.omega").bold());
    println!("│ {} │ {} │", format!("{:<label_width$}", "Version").purple().bold(), format!("{:<value_width$}", "v-0.01").bold());
    println!("└{}┘", "─".repeat(label_width + value_width + 5));
}

pub fn print_menu(path: &str) {
    println!("{}", BANNER);

    let label_width = 7;
    let value_width = 32;

    println!("┌{}┐", "─".repeat(label_width + value_width + 5));
    println!("│ {} │ {} │", format!("{:<label_width$}", "Model").purple().bold(), format!("{:<value_width$}", path).bold());
    println!("│ {} │ {} │", format!("{:<label_width$}", "Author").purple().bold(), format!("{:<value_width$}", "sin.omega").bold());
    println!("│ {} │ {} │", format!("{:<label_width$}", "Version").purple().bold(), format!("{:<value_width$}", "v-0.01").bold());
    println!("└{}┘", "─".repeat(label_width + value_width + 5));
}

fn print_table(rows: &[(&str, String)]) {
    let label_width = rows
        .iter()
        .map(|(name, _)| name.chars().count())
        .max()
        .unwrap_or(0)
        .max(LABEL_WIDTH);

    let value_width = rows
        .iter()
        .map(|(_, value)| value.chars().count())
        .max()
        .unwrap_or(0)
        .max(MIN_VALUE_WIDTH);

    let left = "─".repeat(label_width + 2);
    let right = "─".repeat(value_width + 2);

    println!("┌{left}┬{right}┐");

    for (name, value) in rows {
        println!(
            "│ {} │ {} │",
            label(name, label_width),
            format!("{value:<value_width$}").bold()
        );
    }

    println!("└{left}┴{right}┘");
}


fn print_count(title: &str, count: usize) {
    println!("\n{}: {}\n", title.underline().bold(), count.to_string().purple());
}

fn type_name(id: u32) -> String {
    GgmlType::from_id(id)
        .map(|t| format!("{t:?}"))
        .unwrap_or_else(|_| format!("type {id}"))
}

pub fn print_basic_data(magic: &str, version: u32, tensors: u64, metadata: u64, alignment: u64) {
    print_table(&[
        ("Magic", magic.to_string()),
        ("Version", version.to_string()),
        ("Tensors", tensors.to_string()),
        ("Metadata", metadata.to_string()),
        ("Alignment", alignment.to_string()),
    ]);
}

pub fn print_tensor(info: &TensorInfo, raw: &QTensor, data: &[f32], full: bool) {
    println!("{BANNER}");
    println!();

    print_table(&[
        ("Name", info.name.clone()),
        ("Type", format!("{:?}", raw.dtype)),
        ("Shape", format!("{:?}", info.dimensions)),
        ("Matrix", format!("{} rows x {} cols", raw.rows, raw.cols)),
        ("Elements", data.len().to_string()),
        ("Bytes", raw.data.len().to_string()),
        ("Offset", info.offset.to_string()),
        ("Data Start", (info.file_offset - info.offset).to_string()),
        ("File Offset", info.file_offset.to_string()),
    ]);

    if full || data.len() <= PREVIEW {
        println!("\n{} {:?}", "Data:".underline(), data);
    } else {
        println!(
            "\n{} {} {:?} {} More..",
            "Data","→".purple(),
            &data[..PREVIEW],
            (data.len() - PREVIEW).to_string().purple()
        );
    }
}

pub fn print_keys_list(parser: &mut ParseGGUF) -> io::Result<()> {
    println!("{}", BANNER);

    let keys = parser.keys()?;
    print_count("Total Keys", keys.len());

    let width = keys
        .iter()
        .map(|key| key.chars().count())
        .max()
        .unwrap_or(0)
        .max(LABEL_WIDTH);

    let line = "─".repeat(width + 2);

    println!("┌{line}┐");

    for key in &keys {
        println!("│ {} │", label(key, width));
    }

    println!("└{line}┘");

    Ok(())
}



pub fn print_tensor_list(tensors: &[TensorInfo]) {
    println!("{}",BANNER);
    print_count("Total Tensors", tensors.len());

    let rows: Vec<(&str, String)> = tensors
        .iter()
        .map(|t| {
            (
                t.name.as_str(),
                format!("{:<7} {:?}", type_name(t.ggml_type), t.dimensions),
            )
        })
        .collect();

    print_table(&rows);
}

pub fn loading() -> (Arc<AtomicBool>, thread::JoinHandle<()>) {
    let done = Arc::new(AtomicBool::new(false));
    let done_clone = done.clone();
    let handle = thread::spawn(move || {
        let frames = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];
        let dots = [".", "..", "..."];
        let mut i = 0;
        eprint!("\x1b[?25l");
        while !done_clone.load(Ordering::Relaxed) {
            eprint!("\r \x1b[35m{}\x1b[0m \x1b[1mLoading Model{}\x1b[0m   ",
                    frames[i % frames.len()], dots[i / 4 % dots.len()]);
            io::stderr().flush().ok();
            thread::sleep(Duration::from_millis(80));
            i += 1;
        }
        eprint!("\r{}\r\x1b[?25h", " ".repeat(25));
        io::stderr().flush().ok();
    });
    (done, handle)
}

pub fn print_value(key: &str, value: &GgufValue) {
    let key_display = format!("{}", key.purple());

    match value {
        GgufValue::Array(items) => {
            println!("  {} {} Array[{} elements]", key_display, "│".purple(), items.len().to_string().bold());
            for (i, item) in items.iter().take(5).enumerate() {
                println!("    [{i}] {item:?}");
            }
            if items.len() > 5 {
                println!("    {} ({} more)", "...".purple(), items.len() - 5);
            }
        }
        other => {
            let val = format!("{other:?}");
            if val.chars().count() > 80 {
                let shortened: String = val.chars().take(77).collect();
                println!("  {} {} {}{}", key_display, "│".purple(), shortened.bold(), "...".purple());
            } else {
                println!("  {} {} {}", key_display, "│".purple(), val.bold());
            }
        }
    }
} 

pub fn print_help() {

    println!(
        r#"{}
──────────────────────
{}
──────────────────────

A GGUF inference engine written
mostly from scratch!

{}
 NIA-rs.exe --model <FILE>
 NIA-rs.exe --model <FILE> [OPTIONS]

{}
 -m, --model <FILE>       Path to the GGUF model

{}
 -i, --info               Display model information
 -k, --keys               Display metadata keys
 -d, --data               Display metadata values
 -l, --list-tensors       List all tensors
 -t, --tensor <TENSOR>    Load a specific tensor
     --full               Display complete tensor/metadata data
     --ctx <CONTEXT>      Set the model context (default: 4096)

{}
     --temp <VALUE>       Set sampling temperature (default: 0.8)
 -k, --top-k <VALUE>      Set Top-K sampling (default: 40)
 -p, --top-p <VALUE>      Set Top-P sampling (default: 0.95)
     --min-p <VALUE>      Set Min-P sampling (default: 0.05)
     --repetition-penalty <VALUE>
                          Set repetition penalty (default: 1.0)
     --seed <VALUE>       Set random seed

{}
 -h, --help               Display this help message
 -V, --version            Display version

{}
 NIA-rs.exe -m model.gguf
 NIA-rs.exe -m model.gguf --list-tensors
 NIA-rs.exe -m model.gguf --tensor <TENSOR>
 NIA-rs.exe -m model.gguf --info
 NIA-rs.exe -m model.gguf --temp 0.7 --top-k 40
 NIA-rs.exe -m model.gguf --temp 0.8 --top-p 0.95 --min-p 0.05
"#,
        BANNER,
        "GGUF Inference Engine".purple(),
        "USAGE:".underline(),
        "MODEL:".underline(),
        "INSPECTION:".underline(),
        "GENERATION:".underline(),
        "GENERAL:".underline(),
        "EXAMPLES:".underline()
    );
}

pub const BANNER: &str = "\n
███    ██ ██  █████     ██████  ███████ 
████   ██ ██ ██   ██    ██   ██ ██      
██ ██  ██ ██ ███████    ██████  ███████ 
██  ██ ██ ██ ██   ██    ██   ██      ██ 
██   ████ ██ ██   ██ ██ ██   ██ ███████ 
                                        \n";
