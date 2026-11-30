use std::io;
use crate::gguf::parse::{GgufValue, ParseGGUF};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TemplateKind {
    Llama3,
    Qwen2,
    Qwen3,
}

pub struct ChatTemplate {
    kind: TemplateKind,
    bos: String,
}

impl ChatTemplate {
    pub fn from_gguf(parser: &ParseGGUF) -> io::Result<Option<Self>> {
        let source = match parser.get("tokenizer.chat_template") {
            None => return Ok(None),
            Some(GgufValue::String(s)) => s,
            _ => return Err(invalid("tokenizer.chat_template doit être une chaîne")),
        };

        let kind = detect_template(source)?;
        let bos = match parser.get("tokenizer.ggml.bos_token_id") {
            None => String::new(),
            Some(GgufValue::U32(id)) => lookup_token(parser, *id as usize)?,
            Some(GgufValue::U64(id)) => lookup_token(parser, usize::try_from(*id)
                .map_err(|_| invalid("BOS hors limites"))?)?,
            _ => return Err(invalid("BOS ID invalide")),
        };
        Ok(Some(Self { kind, bos }))
    }


    pub fn render_user(&self, input: &str, first: bool, prev_answer: &str) -> io::Result<String> {
        match (self.kind, first) {
            (TemplateKind::Llama3, false) => Ok(format!(
                "{prev_answer}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                input.trim()
            )),
            (TemplateKind::Qwen2 | TemplateKind::Qwen3, false) => Ok(format!(
                "{prev_answer}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                input
            )),
            (TemplateKind::Llama3, true) => Ok(format!(
                "{}<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                self.bos, input.trim()
            )),
            (TemplateKind::Qwen2, true) => Ok(format!(
                "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                input
            )),
            (TemplateKind::Qwen3, true) => Ok(format!(
                "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                input
            )),
        }
    }
}

fn lookup_token(parser: &ParseGGUF, id: usize) -> io::Result<String> {
    let tokens = match parser.get("tokenizer.ggml.tokens") {
        Some(GgufValue::Array(tokens)) => tokens,
        _ => return Err(invalid("tokenizer.ggml.tokens introuvable")),
    };
    match tokens.get(id) {
        Some(GgufValue::String(s)) => Ok(s.clone()),
        _ => Err(invalid("BOS ID absent du vocabulaire")),
    }
}


fn detect_template(source: &str) -> io::Result<TemplateKind> {
    let is_llama3 =
        source.contains("<|start_header_id|>")
            && source.contains("<|end_header_id|>")
            && (
            source.contains("<|eot_id|>")
                || source.contains("<|end_of_turn|>")
                || source.contains("<|python_tag|>")
        );

    if is_llama3 {
        return Ok(TemplateKind::Llama3);
    }
    
    let is_chatml =
        source.contains("<|im_start|>")
            && source.contains("<|im_end|>");

    if is_chatml {
        return Ok(if source.contains("<think>") { TemplateKind::Qwen3 } else { TemplateKind::Qwen2 });
    }

    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "Template Jinja GGUF non pris en charge par ce moteur std-only",
    ))
}


fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_unknown_template() {
        assert!(detect_template("{{ messages }}").is_err());
    }

    #[test]
    fn renders_llama() {
        let chat = ChatTemplate { kind: TemplateKind::Llama3, bos: "<|begin_of_text|>".into() };
        assert_eq!(chat.render_user("salut", true, "").unwrap(),
                   "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nsalut<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
        assert_eq!(chat.render_user("salut", false, "").unwrap(),
                   "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nsalut<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
    }

    #[test]
    fn renders_qwen() {
        let chat = ChatTemplate { kind: TemplateKind::Qwen2, bos: String::new() };
        let rendered = chat.render_user("salut", true, "").unwrap();
        assert!(rendered.ends_with("<|im_start|>user\nsalut<|im_end|>\n<|im_start|>assistant\n"));
        assert_eq!(chat.render_user("salut", false, "").unwrap(),
                   "<|im_end|>\n<|im_start|>user\nsalut<|im_end|>\n<|im_start|>assistant\n");
    }

    #[test]
    fn renders_qwen3() {
        assert_eq!(detect_template("<|im_start|><|im_end|><think>").unwrap(), TemplateKind::Qwen3);
        let chat = ChatTemplate { kind: TemplateKind::Qwen3, bos: String::new() };
        assert_eq!(chat.render_user("salut", true, "").unwrap(),
                   "<|im_start|>user\nsalut<|im_end|>\n<|im_start|>assistant\n");
        assert_eq!(chat.render_user("ça va", false, "Salut !").unwrap(),
                   "Salut !<|im_end|>\n<|im_start|>user\nça va<|im_end|>\n<|im_start|>assistant\n");
    }
}
