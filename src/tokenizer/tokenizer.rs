use crate::gguf::parse::{GgufValue, ParseGGUF};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::io;

#[path = "tokenizer_unicode.rs"]
mod unicode;
use unicode::{BPE_LETTER_RANGES, BPE_NUMBER_RANGES, BPE_PUNCTUATION_RANGES};

pub type TokenId = u32;

const NORMAL: u8 = 1;
const UNKNOWN: u8 = 2;
const CONTROL: u8 = 3;
const USER_DEFINED: u8 = 4;
const UNUSED: u8 = 5;
const BYTE: u8 = 6;

#[derive(Debug)]
enum Algorithm {
    Bpe { pre: BpePre, ignore_merges: bool },
    SentencePiece,
}

#[derive(Debug)]
pub struct Tokenizer {
    tokens: Vec<String>,
    types: Vec<u8>,
    scores: Vec<f64>,
    vocab: HashMap<String, u32>,
    merges: HashMap<String, HashMap<String, usize>>,
    byte_ids: [Option<u32>; 256],
    pieces: Vec<Vec<u8>>,
    special: TokenTrie,
    algorithm: Algorithm,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
    unknown: Option<u32>,
    pub add_bos: bool,
    pub add_eos: bool,
    add_prefix: bool,
    remove_extra_whitespaces: bool,
}

impl Tokenizer {
    pub fn load(parser: &mut ParseGGUF) -> io::Result<Self> {
        Self::from_gguf(parser)
    }

    pub fn from_gguf(parser: &ParseGGUF) -> io::Result<Self> {
        parser.version()?;
        Self::from_metadata(parser.metadata_entries())
    }

    pub fn from_metadata(entries: &[(String, GgufValue)]) -> io::Result<Self> {
        let meta = Metadata::new(entries)?;
        let model = meta
            .string("tokenizer.ggml.model")?
            .ok_or_else(|| invalid("missing tokenizer.ggml.model"))?;
        if !matches!(model, "gpt2" | "llama") {
            return Err(unsupported(format!(
                "unsupported tokenizer.ggml.model: {model}"
            )));
        }
        let tokens = meta
            .strings("tokenizer.ggml.tokens")?
            .ok_or_else(|| invalid("missing tokenizer.ggml.tokens"))?;
        if tokens.is_empty() || tokens.len() > u32::MAX as usize {
            return Err(invalid("tokenizer.ggml.tokens: invalid vocabulary size"));
        }
        let mut types = vec![NORMAL; tokens.len()];
        let explicit_types = meta.array("tokenizer.ggml.token_type")?;
        if let Some(values) = explicit_types {
            check_length("tokenizer.ggml.token_type", values.len(), tokens.len())?;
            for (id, value) in values.iter().enumerate() {
                types[id] = match value.as_u64() {
                    Some(t @ 1..=6) => t as u8,
                    _ => {
                        return Err(invalid(format!(
                            "tokenizer.ggml.token_type[{id}]: expected type 1..6"
                        )));
                    }
                };
            }
        }
        let mut scores = vec![0.0; tokens.len()]; // GGUF default: equal scores.
        if let Some(values) = meta.array("tokenizer.ggml.scores")? {
            check_length("tokenizer.ggml.scores", values.len(), tokens.len())?;
            for (id, value) in values.iter().enumerate() {
                scores[id] = match value {
                    GgufValue::F32(v) => *v as f64,
                    GgufValue::F64(v) => *v,
                    GgufValue::I32(v) => *v as f64,
                    _ => {
                        return Err(invalid(format!(
                            "tokenizer.ggml.scores[{id}]: expected a score"
                        )));
                    }
                };
                if !scores[id].is_finite() {
                    return Err(invalid(format!(
                        "tokenizer.ggml.scores[{id}]: non-finite score"
                    )));
                }
            }
        }
        let mut vocab = HashMap::with_capacity(tokens.len());
        for (id, token) in tokens.iter().enumerate() {
            // Converters may pad the vocabulary with repeated UNUSED entries.
            if types[id] == UNUSED {
                continue;
            }
            if token.is_empty() || vocab.insert(token.clone(), id as u32).is_some() {
                return Err(invalid(format!(
                    "tokenizer.ggml.tokens[{id}]: empty or duplicate token"
                )));
            }
        }
        if let Some(added) = meta.strings("tokenizer.ggml.added_tokens")? {
            for token in added {
                let id = *vocab.get(&token).ok_or_else(|| {
                    invalid(format!("added token missing from vocabulary: {token:?}"))
                })?;
                if types[id as usize] == NORMAL {
                    types[id as usize] = USER_DEFINED;
                }
            }
        }
        let bos = meta.token_id("tokenizer.ggml.bos_token_id", tokens.len())?;
        let eos = meta.token_id("tokenizer.ggml.eos_token_id", tokens.len())?;
        let mut unknown = meta.token_id("tokenizer.ggml.unknown_token_id", tokens.len())?;
        for (key, _) in entries {
            if key.starts_with("tokenizer.ggml.") && key.ends_with("_token_id") {
                if let Some(id) = meta.token_id(key, tokens.len())? {
                    if key == "tokenizer.ggml.unknown_token_id" {
                        types[id as usize] = UNKNOWN;
                    } else if types[id as usize] == NORMAL {
                        types[id as usize] = CONTROL;
                    }
                }
            }
        }
        for (id, &kind) in types.iter().enumerate() {
            if kind == UNKNOWN {
                if unknown.is_some_and(|other| other != id as u32) {
                    return Err(invalid("multiple unknown tokens in GGUF vocabulary"));
                }
                unknown = Some(id as u32);
            }
        }
        let pre_name = meta.string("tokenizer.ggml.pre")?;
        let pre = if model == "gpt2" {
            Some(BpePre::from_name(pre_name.ok_or_else(|| {
                invalid("missing tokenizer.ggml.pre: cannot determine BPE text splitting")
            })?)?)
        } else {
            None
        };
        let default_bos = model == "llama" || pre.is_some_and(BpePre::default_add_bos);
        let add_bos = meta.boolean("tokenizer.ggml.add_bos_token", default_bos)?;
        let add_eos = meta.boolean("tokenizer.ggml.add_eos_token", false)?;
        let add_prefix = meta.boolean("tokenizer.ggml.add_space_prefix", model != "gpt2")?;
        let remove_extra_whitespaces =
            meta.boolean("tokenizer.ggml.remove_extra_whitespaces", false)?;
        if add_bos && bos.is_none() {
            return Err(invalid(
                "add_bos_token requires tokenizer.ggml.bos_token_id",
            ));
        }
        if add_eos && eos.is_none() {
            return Err(invalid(
                "add_eos_token requires tokenizer.ggml.eos_token_id",
            ));
        }
        if model == "gpt2" && remove_extra_whitespaces {
            return Err(unsupported(
                "remove_extra_whitespaces is not supported for byte BPE",
            ));
        }
        let charsmap = meta.bytes("tokenizer.ggml.precompiled_charsmap")?;
        for key in [
            "tokenizer.ggml.normalizer.lowercase",
            "tokenizer.ggml.normalizer.strip_accents",
            "tokenizer.ggml.add_sep_token",
        ] {
            if meta.boolean(key, false)? {
                return Err(unsupported(format!("unsupported tokenizer option: {key}")));
            }
        }
        if model != "gpt2"
            && (!meta.boolean("tokenizer.ggml.escape_whitespaces", true)?
                || meta.boolean("tokenizer.ggml.treat_whitespace_as_suffix", false)?)
        {
            return Err(unsupported(
                "unsupported SentencePiece whitespace normalization flags",
            ));
        }
        if charsmap.as_ref().is_some_and(|v| !v.is_empty()) {
            return Err(unsupported(
                "precompiled_charsmap normalization is not implemented",
            ));
        }
        // Token kinds are authoritative. A literal <0xHH> normal token must
        // remain literal; a missing type table does not turn it into a byte.
        for (key, _) in entries {
            if (key == "tokenizer.ggml.normalizer" || key.starts_with("tokenizer.ggml.normalizer."))
                && !matches!(
                    key.as_str(),
                    "tokenizer.ggml.normalizer.lowercase"
                        | "tokenizer.ggml.normalizer.strip_accents"
                )
            {
                return Err(unsupported(format!(
                    "unsupported normalization metadata: {key}"
                )));
            }
        }
        let algorithm = match pre {
            Some(pre) => {
                let ignore_merges =
                    meta.boolean("tokenizer.ggml.ignore_merges", pre.ignore_merges())?;
                Algorithm::Bpe { pre, ignore_merges }
            }
            None => Algorithm::SentencePiece,
        };
        let mut merges: HashMap<String, HashMap<String, usize>> = HashMap::new();
        if let Some(values) = meta.strings("tokenizer.ggml.merges")? {
            for (rank, value) in values.into_iter().enumerate() {
                let (left, right) = value.split_once(' ').ok_or_else(|| {
                    invalid(format!(
                        "tokenizer.ggml.merges[{rank}]: expected two symbols"
                    ))
                })?;
                if left.is_empty() || right.is_empty() || right.contains(' ') {
                    return Err(invalid(format!(
                        "tokenizer.ggml.merges[{rank}]: malformed pair"
                    )));
                }
                merges
                    .entry(left.to_owned())
                    .or_default()
                    .entry(right.to_owned())
                    .or_insert(rank);
            }
        }
        let mut byte_ids = [None; 256];
        let mut pieces = Vec::with_capacity(tokens.len());
        let mut special = TokenTrie::default();
        let is_bpe = matches!(algorithm, Algorithm::Bpe { .. });
        for (id, token) in tokens.iter().enumerate() {
            let piece = match types[id] {
                BYTE => {
                    let byte = parse_byte_token(token).ok_or_else(|| {
                        invalid(format!("byte token {id} must be spelled <0xHH>"))
                    })?;
                    if byte_ids[byte as usize].replace(id as u32).is_some() {
                        return Err(invalid(format!("duplicate byte token for {byte}")));
                    }
                    vec![byte]
                }
                NORMAL if is_bpe => token
                    .chars()
                    .map(|c| {
                        byte_decode(c).ok_or_else(|| {
                            invalid(format!(
                                "token {id} contains a character outside the byte-BPE alphabet"
                            ))
                        })
                    })
                    .collect::<io::Result<Vec<_>>>()?,
                NORMAL => token.replace('▁', " ").into_bytes(),
                _ => token.as_bytes().to_vec(),
            };
            if is_bpe && types[id] == NORMAL && piece.len() == 1 {
                byte_ids[piece[0] as usize] = Some(id as u32);
            }
            if matches!(types[id], CONTROL | USER_DEFINED | UNKNOWN) {
                special.insert(token, id as u32);
            }
            pieces.push(piece);
        }
        vocab.retain(|_, id| types[*id as usize] == NORMAL);
        Ok(Self {
            tokens,
            types,
            scores,
            vocab,
            merges,
            byte_ids,
            pieces,
            special,
            algorithm,
            bos_id: bos,
            eos_id: eos,
            unknown,
            add_bos,
            add_eos,
            add_prefix,
            remove_extra_whitespaces,
        })
    }
    
    pub fn encode(&self, text: &str, add_special: bool) -> io::Result<Vec<u32>> {
        self.encode_impl(text, add_special, false)
    }
    #[allow(dead_code)]
    pub fn encode_with_special(&self, text: &str, add_special: bool) -> io::Result<Vec<u32>> {
        self.encode_impl(text, add_special, true)
    }

    fn encode_impl(
        &self,
        text: &str,
        add_special: bool,
        parse_special: bool,
    ) -> io::Result<Vec<u32>> {
        let mut output = Vec::new();
        if add_special && self.add_bos {
            output.push(self.bos_id.unwrap());
        }
        let mut start = 0;
        let mut cursor = 0;
        while cursor < text.len() {
            if let Some((length, id)) = self.special.longest(&text[cursor..], |id| {
                self.types[id as usize] == USER_DEFINED || parse_special
            }) {
                if start < cursor {
                    self.encode_fragment(&text[start..cursor], &mut output)?;
                }
                output.push(id);
                cursor += length;
                start = cursor;
            } else {
                cursor += text[cursor..].chars().next().unwrap().len_utf8();
            }
        }
        if start < text.len() {
            self.encode_fragment(&text[start..], &mut output)?;
        }
        if add_special && self.add_eos {
            output.push(self.eos_id.unwrap());
        }
        Ok(output)
    }

    fn encode_fragment(&self, text: &str, output: &mut Vec<u32>) -> io::Result<()> {
        match &self.algorithm {
            Algorithm::Bpe { pre, ignore_merges } => {
                let prefixed;
                let text = if self.add_prefix && !text.starts_with(' ') {
                    prefixed = format!(" {text}");
                    &prefixed
                } else {
                    text
                };
                for piece in pre.split(text) {
                    let mapped: String = piece.bytes().map(byte_encode).collect();
                    if *ignore_merges {
                        if let Some(&id) = self.vocab.get(&mapped) {
                            output.push(id);
                            continue;
                        }
                    }
                    self.merge_encode(&mapped, true, output)?;
                }
            }
            Algorithm::SentencePiece => {
                let mut normalized = if self.remove_extra_whitespaces {
                    text.split(' ')
                        .filter(|s| !s.is_empty())
                        .collect::<Vec<_>>()
                        .join(" ")
                } else {
                    text.to_owned()
                };
                if !normalized.is_empty() {
                    if self.add_prefix {
                        normalized.insert(0, ' ');
                    }
                    self.merge_encode(&normalized.replace(' ', "▁"), false, output)?;
                }
            }
        }
        Ok(())
    }

    fn merge_encode(&self, text: &str, bpe: bool, output: &mut Vec<u32>) -> io::Result<()> {
        let mut nodes: Vec<Symbol> = text
            .char_indices()
            .enumerate()
            .map(|(i, (start, c))| Symbol {
                start,
                end: start + c.len_utf8(),
                prev: i.checked_sub(1),
                next: Some(i + 1),
                alive: true,
            })
            .collect();
        if nodes.is_empty() {
            return Ok(());
        }
        nodes.last_mut().unwrap().next = None;
        let mut queue = BinaryHeap::new();
        for left in 0..nodes.len().saturating_sub(1) {
            self.queue_pair(text, &nodes, left, bpe, &mut queue);
        }
        while let Some(pair) = queue.pop() {
            let left = pair.left;
            let right = pair.right;
            if !nodes[left].alive
                || !nodes[right].alive
                || nodes[left].next != Some(right)
                || nodes[left].end != pair.middle
                || nodes[right].end != pair.end
            {
                continue;
            }
            nodes[left].end = nodes[right].end;
            nodes[left].next = nodes[right].next;
            nodes[right].alive = false;
            if let Some(next) = nodes[left].next {
                nodes[next].prev = Some(left);
            }
            if let Some(prev) = nodes[left].prev {
                self.queue_pair(text, &nodes, prev, bpe, &mut queue);
            }
            self.queue_pair(text, &nodes, left, bpe, &mut queue);
        }
        for symbol in nodes.iter().filter(|s| s.alive) {
            let piece = &text[symbol.start..symbol.end];
            if let Some(&id) = self.vocab.get(piece) {
                output.push(id);
            } else if bpe {
                let bytes: Vec<u8> = piece.chars().map(|c| byte_decode(c).unwrap()).collect();
                self.fallback(&bytes, output)?;
            } else {
                self.fallback(piece.as_bytes(), output)?;
            }
        }
        Ok(())
    }

    fn queue_pair(
        &self,
        text: &str,
        nodes: &[Symbol],
        left: usize,
        bpe: bool,
        queue: &mut BinaryHeap<Merge>,
    ) {
        let Some(right) = nodes[left].next else {
            return;
        };
        let l = &nodes[left];
        let r = &nodes[right];
        let priority = if bpe {
            let Some(rank) = self
                .merges
                .get(&text[l.start..l.end])
                .and_then(|m| m.get(&text[r.start..r.end]))
            else {
                return;
            };
            -(*rank as f64)
        } else {
            let Some(&id) = self.vocab.get(&text[l.start..r.end]) else {
                return;
            };
            self.scores[id as usize]
        };
        queue.push(Merge {
            left,
            right,
            middle: l.end,
            end: r.end,
            priority,
        });
    }

    fn fallback(&self, bytes: &[u8], output: &mut Vec<u32>) -> io::Result<()> {
        if bytes.iter().all(|b| self.byte_ids[*b as usize].is_some()) {
            output.extend(bytes.iter().map(|b| self.byte_ids[*b as usize].unwrap()));
        } else if let Some(id) = self.unknown {
            output.push(id);
        } else {
            return Err(invalid(format!(
                "vocabulary cannot encode bytes {bytes:?}: missing byte fallback and unknown token"
            )));
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> io::Result<String> {
        let mut decoder = self.decoder(skip_special, true);
        let mut text = decoder.push(ids)?;
        text.push_str(&decoder.finish()?);
        Ok(text)
    }

    pub fn decode_bytes(&self, ids: &[u32], skip_special: bool) -> io::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        for &id in ids {
            let kind = self.types.get(id as usize).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("token ID {id} outside vocabulary of {}", self.tokens.len()),
                )
            })?;
            if !skip_special || !matches!(*kind, CONTROL | UNUSED) {
                bytes.extend_from_slice(&self.pieces[id as usize]);
            }
        }
        Ok(bytes)
    }

    pub fn decoder(&self, skip_special: bool, at_sequence_start: bool) -> Decoder<'_> {
        Decoder {
            tokenizer: self,
            skip_special,
            remove_prefix: at_sequence_start
                && self.add_prefix
                && matches!(self.algorithm, Algorithm::SentencePiece),
            pending: Vec::new(),
            finished: false,
        }
    }
}

pub struct Decoder<'a> {
    tokenizer: &'a Tokenizer,
    skip_special: bool,
    remove_prefix: bool,
    pending: Vec<u8>,
    finished: bool,
}
impl Decoder<'_> {
    pub fn push(&mut self, ids: &[TokenId]) -> io::Result<String> {
        if self.finished {
            return Err(invalid("decoder already finished"));
        }
        let mut bytes = self.tokenizer.decode_bytes(ids, self.skip_special)?;
        if self.remove_prefix && !bytes.is_empty() {
            if bytes[0] == b' ' {
                bytes.remove(0);
            }
            self.remove_prefix = false;
        }
        self.pending.extend_from_slice(&bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(text) => {
                let text = text.to_owned();
                self.pending.clear();
                Ok(text)
            }
            Err(error) if error.error_len().is_none() => {
                let valid = error.valid_up_to();
                let text = std::str::from_utf8(&self.pending[..valid])
                    .unwrap()
                    .to_owned();
                self.pending.drain(..valid);
                Ok(text)
            }
            Err(error) => Err(invalid(format!("invalid UTF-8 token sequence: {error}"))),
        }
    }
    pub fn finish(&mut self) -> io::Result<String> {
        if self.finished {
            return Err(invalid("decoder already finished"));
        }
        self.finished = true;
        if self.pending.is_empty() {
            Ok(String::new())
        } else {
            Err(invalid("incomplete final UTF-8 token sequence"))
        }
    }
}

#[derive(Debug)]
struct Symbol {
    start: usize,
    end: usize,
    prev: Option<usize>,
    next: Option<usize>,
    alive: bool,
}
#[derive(Debug)]
struct Merge {
    left: usize,
    right: usize,
    middle: usize,
    end: usize,
    priority: f64,
}
impl PartialEq for Merge {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Merge {}
impl PartialOrd for Merge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Merge {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .total_cmp(&other.priority)
            .then_with(|| other.left.cmp(&self.left))
            .then_with(|| self.end.cmp(&other.end))
            .then_with(|| self.middle.cmp(&other.middle))
    }
}

#[derive(Debug, Default)]
struct TrieNode {
    children: HashMap<u8, usize>,
    token: Option<u32>,
}
#[derive(Debug)]
struct TokenTrie {
    nodes: Vec<TrieNode>,
}
impl Default for TokenTrie {
    fn default() -> Self {
        Self {
            nodes: vec![TrieNode::default()],
        }
    }
}
impl TokenTrie {
    fn insert(&mut self, text: &str, id: u32) {
        let mut node = 0;
        for b in text.bytes() {
            let next = if let Some(&next) = self.nodes[node].children.get(&b) {
                next
            } else {
                let next = self.nodes.len();
                self.nodes.push(TrieNode::default());
                self.nodes[node].children.insert(b, next);
                next
            };
            node = next;
        }
        self.nodes[node].token = Some(id);
    }
    fn longest(&self, text: &str, accept: impl Fn(u32) -> bool) -> Option<(usize, u32)> {
        let mut node = 0;
        let mut best = None;
        for (i, byte) in text.bytes().enumerate() {
            let Some(&next) = self.nodes[node].children.get(&byte) else {
                break;
            };
            node = next;
            if let Some(id) = self.nodes[node].token {
                if accept(id) {
                    best = Some((i + 1, id));
                }
            }
        }
        best
    }
}

struct Metadata<'a> {
    values: HashMap<&'a str, &'a GgufValue>,
}
impl<'a> Metadata<'a> {
    fn new(entries: &'a [(String, GgufValue)]) -> io::Result<Self> {
        let mut values = HashMap::new();
        for (key, value) in entries {
            if values.insert(key.as_str(), value).is_some() {
                return Err(invalid(format!("duplicate metadata key: {key}")));
            }
        }
        Ok(Self { values })
    }
    fn string(&self, key: &str) -> io::Result<Option<&'a str>> {
        self.values
            .get(key)
            .map(|v| {
                v.as_str()
                    .ok_or_else(|| invalid(format!("{key}: expected string")))
            })
            .transpose()
    }
    fn array(&self, key: &str) -> io::Result<Option<&'a [GgufValue]>> {
        self.values
            .get(key)
            .map(|v| {
                v.as_array()
                    .ok_or_else(|| invalid(format!("{key}: expected array")))
            })
            .transpose()
    }
    fn strings(&self, key: &str) -> io::Result<Option<Vec<String>>> {
        self.array(key)?
            .map(|values| {
                values
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        v.as_str()
                            .map(str::to_owned)
                            .ok_or_else(|| invalid(format!("{key}[{i}]: expected string")))
                    })
                    .collect()
            })
            .transpose()
    }
    fn boolean(&self, key: &str, default: bool) -> io::Result<bool> {
        self.values
            .get(key)
            .map(|v| {
                v.as_bool()
                    .ok_or_else(|| invalid(format!("{key}: expected boolean")))
            })
            .unwrap_or(Ok(default))
    }
    fn token_id(&self, key: &str, size: usize) -> io::Result<Option<u32>> {
        self.values
            .get(key)
            .map(|v| {
                let id = v
                    .as_u64()
                    .ok_or_else(|| invalid(format!("{key}: expected non-negative token ID")))?;
                if id >= size as u64 {
                    return Err(invalid(format!(
                        "{key}: token ID {id} outside vocabulary of {size}"
                    )));
                }
                Ok(id as u32)
            })
            .transpose()
    }
    fn bytes(&self, key: &str) -> io::Result<Option<Vec<u8>>> {
        self.array(key)?
            .map(|values| {
                values
                    .iter()
                    .map(|v| {
                        if let GgufValue::I8(byte) = v {
                            return Ok(*byte as u8);
                        }
                        v.as_u64()
                            .and_then(|v| u8::try_from(v).ok())
                            .ok_or_else(|| invalid(format!("{key}: expected byte array")))
                    })
                    .collect()
            })
            .transpose()
    }
}
fn check_length(key: &str, actual: usize, expected: usize) -> io::Result<()> {
    if actual != expected {
        return Err(invalid(format!(
            "{key}: {actual} entries for {expected} tokens"
        )));
    }
    Ok(())
}
fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}
fn unsupported(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, message.into())
}
fn parse_byte_token(token: &str) -> Option<u8> {
    if token.len() != 6 {
        return None;
    }
    u8::from_str_radix(token.strip_prefix("<0x")?.strip_suffix('>')?, 16).ok()
}

// GPT-2's reversible 256-byte alphabet is algorithmic, not a model vocabulary.
fn byte_encode(byte: u8) -> char {
    let value = match byte {
        b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff => byte as u32,
        0..=32 => 256 + byte as u32,
        127..=160 => 256 + 33 + byte as u32 - 127,
        173 => 256 + 67,
    };
    char::from_u32(value).unwrap()
}
fn byte_decode(c: char) -> Option<u8> {
    match c as u32 {
        33..=126 | 161..=172 | 174..=255 => Some(c as u8),
        256..=288 => Some((c as u32 - 256) as u8),
        289..=322 => Some((c as u32 - 289 + 127) as u8),
        323 => Some(173),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BpePre {
    Default,
    Gpt2,
    Qwen2,
    Llama3,
}

impl BpePre {
    fn default_add_bos(self) -> bool {
        self == Self::Llama3
    }

    fn ignore_merges(self) -> bool {
        self == Self::Llama3
    }

    fn from_name(name: &str) -> io::Result<Self> {
        match name {
            "default" => Ok(Self::Default),
            "gpt2" | "gpt-2" | "phi-2" | "mpt" | "olmo" | "jais" => Ok(Self::Gpt2),
            "qwen2" | "deepseek-r1-qwen" | "stablelm2" => Ok(Self::Qwen2),
            "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "pixtral"
            | "midm-2.0" | "lfm2" => Ok(Self::Llama3),
            _ => Err(io::Error::new(
                 io::ErrorKind::Unsupported,
                format!("Unsupported tokenizer.ggml.pre profile: {name}"),
            )),
        }
    }

    fn split<'a>(&self, text: &'a str) -> Vec<&'a str> {
        if *self == Self::Default {
            // GGUF's legacy default applies four successive regexes. It is
            // deliberately distinct from the GPT-2 profile.
            let punctuation = bpe_split_runs(text, |c| {
                bpe_in_ranges(c, BPE_PUNCTUATION_RANGES)
                    || matches!(c, '$' | '+' | '<' | '=' | '>' | '^' | '~' | '|')
            });
            return punctuation
                .into_iter()
                .flat_map(|piece| Self::Gpt2.split(piece))
                .flat_map(|piece| bpe_split_runs(piece, bpe_is_number))
                .flat_map(bpe_split_ascii_triplets)
                .collect();
        }

        let chars: Vec<(usize, char)> = text.char_indices().collect();
        let mut parts = Vec::new();
        let mut pos = 0;
        let modern = *self != Self::Gpt2;
        while pos < chars.len() {
            let start = pos;
            let c = chars[pos].1;
            let contraction = bpe_contraction_len(&chars[pos..], modern);
            if contraction > 0 {
                pos += contraction;
            } else {
                // GPT-2 permits a single ASCII space before a letter run;
                // Qwen2/Llama3 permit any non-letter/non-number except CR/LF.
                let prefix = if modern {
                    c != '\r' && c != '\n' && !bpe_is_letter(c) && !bpe_is_number(c)
                } else {
                    c == ' '
                };
                let letter_start = pos + usize::from(prefix);
                if letter_start < chars.len() && bpe_is_letter(chars[letter_start].1) {
                    pos = letter_start + 1;
                    while pos < chars.len() && bpe_is_letter(chars[pos].1) {
                        pos += 1;
                    }
                } else {
                    let number_start = pos + usize::from(!modern && c == ' ');
                    if number_start < chars.len() && bpe_is_number(chars[number_start].1) {
                        let limit = match self {
                            Self::Qwen2 => 1,
                            Self::Llama3 => 3,
                            _ => usize::MAX,
                        };
                        pos = number_start;
                        while pos < chars.len()
                            && pos - number_start < limit
                            && bpe_is_number(chars[pos].1)
                        {
                            pos += 1;
                        }
                    } else {
                        let other_start = pos + usize::from(c == ' ');
                        if other_start < chars.len() && bpe_is_other(chars[other_start].1) {
                            pos = other_start + 1;
                            while pos < chars.len() && bpe_is_other(chars[pos].1) {
                                pos += 1;
                            }
                            if modern {
                                while pos < chars.len() && matches!(chars[pos].1, '\r' | '\n') {
                                    pos += 1;
                                }
                            }
                        } else {
                            // \s*[\r\n]+ greedily ends at the last CR/LF in
                            // a whitespace run. The subsequent \s+(?!\S)
                            // leaves one whitespace for the next word.
                            let mut end = pos;
                            let mut newline_end = None;
                            while end < chars.len() && chars[end].1.is_whitespace() {
                                end += 1;
                                if matches!(chars[end - 1].1, '\r' | '\n') {
                                    newline_end = Some(end);
                                }
                            }
                            pos = if modern && newline_end.is_some() {
                                newline_end.unwrap()
                            } else if end < chars.len() && end - start > 1 {
                                end - 1
                            } else {
                                end.max(start + 1)
                            };
                        }
                    }
                }
            }
            let byte_end = chars.get(pos).map_or(text.len(), |entry| entry.0);
            parts.push(&text[chars[start].0..byte_end]);
        }
        parts
    }
}

fn bpe_contraction_len(chars: &[(usize, char)], case_insensitive: bool) -> usize {
    if chars.len() < 2 || chars[0].1 != '\'' {
        return 0;
    }
    let fold = |c: char| {
        if case_insensitive {
            c.to_ascii_lowercase()
        } else {
            c
        }
    };
    let first = fold(chars[1].1);
    if matches!(first, 's' | 't' | 'm' | 'd') {
        return 2;
    }
    if chars.len() >= 3
        && matches!(
            (first, fold(chars[2].1)),
            ('r', 'e') | ('v', 'e') | ('l', 'l')
        )
    {
        return 3;
    }
    0
}

fn bpe_is_letter(c: char) -> bool {
    c.is_ascii_alphabetic() || (!c.is_ascii() && bpe_in_ranges(c, BPE_LETTER_RANGES))
}

fn bpe_is_number(c: char) -> bool {
    c.is_ascii_digit() || (!c.is_ascii() && bpe_in_ranges(c, BPE_NUMBER_RANGES))
}

fn bpe_is_other(c: char) -> bool {
    !c.is_whitespace() && !bpe_is_letter(c) && !bpe_is_number(c)
}

fn bpe_in_ranges(c: char, ranges: &[(u32, u32)]) -> bool {
    let code = c as u32;
    let index = ranges.partition_point(|&(start, _)| start <= code);
    index > 0 && code <= ranges[index - 1].1
}


fn bpe_split_runs(text: &str, matches: impl Fn(char) -> bool) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut previous = None;
    for (offset, c) in text.char_indices() {
        let current = matches(c);
        if previous.is_some_and(|value| value != current) {
            parts.push(&text[start..offset]);
            start = offset;
        }
        previous = Some(current);
    }
    if start < text.len() {
        parts.push(&text[start..]);
    }
    parts
}

fn bpe_split_ascii_triplets(text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let bytes = text.as_bytes();
    let mut gap = 0;
    let mut pos = 0;
    while pos + 3 <= bytes.len() {
        if bytes[pos..pos + 3].iter().all(u8::is_ascii_digit) {
            if gap < pos {
                parts.push(&text[gap..pos]);
            }
            parts.push(&text[pos..pos + 3]);
            pos += 3;
            gap = pos;
        } else {
            pos += 1;
        }
    }
    if gap < text.len() {
        parts.push(&text[gap..]);
    }
    parts
}
