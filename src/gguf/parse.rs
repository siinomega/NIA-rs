use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};

use crate::gguf::quant::{GgmlType, QTensor};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const HEADER_SIZE: u64 = 24;
const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_DIMS: u32 = 4;
const MAX_NESTING: u32 = 16;
const MAX_PRE_ALLOC: u64 = 1 << 16;
const READ_BUFFER: usize = 1 << 20;

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
}

#[allow(dead_code)]
impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            GgufValue::U8(v) => Some(v as u64),
            GgufValue::U16(v) => Some(v as u64),
            GgufValue::U32(v) => Some(v as u64),
            GgufValue::U64(v) => Some(v),
            GgufValue::I8(v) => u64::try_from(v).ok(),
            GgufValue::I16(v) => u64::try_from(v).ok(),
            GgufValue::I32(v) => u64::try_from(v).ok(),
            GgufValue::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            GgufValue::F32(v) => Some(v as f64),
            GgufValue::F64(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            GgufValue::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            GgufValue::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }
}

#[derive(Debug)]
#[allow(dead_code)]
pub struct Tensor {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
}

#[allow(dead_code)]
impl Tensor {
    pub fn cols(&self) -> usize {
        self.shape.first().copied().unwrap_or(1)
    }

    pub fn rows(&self) -> usize {
        self.shape.iter().skip(1).product()
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
    pub file_offset: u64,
}

#[allow(dead_code)]
impl TensorInfo {
    pub fn cols(&self) -> usize {
        self.dimensions.first().map(|&d| d as usize).unwrap_or(1)
    }

    pub fn rows(&self) -> usize {
        let cols = self.cols();
        if cols == 0 {
            return 0;
        }
        self.n_elements().map(|n| n / cols).unwrap_or(0)
    }

    pub fn n_elements(&self) -> io::Result<usize> {
        self.dimensions
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
            .ok_or_else(|| invalid(format!("{}: element count overflow", self.name)))
    }

    pub fn dtype(&self) -> io::Result<GgmlType> {
        GgmlType::from_id(self.ggml_type).map_err(|e| invalid(format!("{}: {e}", self.name)))
    }

    pub fn n_bytes(&self) -> io::Result<usize> {
        let dtype = self.dtype()?;
        let (blk, blk_bytes) = dtype.block();
        let n = self.n_elements()?;
        let cols = self.cols();

        if n == 0 {
            return Err(invalid(format!("{}: empty tensor", self.name)));
        }

        if cols % blk != 0 {
            return Err(invalid(format!(
                "{}: {cols} columns is not a multiple of the {dtype:?} block size ({blk})",
                self.name
            )));
        }

        (n / blk)
            .checked_mul(blk_bytes)
            .ok_or_else(|| invalid(format!("{}: byte count overflow", self.name)))
    }
}

pub struct ParseGGUF {
    file: BufReader<File>,
    file_len: u64,
    header_error: Option<String>,
    version: u32,
    alignment: u64,
    data_start: u64,
    meta: Vec<(String, GgufValue)>,
    meta_index: HashMap<String, usize>,
    tensor_infos: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
}

#[allow(dead_code)]
impl ParseGGUF {

    pub fn open(path: &str) -> io::Result<Self> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut file = BufReader::with_capacity(READ_BUFFER, file);

        let header = match parse_header(&mut file, file_len) {
            Ok(header) => Ok(header),
            Err(e) if e.kind() == io::ErrorKind::InvalidData => Err(e.to_string()),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
                Err("Truncated file: the GGUF header is incomplete".to_string())
            }
            Err(e) => return Err(e),
        };

        let mut parser = Self {
            file,
            file_len,
            header_error: None,
            version: 0,
            alignment: DEFAULT_ALIGNMENT,
            data_start: 0,
            meta: Vec::new(),
            meta_index: HashMap::new(),
            tensor_infos: Vec::new(),
            tensor_index: HashMap::new(),
        };

        match header {
            Ok(h) => {
                parser.meta_index = build_index(h.meta.iter().map(|(key, _)| key));
                parser.tensor_index = build_index(h.tensors.iter().map(|t| &t.name));
                parser.version = h.version;
                parser.alignment = h.alignment;
                parser.data_start = h.data_start;
                parser.meta = h.meta;
                parser.tensor_infos = h.tensors;
            }
            Err(reason) => parser.header_error = Some(reason),
        }

        Ok(parser)
    }

    pub fn correct_gguf(&mut self, path: &str) -> io::Result<()> {
        match &self.header_error {
            None => Ok(()),
            Some(reason) => Err(invalid(format!(
                "Invalid model format\n{reason}\nFile:     {path}"
            ))),
        }
    }

    fn ensure_valid(&self) -> io::Result<()> {
        match &self.header_error {
            None => Ok(()),
            Some(reason) => Err(invalid(format!("Invalid model format\n{reason}"))),
        }
    }

    pub fn file_mut(&mut self) -> &mut File {
        if let Ok(pos) = self.file.stream_position() {
            let _ = self.file.seek(SeekFrom::Start(pos));
        }
        self.file.get_mut()
    }

    pub fn magic(&mut self) -> io::Result<String> {
        let mut buf = [0u8; 4];
        self.file.seek(SeekFrom::Start(0))?;
        self.file.read_exact(&mut buf)?;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    pub fn version(&self) -> io::Result<u32> {
        self.ensure_valid()?;
        Ok(self.version)
    }

    pub fn tensor_count(&self) -> io::Result<u64> {
        self.ensure_valid()?;
        Ok(self.tensor_infos.len() as u64)
    }

    pub fn metadata_count(&self) -> io::Result<u64> {
        self.ensure_valid()?;
        Ok(self.meta.len() as u64)
    }

    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    pub fn basic_data(&mut self) -> io::Result<()> {
        let magic = self.magic()?;
        self.ensure_valid()?;

        crate::utils::interface::print_basic_data(
            &magic,
            self.version,
            self.tensor_infos.len() as u64,
            self.meta.len() as u64,
            self.alignment,
        );

        Ok(())
    }

    pub fn keys(&self) -> io::Result<Vec<String>> {
        self.ensure_valid()?;
        Ok(self.meta.iter().map(|(key, _)| key.clone()).collect())
    }

    pub fn metadata(&self) -> io::Result<Vec<(String, GgufValue)>> {
        self.ensure_valid()?;
        Ok(self.meta.clone())
    }

    pub fn metadata_entries(&self) -> &[(String, GgufValue)] {
        &self.meta
    }

    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.meta_index.get(key).map(|&i| &self.meta[i].1)
    }

    fn require(&self, key: &str) -> io::Result<&GgufValue> {
        self.get(key).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing metadata key: {key}"))
        })
    }

    pub fn get_u64(&self, key: &str) -> io::Result<u64> {
        self.require(key)?
            .as_u64()
            .ok_or_else(|| invalid(format!("{key}: expected a non-negative integer")))
    }

    pub fn get_u32(&self, key: &str) -> io::Result<u32> {
        u32::try_from(self.get_u64(key)?)
            .map_err(|_| invalid(format!("{key}: value too large for u32")))
    }

    pub fn get_usize(&self, key: &str) -> io::Result<usize> {
        usize::try_from(self.get_u64(key)?)
            .map_err(|_| invalid(format!("{key}: value too large for usize")))
    }

    pub fn get_f32(&self, key: &str) -> io::Result<f32> {
        self.require(key)?
            .as_f64()
            .map(|v| v as f32)
            .ok_or_else(|| invalid(format!("{key}: expected a float")))
    }

    pub fn get_bool(&self, key: &str) -> io::Result<bool> {
        self.require(key)?
            .as_bool()
            .ok_or_else(|| invalid(format!("{key}: expected a bool")))
    }

    pub fn get_str(&self, key: &str) -> io::Result<&str> {
        self.require(key)?
            .as_str()
            .ok_or_else(|| invalid(format!("{key}: expected a string")))
    }

    pub fn get_array(&self, key: &str) -> io::Result<&[GgufValue]> {
        self.require(key)?
            .as_array()
            .ok_or_else(|| invalid(format!("{key}: expected an array")))
    }

    pub fn read_tensor_info(&self) -> io::Result<Vec<TensorInfo>> {
        self.ensure_valid()?;
        Ok(self.tensor_infos.clone())
    }

    pub fn tensor_infos(&self) -> &[TensorInfo] {
        &self.tensor_infos
    }

    pub fn tensor_info(&self, name: &str) -> io::Result<&TensorInfo> {
        self.tensor_index
            .get(name)
            .map(|&i| &self.tensor_infos[i])
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, format!("Tensor '{name}' not found"))
            })
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensor_index.contains_key(name)
    }

    pub fn load_raw(&mut self, name: &str) -> io::Result<QTensor> {
        self.ensure_valid()?;

        let info = self.tensor_info(name)?;
        let dtype = info.dtype()?;
        let n_bytes = info.n_bytes()?;
        let rows = info.rows();
        let cols = info.cols();
        let file_offset = info.file_offset;
        let tensor_name = info.name.clone();

        match file_offset.checked_add(n_bytes as u64) {
            Some(end) if end <= self.file_len => {}
            _ => {
                return Err(invalid(format!(
                    "{name}: data goes past the end of the file (truncated file?)"
                )))
            }
        }

        let mut data = vec![0u8; n_bytes];
        self.file.seek(SeekFrom::Start(file_offset))?;
        self.file.read_exact(&mut data)?;

        Ok(QTensor { name: tensor_name, dtype, rows, cols, data })
    }

    pub fn load_tensor(&mut self, name: &str, full: bool, data_only: bool) -> io::Result<Tensor> {
        let raw = self.load_raw(name)?;
        let data = raw.to_f32()?;

        let info = self.tensor_info(name)?;
        let shape = info.dimensions.iter().map(|&d| d as usize).collect();

        if !data_only {
            crate::utils::interface::print_tensor(info, &raw, &data, full);
        }

        Ok(Tensor { data, shape })
    }

    pub fn read_string(&mut self) -> io::Result<String> {
        read_string_from(&mut self.file, self.file_len)
    }

    pub fn read_value(&mut self, value_type: u32) -> io::Result<GgufValue> {
        read_value_from(&mut self.file, value_type, self.file_len, 0)
    }
}

struct Header {
    version: u32,
    alignment: u64,
    data_start: u64,
    meta: Vec<(String, GgufValue)>,
    tensors: Vec<TensorInfo>,
}

fn parse_header<R: Read + Seek>(r: &mut R, file_len: u64) -> io::Result<Header> {
    r.seek(SeekFrom::Start(0))?;

    let mut magic = [0u8; 4];
    if file_len < 4 {
        return Err(invalid("Expected: GGUF"));
    }
    r.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(invalid("Expected: GGUF"));
    }

    if file_len < HEADER_SIZE {
        return Err(invalid("Truncated file: the GGUF header is incomplete"));
    }

    let version = read_u32(r)?;
    match version {
        2 | 3 => {}
        1 => {
            return Err(invalid(
                "GGUF v1 is not supported (obsolete format), re-convert the model",
            ))
        }
        v if matches!(v.swap_bytes(), 2 | 3) => {
            return Err(invalid("Big-endian GGUF files are not supported"))
        }
        v => return Err(invalid(format!("Unknown GGUF version: {v}"))),
    }

    let tensor_count = read_u64(r)?;
    let metadata_count = read_u64(r)?;

    if tensor_count > file_len || metadata_count > file_len {
        return Err(invalid("Corrupted header: impossible tensor or metadata count"));
    }

    let mut meta = Vec::with_capacity(capped(metadata_count));
    for _ in 0..metadata_count {
        let key = read_string_from(r, file_len)?;
        let value_type = read_u32(r)?;
        let value = read_value_from(r, value_type, file_len, 0)?;
        meta.push((key, value));
    }

    let alignment = match meta.iter().find(|(key, _)| key == "general.alignment") {
        None => DEFAULT_ALIGNMENT,
        Some((_, value)) => {
            let a = value
                .as_u64()
                .ok_or_else(|| invalid("general.alignment is not an integer"))?;
            if a == 0 || !a.is_power_of_two() {
                return Err(invalid(format!("Invalid general.alignment: {a}")));
            }
            a
        }
    };

    let mut tensors = Vec::with_capacity(capped(tensor_count));
    for _ in 0..tensor_count {
        let name = read_string_from(r, file_len)?;

        let n_dims = read_u32(r)?;
        if n_dims > MAX_DIMS {
            return Err(invalid(format!("{name}: {n_dims} dimensions (max {MAX_DIMS})")));
        }

        let mut dimensions = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dimensions.push(read_u64(r)?);
        }

        let ggml_type = read_u32(r)?;
        let offset = read_u64(r)?;

        tensors.push(TensorInfo { name, dimensions, ggml_type, offset, file_offset: 0 });
    }

    let data_start = align_offset(r.stream_position()?, alignment);

    for tensor in &mut tensors {
        let file_offset = data_start
            .checked_add(tensor.offset)
            .ok_or_else(|| invalid(format!("{}: invalid offset", tensor.name)))?;
        tensor.file_offset = file_offset;
    }

    Ok(Header { version, alignment, data_start, meta, tensors })
}

fn read_string_from<R: Read>(r: &mut R, max_len: u64) -> io::Result<String> {
    let len = read_u64(r)?;
    if len > max_len {
        return Err(invalid(format!("String of {len} bytes is larger than the file")));
    }

    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;

    Ok(match String::from_utf8(buf) {
        Ok(s) => s,
        Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
    })
}

fn read_value_from<R: Read>(
    r: &mut R,
    value_type: u32,
    max_len: u64,
    depth: u32,
) -> io::Result<GgufValue> {
    Ok(match value_type {
        0 => GgufValue::U8(read_u8(r)?),
        1 => GgufValue::I8(read_u8(r)? as i8),
        2 => GgufValue::U16(read_u16(r)?),
        3 => GgufValue::I16(read_u16(r)? as i16),
        4 => GgufValue::U32(read_u32(r)?),
        5 => GgufValue::I32(read_u32(r)? as i32),
        6 => GgufValue::F32(read_f32(r)?),
        7 => GgufValue::Bool(read_u8(r)? != 0),
        8 => GgufValue::String(read_string_from(r, max_len)?),

        9 => {
            if depth >= MAX_NESTING {
                return Err(invalid("Arrays nested too deeply"));
            }

            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            if count > max_len {
                return Err(invalid(format!("Array of {count} elements is larger than the file")));
            }

            let mut items = Vec::with_capacity(capped(count));
            for _ in 0..count {
                items.push(read_value_from(r, elem_type, max_len, depth + 1)?);
            }

            GgufValue::Array(items)
        }

        10 => GgufValue::U64(read_u64(r)?),
        11 => GgufValue::I64(read_u64(r)? as i64),
        12 => GgufValue::F64(f64::from_bits(read_u64(r)?)),

        other => return Err(invalid(format!("Unknown GGUF value type: {other}"))),
    })
}

#[allow(dead_code)]
pub fn get_metadata_val(parser: &ParseGGUF, query: &str) -> Option<GgufValue> {
    parser.ensure_valid().ok()?;
    parser
        .get(query)
        .or_else(|| unique_metadata_suffix(parser.metadata_entries(), query))
        .cloned()
}

fn unique_metadata_suffix<'a>(
    entries: &'a [(String, GgufValue)],
    query: &str,
) -> Option<&'a GgufValue> {
    let mut matches = entries.iter().filter(|(key, _)| {
        key.strip_suffix(query)
            .is_some_and(|prefix| prefix.ends_with('.'))
    });

    let (_, value) = matches.next()?;

    if matches.next().is_some() {
        None
    } else {
        Some(value)
    }
}



fn build_index<'a>(names: impl Iterator<Item = &'a String>) -> HashMap<String, usize> {
    let mut index = HashMap::new();
    for (i, name) in names.enumerate() {
        index.entry(name.clone()).or_insert(i);
    }
    index
}

fn capped(count: u64) -> usize {
    count.min(MAX_PRE_ALLOC) as usize
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

pub fn align_offset(offset: u64, alignment: u64) -> u64 {
    offset.div_ceil(alignment) * alignment
}

#[allow(dead_code)]
pub fn read_u8<R: Read + ?Sized>(r: &mut R) -> io::Result<u8> {
    let mut buf = [0u8; 1];
    r.read_exact(&mut buf)?;
    Ok(buf[0])
}

#[allow(dead_code)]
pub fn read_u16<R: Read + ?Sized>(r: &mut R) -> io::Result<u16> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf)?;
    Ok(u16::from_le_bytes(buf))
}

#[allow(dead_code)]
pub fn read_u32<R: Read + ?Sized>(r: &mut R) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

#[allow(dead_code)]
pub fn read_u64<R: Read + ?Sized>(r: &mut R) -> io::Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

#[allow(dead_code)]
pub fn read_f32<R: Read + ?Sized>(r: &mut R) -> io::Result<f32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
}

