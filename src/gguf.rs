//! Minimal, dependency-free GGUF v3 reader.
//!
//! Only metadata needed by the engine is retained. Large tokenizer arrays are
//! skipped by seeking over them (the tokenizer owns its own parse pass).

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q6_K: u32 = 14;
pub const GGML_TYPE_BF16: u32 = 30;

#[derive(Clone, Debug)]
pub enum MetaValue {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<MetaValue>),
}

impl MetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            MetaValue::U64(v) => Some(*v),
            MetaValue::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            MetaValue::U64(v) => Some(*v as i64),
            MetaValue::I64(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            MetaValue::F64(v) => Some(*v),
            MetaValue::U64(v) => Some(*v as f64),
            MetaValue::I64(v) => Some(*v as f64),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            MetaValue::Bool(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            MetaValue::Array(a) => Some(a),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    /// GGUF dimensions, fastest-varying first (ne[0] = row length).
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// Absolute byte offset into the file buffer.
    pub offset: usize,
    pub nbytes: usize,
}

enum Storage {
    Vec_(Vec<u8>),
    #[cfg(unix)]
    Mmap { ptr: *mut u8, len: usize },
}

impl Storage {
    fn bytes(&self) -> &[u8] {
        match self {
            Storage::Vec_(v) => v,
            #[cfg(unix)]
            Storage::Mmap { ptr, len } => unsafe { std::slice::from_raw_parts(*ptr, *len) },
        }
    }
}

#[cfg(unix)]
impl Drop for Storage {
    fn drop(&mut self) {
        if let Storage::Mmap { ptr, len } = self {
            extern "C" {
                fn munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
            }
            unsafe {
                munmap(*ptr as *mut std::ffi::c_void, *len);
            }
        }
    }
}

pub struct Gguf {
    storage: Storage,
    pub metadata: HashMap<String, MetaValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub data_start: usize,
}

// The mapping (when present) is read-only and all accessors take `&self`,
// so sharing a Gguf across scoped loader threads is sound.
unsafe impl Send for Gguf {}
unsafe impl Sync for Gguf {}

impl Gguf {
    pub fn data(&self) -> &[u8] {
        self.storage.bytes()
    }

    /// Release (MADV_DONTNEED) the file pages covering `[offset, offset+len)`
    /// after the caller has consumed them. The final `munmap` in `Drop` then
    /// has almost no page tables left to zap serially (measured ~25 ms of
    /// the ~290 ms load on this machine); the zapping is instead done by
    /// the worker threads that faulted the pages, overlapped with compute.
    /// Safe on a private file mapping: any later access (e.g. a boundary
    /// page shared with a neighbouring tensor) simply re-faults the
    /// page-cache page. No-op for the Vec fallback storage and when
    /// `BRR_NO_RELEASE=1`. Range is expanded to whole pages.
    pub fn release_range(&self, offset: usize, len: usize) {
        #[cfg(target_os = "linux")]
        {
            static NO_RELEASE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *NO_RELEASE.get_or_init(|| std::env::var_os("BRR_NO_RELEASE").is_some()) {
                return;
            }
            if let Storage::Mmap { ptr, .. } = &self.storage {
                const PAGE: usize = 4096;
                const MADV_DONTNEED: i32 = 4;
                extern "C" {
                    fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
                }
                let start = (*ptr as usize) + (offset & !(PAGE - 1));
                let end = (*ptr as usize) + offset + len;
                let end = (end + PAGE - 1) & !(PAGE - 1);
                if end > start {
                    unsafe {
                        madvise(start as *mut std::ffi::c_void, end - start, MADV_DONTNEED);
                    }
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (offset, len);
        }
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos.checked_add(n).map_or(true, |e| e > self.data.len()) {
            return Err(format!("unexpected EOF at {} (need {} bytes)", self.pos, n));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    fn i64(&mut self) -> Result<i64, String> {
        Ok(self.u64()? as i64)
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.u64()? as usize;
        let b = self.take(n)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }
}

fn scalar_size(t: u32) -> Option<usize> {
    Some(match t {
        0 | 1 | 7 => 1, // u8, i8, bool
        2 | 3 => 2,
        4 | 5 | 6 => 4,
        10 | 11 | 12 => 8,
        _ => return None,
    })
}

fn read_value(cur: &mut Cursor, t: u32) -> Result<MetaValue, String> {
    Ok(match t {
        0 => MetaValue::U64(cur.u8()? as u64),
        1 => MetaValue::I64(cur.u8()? as i8 as i64),
        2 => MetaValue::U64(cur.u16()? as u64),
        3 => MetaValue::I64(cur.u16()? as i16 as i64),
        4 => MetaValue::U64(cur.u32()? as u64),
        5 => MetaValue::I64(cur.u32()? as i32 as i64),
        6 => MetaValue::F64(cur.f32()? as f64),
        7 => MetaValue::Bool(cur.u8()? != 0),
        8 => MetaValue::Str(cur.string()?),
        9 => {
            let et = cur.u32()?;
            let n = cur.u64()? as usize;
            let mut a = Vec::with_capacity(n.min(1 << 20));
            for _ in 0..n {
                a.push(read_value(cur, et)?);
            }
            MetaValue::Array(a)
        }
        10 => MetaValue::U64(cur.u64()?),
        11 => MetaValue::I64(cur.i64()?),
        12 => MetaValue::F64(cur.f64()?),
        _ => return Err(format!("unknown GGUF value type {t}")),
    })
}

fn skip_value(cur: &mut Cursor, t: u32) -> Result<(), String> {
    if let Some(sz) = scalar_size(t) {
        cur.take(sz)?;
        return Ok(());
    }
    match t {
        8 => {
            let n = cur.u64()? as usize;
            cur.take(n)?;
        }
        9 => {
            let et = cur.u32()?;
            let n = cur.u64()? as usize;
            if let Some(sz) = scalar_size(et) {
                cur.take(n.checked_mul(sz).ok_or("array size overflow")?)?;
            } else if et == 8 {
                for _ in 0..n {
                    let l = cur.u64()? as usize;
                    cur.take(l)?;
                }
            } else {
                for _ in 0..n {
                    skip_value(cur, et)?;
                }
            }
        }
        _ => return Err(format!("unknown GGUF value type {t} in skip")),
    }
    Ok(())
}

pub fn type_nbytes(ggml_type: u32, dims: &[u64]) -> Result<usize, String> {
    let ne: u64 = dims.iter().product();
    let (block_elems, block_bytes) = match ggml_type {
        GGML_TYPE_F32 => (1u64, 4u64),
        GGML_TYPE_F16 => (1, 2),
        GGML_TYPE_BF16 => (1, 2),
        GGML_TYPE_Q4_K => (256, 144),
        GGML_TYPE_Q6_K => (256, 210),
        _ => return Err(format!("unsupported ggml type {ggml_type}")),
    };
    if ne % block_elems != 0 {
        return Err(format!("tensor elements {ne} not divisible by block size {block_elems}"));
    }
    let n = (ne / block_elems) * block_bytes;
    usize::try_from(n).map_err(|_| "tensor too large".to_string())
}

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) / a * a
}

impl Gguf {
    /// Load GGUF metadata and the tensor data section. Tokenizer arrays are
    /// skipped to keep metadata memory small.
    pub fn load(path: &Path) -> Result<Self, String> {
        let prof = std::env::var_os("BRR_LOAD_PROFILE").is_some();
        let t_prof0 = std::time::Instant::now();
        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let file_len = f.metadata().map_err(|e| e.to_string())?.len() as usize;
        if file_len < 24 {
            return Err("not a GGUF file".into());
        }
        // Storage: mmap on Unix (zero-copy; pages fault in on demand during
        // the parallel repack/copy passes, overlapped with compute), falling
        // back to a full read into a Vec when mmap is unavailable/fails.
        #[allow(unused_mut)]
        let mut storage: Option<Storage> = None;
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn mmap(
                    addr: *mut std::ffi::c_void,
                    length: usize,
                    prot: i32,
                    flags: i32,
                    fd: i32,
                    offset: i64,
                ) -> *mut std::ffi::c_void;
                fn munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
            }
            const PROT_READ: i32 = 1;
            const MAP_PRIVATE: i32 = 2;
            let ptr = unsafe { mmap(std::ptr::null_mut(), file_len, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0) };
            if ptr != (-1isize) as *mut std::ffi::c_void && !ptr.is_null() {
                let _ = munmap; // (used in Drop for Storage)
                storage = Some(Storage::Mmap { ptr: ptr as *mut u8, len: file_len });
            }
        }
        let storage = match storage {
            Some(st) => st,
            None => {
                let mut v = Vec::with_capacity(file_len);
                {
                    let mut fr = &f;
                    fr.read_to_end(&mut v).map_err(|e| format!("read {}: {e}", path.display()))?;
                }
                if v.len() != file_len {
                    return Err("file size changed while reading".into());
                }
                Storage::Vec_(v)
            }
        };
        if prof {
            eprintln!("[loadprof] gguf storage ready {:.3}s", t_prof0.elapsed().as_secs_f32());
        }
        let t_parse = std::time::Instant::now();
        let parsed = (|| -> Result<(HashMap<String, MetaValue>, HashMap<String, TensorInfo>, usize), String> {
            let head = storage.bytes();
            if head.len() < 24 || &head[0..4] != b"GGUF" {
                return Err("not a GGUF file".into());
            }
            let mut cur = Cursor::new(head);
            cur.take(4)?;
            let version = cur.u32()?;
            if version != 3 {
                return Err(format!("unsupported GGUF version {version}"));
            }
            let n_tensors = cur.u64()? as usize;
            let n_kv = cur.u64()? as usize;
            let skip_large = |key: &str| -> bool {
                key == "tokenizer.ggml.tokens"
                    || key == "tokenizer.ggml.merges"
                    || key == "tokenizer.ggml.token_type"
                    || key == "tokenizer.ggml.scores"
                    || key == "tokenizer.chat_template"
                    || key == "tokenizer.ggml.added_tokens"
            };
            let mut metadata: HashMap<String, MetaValue> = HashMap::new();
            for _ in 0..n_kv {
                let key = cur.string()?;
                let vt = cur.u32()?;
                if skip_large(&key) {
                    skip_value(&mut cur, vt)?;
                } else {
                    let val = read_value(&mut cur, vt)?;
                    metadata.insert(key, val);
                }
            }
            let mut raw_infos = Vec::with_capacity(n_tensors);
            for _ in 0..n_tensors {
                let name = cur.string()?;
                let nd = cur.u32()? as usize;
                let mut dims = Vec::with_capacity(nd);
                for _ in 0..nd {
                    dims.push(cur.u64()?);
                }
                let ggml_type = cur.u32()?;
                let rel_off = cur.u64()? as usize;
                let nbytes = type_nbytes(ggml_type, &dims)?;
                raw_infos.push((name, dims, ggml_type, rel_off, nbytes));
            }
            let alignment = metadata
                .get("general.alignment")
                .and_then(|v| v.as_u64())
                .unwrap_or(32) as usize;
            let data_start = align_up(cur.pos, alignment);
            let mut tensors = HashMap::with_capacity(n_tensors);
            for (name, dims, ggml_type, rel_off, nbytes) in raw_infos {
                let offset = data_start.checked_add(rel_off).ok_or("offset overflow")?;
                if offset.checked_add(nbytes).map_or(true, |e| e > head.len()) {
                    return Err(format!("tensor {name} out of bounds ({offset}+{nbytes} > {})", head.len()));
                }
                tensors.insert(name, TensorInfo { dims, ggml_type, offset, nbytes });
            }
            Ok((metadata, tensors, data_start))
        })();
        if prof {
            eprintln!("[loadprof] gguf parse {:.3}s (total {:.3}s)", t_parse.elapsed().as_secs_f32(), t_prof0.elapsed().as_secs_f32());
        }
        match parsed {
            Ok((metadata, tensors, data_start)) => Ok(Self { storage, metadata, tensors, data_start }),
            Err(e) => Err(e),
        }
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], String> {
        let t = self.tensor_info(name)?;
        Ok(&self.data()[t.offset..t.offset + t.nbytes])
    }

    pub fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }

    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.meta(key)?.as_u64()
    }
    pub fn meta_f64(&self, key: &str) -> Option<f64> {
        self.meta(key)?.as_f64()
    }
}
