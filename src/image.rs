//! Image loading and preprocessing for LFM3-VL-2B (std only, no external crates).
//!
//! This module mirrors HuggingFace's `Lfm3VlImageProcessor`
//! (`reference/image_processing_lfm3_vl.py`, which runs on `TorchvisionBackend`):
//!
//! 1. `smart_resize(height, width, factor=32, min_pixels=65536, max_pixels=16777216)` chooses the
//!    resized dimensions (multiples of 32 = `patch_size * merge_size`).
//! 2. Bicubic antialiased resize (Keys cubic, a = -0.5, half-pixel centers, support scaled by
//!    `in/out` when downscaling), reproduced with the same fixed-point int16 separable scheme
//!    PyTorch/torchvision use for uint8 tensors, so it is bit-exact with `tvF.resize(...,
//!    InterpolationMode.BICUBIC, antialias=True)` (verified on PyTorch 2.16 / torchvision 0.29 for
//!    upscaling, downscaling, mixed and one-axis cases) and within 0-2 LSB of PIL `Image.BICUBIC`.
//! 3. Fused rescale + normalize: `pixel / 127.5 - 1` (computed in f32 as `(p as f32 - 127.5) / 127.5`,
//!    exactly like HF's fused torchvision backend; note `p / 127.5 - 1` is *not* bit-identical).
//! 4. Patchify with `patch_size = 16`, `temporal_patch_size = 2`, `merge_size = 2`.
//!
//! # Output ordering (identical to HF `pixel_values` / `image_grid_thw`)
//!
//! Let `grid_h = resized_h / 16`, `grid_w = resized_w / 16` (both even). Patches are emitted in
//! **merge-block order**: iterate 2x2 merge blocks in row-major order, and inside each block the four
//! patches in row-major order (top-left, top-right, bottom-left, bottom-right):
//!
//! ```text
//! for block_row in 0..grid_h/2:
//!   for block_col in 0..grid_w/2:
//!     for in_row in 0..2:          # y = block_row*2 + in_row
//!       for in_col in 0..2:        # x = block_col*2 + in_col
//!         emit patch (y, x)
//! ```
//!
//! Each patch is 1536 floats ordered `[channel, temporal, patch_h, patch_w]` with `channel` in
//! 0..3 (R, G, B), `temporal` in 0..2 (a still image duplicates the frame, so temporal 0 and 1 hold
//! the same 16x16 plane), `patch_h` in 0..16, `patch_w` in 0..16. Flattened index inside a patch:
//! `((c * 2 + t) * 16 + py) * 16 + px`.
//!
//! `ProcessedImage::positions[k]` is the `(row, y)` / `(col, x)` patch-grid coordinate of patch `k`
//! in this same merge-block order; it is exactly the `(h, w)` row pair that
//! `transformers.vision_utils.get_vision_position_ids(grid_thw, spatial_merge_size=2)` produces
//! (shape `(num_patches, 2)`; h = row first, w = col second). The HF vision encoder consumes
//! `pixel_values` in merge-block order; its conv layers convert to raster internally and back, its
//! attention is permutation-equivariant, and its projector groups consecutive runs of 4 patches
//! (one 2x2 merge block = one image token).
//!
//! An engine that prefers to run the vision encoder in raster (row-major) order can use
//! [`merge_to_raster_index`] / [`raster_to_merge_index`], [`ProcessedImage::pixels_raster_order`]
//! and [`ProcessedImage::positions_raster`]. In raster order patch `k` sits at
//! `(k / grid_w, k % grid_w)` and RoPE coordinates are simply those `(row, col)` values; the
//! encoder output then has to be converted back to merge-block order (or spatially interleaved)
//! before the 2x2 projector, which is what llama.cpp's `mtmd` graph does.
//!
//! # Known approximations
//!
//! * Alpha is dropped (`RGBA -> RGB` takes R, G, B), matching PIL's `convert("RGB")` used by the
//!   reference processor for PIL inputs. (HF's tensor path instead composites RGBA over white.)
//! * 16-bit PNG samples are reduced to 8 bits by taking the high byte.
//! * PNG `tRNS` transparency is ignored (alpha is dropped anyway).
//! * External-fallback decoding (`load_with_fallback` for files,
//!   `load_bytes_with_fallback` for in-memory payloads) invokes `magick` / `convert`
//!   (ImageMagick), then `ffmpeg`, as a subprocess writing a PPM to stdout when native
//!   decoding fails.

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Vision patch size (pixels).
pub const PATCH_SIZE: usize = 16;
/// Temporal patch size. Still images duplicate their single frame into both slots.
pub const TEMPORAL_PATCH_SIZE: usize = 2;
/// Spatial merge size (2x2 patches = 1 LM image token).
pub const MERGE_SIZE: usize = 2;
/// Resize alignment factor: `patch_size * merge_size`.
pub const IMAGE_FACTOR: usize = PATCH_SIZE * MERGE_SIZE;
/// Minimum number of pixels after `smart_resize` (`size.shortest_edge`).
pub const MIN_PIXELS: usize = 65_536;
/// Maximum number of pixels after `smart_resize` (`size.longest_edge`).
pub const MAX_PIXELS: usize = 16_777_216;
/// Number of channels.
pub const CHANNELS: usize = 3;
/// Floats per patch: `3 * 2 * 16 * 16`.
pub const PATCH_DIM: usize = CHANNELS * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE; // 1536
/// Number of patches merged into one image token.
pub const PATCHES_PER_TOKEN: usize = MERGE_SIZE * MERGE_SIZE; // 4

/// Upper bound on accepted image dimensions (pixels) to avoid absurd allocations from corrupt headers.
const MAX_IMAGE_PIXELS: usize = 1 << 28; // 268M pixels, 3 bytes each => 768 MiB RGB

// ============================================================================================
// RgbImage
// ============================================================================================

/// Interleaved 8-bit RGB image (`rgb.len() == width * height * 3`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl RgbImage {
    /// Creates an RGB image, validating that `rgb` holds exactly `width * height * 3` bytes.
    pub fn new(width: usize, height: usize, rgb: Vec<u8>) -> Result<Self, String> {
        let expected = width
            .checked_mul(height)
            .and_then(|p| p.checked_mul(CHANNELS))
            .ok_or_else(|| format!("image dimensions {width}x{height} overflow"))?;
        if rgb.len() != expected {
            return Err(format!(
                "RgbImage buffer has {} bytes, expected {} for {width}x{height} RGB",
                rgb.len(),
                expected
            ));
        }
        Ok(Self { width, height, rgb })
    }

    /// Loads an image natively: PPM (P6 binary / P3 ASCII), PNG (non-interlaced and Adam7,
    /// grayscale / RGB / indexed / gray+alpha / RGBA, 1/2/4/8/16-bit), or BMP (uncompressed
    /// 24/32-bit). Format is detected from the file contents, not the extension.
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
        Self::load_bytes(&bytes).map_err(|e| format!("failed to decode `{}`: {e}", path.display()))
    }

    /// Decodes an image from an in-memory buffer (PPM, PNG, or BMP; see [`RgbImage::load`]).
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() >= 2 && bytes[0] == b'P' && (bytes[1] == b'6' || bytes[1] == b'3') {
            return decode_ppm(bytes);
        }
        if bytes.len() >= 2 && bytes[0] == b'P' && matches!(bytes[1], b'1' | b'2' | b'4' | b'5') {
            return Err(format!(
                "unsupported PNM format P{} (only P6 binary and P3 ASCII RGB PPM are supported)",
                bytes[1] as char
            ));
        }
        if bytes.len() >= 8 && bytes[..8] == PNG_SIGNATURE {
            return decode_png(bytes);
        }
        if bytes.len() >= 2 && &bytes[..2] == b"BM" {
            return decode_bmp(bytes);
        }
        Err("unrecognized image format (native decoders: PPM P6/P3, PNG, BMP)".to_string())
    }

    /// Loads an image natively, falling back to ImageMagick (`magick`, then `convert`), then
    /// `ffmpeg`, converting the file to a PPM on stdout. Useful for JPEG/WebP/GIF/etc.
    pub fn load_with_fallback(path: &Path) -> Result<Self, String> {
        match Self::load(path) {
            Ok(img) => Ok(img),
            Err(native_err) => match decode_via_converters(path) {
                Ok(img) => Ok(img),
                Err(failures) => Err(format!(
                    "failed to decode image `{}`: native decoder: {native_err}; external fallback: {}",
                    path.display(),
                    failures.join("; ")
                )),
            },
        }
    }

    /// Decodes an in-memory image natively (see [`RgbImage::load_bytes`]), falling back to
    /// ImageMagick (`magick`, then `convert`), then `ffmpeg`, when the native decoders fail.
    /// The bytes are written to a uniquely-named temporary file (no extension: the converter
    /// sniffs the contents), converted to a PPM on stdout, and the temporary file is always removed.
    /// Useful for JPEG/WebP/GIF/etc. payloads received over the API, where there is no path.
    pub fn load_bytes_with_fallback(bytes: &[u8]) -> Result<Self, String> {
        match Self::load_bytes(bytes) {
            Ok(img) => Ok(img),
            Err(native_err) => {
                let temp = TempImageFile::new(bytes).map_err(|e| {
                    format!("failed to decode image: native decoder: {native_err}; external fallback: failed to write temporary file: {e}")
                })?;
                // `temp` removes its file on drop, including on the error paths below.
                match decode_via_converters(temp.path()) {
                    Ok(img) => Ok(img),
                    Err(failures) => {
                        // The converter's stderr may quote the temp path; never leak it.
                        let path_str = temp.path().to_string_lossy();
                        let failures: Vec<String> = failures
                            .into_iter()
                            .map(|f| f.replace(path_str.as_ref(), "<temp image>"))
                            .collect();
                        if !failures.is_empty() && failures.iter().all(|f| f.ends_with(": not found in PATH")) {
                            Err(format!(
                                "failed to decode image: native decoder: {native_err}; external fallback failed: no converter (magick/convert/ffmpeg) was found in PATH (install ImageMagick or ffmpeg, or add `magick`/`convert`/`ffmpeg` to PATH, to decode JPEG/WebP/GIF/etc. payloads)"
                            ))
                        } else {
                            Err(format!(
                                "failed to decode image: native decoder: {native_err}; external fallback: {}",
                                failures.join("; ")
                            ))
                        }
                    }
                }
            }
        }
    }

    /// Bicubic resize with antialiasing (Keys cubic, a = -0.5), matching PIL `BICUBIC` and
    /// torchvision `tvF.resize(..., InterpolationMode.BICUBIC, antialias=True)` on uint8 images.
    ///
    /// The image is resampled in two separable passes (horizontal, then vertical), each pass
    /// rounding to u8 with the same fixed-point int16 weights as PyTorch's uint8 AA kernel.
    pub fn resize_bicubic(&self, new_w: usize, new_h: usize) -> Self {
        assert_eq!(
            self.rgb.len(),
            self.width * self.height * CHANNELS,
            "RgbImage buffer length does not match dimensions ({}x{})",
            self.width,
            self.height
        );
        if new_w == self.width && new_h == self.height {
            return self.clone();
        }
        if new_w == 0 || new_h == 0 {
            return RgbImage { width: new_w, height: new_h, rgb: Vec::new() };
        }

        let filter_w = if new_w != self.width { Some(compute_axis_filter(self.width, new_w)) } else { None };
        let filter_h = if new_h != self.height { Some(compute_axis_filter(self.height, new_h)) } else { None };

        // Horizontal pass first (matches torchvision / PIL), intermediate stored as u8.
        // When an axis is unchanged its pass is skipped entirely (no copy).
        let out = match &filter_w {
            Some(f) => {
                let mid = filter_horizontal(&self.rgb, self.height, self.width, new_w, f);
                match &filter_h {
                    Some(fh) => filter_vertical(&mid, new_h, new_w, fh),
                    None => mid,
                }
            }
            None => match &filter_h {
                Some(fh) => filter_vertical(&self.rgb, new_h, self.width, fh),
                // Both axes unchanged: handled by the identity return above.
                None => self.rgb.clone(),
            },
        };
        RgbImage { width: new_w, height: new_h, rgb: out }
    }

    /// Serializes the image as a binary PPM (P6) file. Mostly useful for debugging and tests.
    pub fn to_ppm_bytes(&self) -> Vec<u8> {
        let header = format!("P6\n{} {}\n255\n", self.width, self.height);
        let mut out = Vec::with_capacity(header.len() + self.rgb.len());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&self.rgb);
        out
    }
}

/// Tries `magick`, then `convert` (ImageMagick), then `ffmpeg`, converting `path` to a PPM
/// on stdout and decoding it. On failure returns one failure string per converter tried.
fn decode_via_converters(path: &Path) -> Result<RgbImage, Vec<String>> {
    let mut failures: Vec<String> = Vec::new();
    for program in ["magick", "convert"] {
        match decode_converter_output(program, run_convert_to_ppm(program, path)) {
            Ok(img) => return Ok(img),
            Err(f) => failures.push(f),
        }
    }
    match decode_converter_output("ffmpeg", run_ffmpeg_to_ppm(path)) {
        Ok(img) => Ok(img),
        Err(f) => {
            failures.push(f);
            Err(failures)
        }
    }
}

/// Decodes one converter's PPM stdout, or formats its failure as `<program>: …`.
fn decode_converter_output(program: &str, output: Result<Option<Vec<u8>>, String>) -> Result<RgbImage, String> {
    match output {
        Ok(Some(ppm)) => decode_ppm(&ppm).map_err(|e| format!("{program}: invalid PPM output: {e}")),
        Ok(None) => Err(format!("{program}: not found in PATH")),
        Err(e) => Err(format!("{program}: {e}")),
    }
}

/// Counter making [`TempImageFile`] names unique within a process even when the
/// system-time component is identical across calls.
static TEMP_IMAGE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A uniquely-named temp file holding in-memory image bytes for the external converter.
/// Removed on drop, so every exit path cleans up.
struct TempImageFile {
    path: PathBuf,
}

impl TempImageFile {
    fn new(bytes: &[u8]) -> Result<Self, String> {
        use std::io::Write;
        let mut last_err: Option<std::io::Error> = None;
        for _ in 0..100 {
            let counter = TEMP_IMAGE_COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
            let name = format!("brr-image-{}-{nanos}-{counter}", std::process::id());
            let path = std::env::temp_dir().join(name);
            match fs::OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(mut file) => {
                    if let Err(e) = file.write_all(bytes) {
                        let _ = fs::remove_file(&path);
                        return Err(e.to_string());
                    }
                    return Ok(Self { path });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    last_err = Some(e);
                    continue;
                }
                Err(e) => return Err(e.to_string()),
            }
        }
        Err(last_err.map(|e| e.to_string()).unwrap_or_else(|| "could not create a unique temp file".to_string()))
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempImageFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Path argument for an external converter, guarded against being parsed as an option.
fn converter_input_arg(path: &Path) -> OsString {
    let mut arg: OsString = path.as_os_str().to_os_string();
    if let Some(s) = arg.to_str() {
        if s.starts_with('-') {
            arg = OsString::from(format!("./{s}"));
        }
    }
    arg
}

/// Runs `program <path> -depth 8 ppm:-` (ImageMagick) and returns its stdout.
/// `Ok(None)` means the program is not installed.
fn run_convert_to_ppm(program: &str, path: &Path) -> Result<Option<Vec<u8>>, String> {
    let args: Vec<OsString> = vec![
        converter_input_arg(path),
        OsString::from("-depth"),
        OsString::from("8"),
        OsString::from("ppm:-"),
    ];
    run_capture(program, &args)
}

/// Runs `ffmpeg -v error -i <path> -frames:v 1 -f image2pipe -vcodec ppm pipe:1` and returns
/// its stdout (a single-frame PPM). `ffmpeg` has no `ppm` muxer (`-f ppm` is rejected);
/// `ppm` is a *codec* used with the `image2pipe` muxer. `Ok(None)` means ffmpeg is not installed.
fn run_ffmpeg_to_ppm(path: &Path) -> Result<Option<Vec<u8>>, String> {
    let args: Vec<OsString> = vec![
        OsString::from("-v"),
        OsString::from("error"),
        OsString::from("-i"),
        converter_input_arg(path),
        OsString::from("-frames:v"),
        OsString::from("1"),
        OsString::from("-f"),
        OsString::from("image2pipe"),
        OsString::from("-vcodec"),
        OsString::from("ppm"),
        OsString::from("pipe:1"),
    ];
    run_capture("ffmpeg", &args)
}

/// Runs `program args…`, returning stdout on success. `Ok(None)` means not installed.
fn run_capture(program: &str, args: &[OsString]) -> Result<Option<Vec<u8>>, String> {
    let output = match Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
    {
        Ok(o) => o,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("failed to spawn: {e}")),
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let msg = stderr.trim();
        return Err(format!(
            "exited with {}: {}",
            output.status,
            if msg.is_empty() { "(no stderr output)" } else { msg }
        ));
    }
    if output.stdout.is_empty() {
        return Err("exited successfully but produced no output".to_string());
    }
    Ok(Some(output.stdout))
}

// ============================================================================================
// PPM (P6 binary, P3 ASCII)
// ============================================================================================

fn is_pnm_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

/// Reads the next header token, skipping whitespace and `#` comments.
fn ppm_token<'a>(data: &'a [u8], pos: &mut usize) -> Result<&'a [u8], String> {
    loop {
        while *pos < data.len() && is_pnm_space(data[*pos]) {
            *pos += 1;
        }
        if *pos < data.len() && data[*pos] == b'#' {
            while *pos < data.len() && data[*pos] != b'\n' && data[*pos] != b'\r' {
                *pos += 1;
            }
            continue;
        }
        break;
    }
    let start = *pos;
    while *pos < data.len() && !is_pnm_space(data[*pos]) && data[*pos] != b'#' {
        *pos += 1;
    }
    if start == *pos {
        return Err("unexpected end of PPM header".to_string());
    }
    Ok(&data[start..*pos])
}

fn ppm_uint(data: &[u8], pos: &mut usize, what: &str) -> Result<u64, String> {
    let tok = ppm_token(data, pos)?;
    let s = std::str::from_utf8(tok).map_err(|_| format!("invalid PPM {what}"))?;
    s.parse::<u64>().map_err(|_| format!("invalid PPM {what}: {s:?}"))
}

fn scale_pnm_sample(v: u32, maxval: u32) -> u8 {
    if maxval == 255 {
        v as u8
    } else {
        ((v as u64 * 255 + (maxval as u64) / 2) / maxval as u64) as u8
    }
}

fn decode_ppm(data: &[u8]) -> Result<RgbImage, String> {
    let mut pos = 0usize;
    let magic = ppm_token(data, &mut pos)?.to_vec();
    if magic != b"P6" && magic != b"P3" {
        return Err(format!(
            "unsupported PNM magic {:?} (only P6 binary and P3 ASCII RGB PPM are supported)",
            String::from_utf8_lossy(&magic)
        ));
    }
    let width = ppm_uint(data, &mut pos, "width")?;
    let height = ppm_uint(data, &mut pos, "height")?;
    let maxval = ppm_uint(data, &mut pos, "maxval")?;
    if width == 0 || height == 0 {
        return Err(format!("PPM has zero dimension ({width}x{height})"));
    }
    if !(1..=65535).contains(&maxval) {
        return Err(format!("PPM maxval {maxval} out of range 1..=65535"));
    }
    let width_us = usize::try_from(width).map_err(|_| "PPM width too large")?;
    let height_us = usize::try_from(height).map_err(|_| "PPM height too large")?;
    let npix = width_us
        .checked_mul(height_us)
        .filter(|&n| n <= MAX_IMAGE_PIXELS)
        .ok_or_else(|| format!("PPM dimensions {width}x{height} too large"))?;
    let maxval = maxval as u32;
    let samples = npix * CHANNELS;
    let mut rgb = Vec::with_capacity(samples);

    if magic == b"P6" {
        // The header ends with a single whitespace character (CRLF counts as one line ending).
        // Comments are allowed before that terminator.
        loop {
            if pos >= data.len() {
                return Err("truncated PPM header (missing raster)".to_string());
            }
            match data[pos] {
                b'#' => {
                    while pos < data.len() && data[pos] != b'\n' && data[pos] != b'\r' {
                        pos += 1;
                    }
                }
                b'\r' => {
                    pos += 1;
                    if pos < data.len() && data[pos] == b'\n' {
                        pos += 1;
                    }
                    break;
                }
                b if is_pnm_space(b) => {
                    pos += 1;
                    break;
                }
                other => {
                    return Err(format!(
                        "invalid PPM header terminator byte 0x{other:02x} after maxval"
                    ));
                }
            }
        }
        if maxval < 256 {
            if data.len() - pos < samples {
                return Err(format!(
                    "truncated PPM raster: have {} bytes, need {samples}",
                    data.len() - pos
                ));
            }
            if maxval == 255 {
                rgb.extend_from_slice(&data[pos..pos + samples]);
            } else {
                rgb.extend(data[pos..pos + samples].iter().map(|&b| scale_pnm_sample(b as u32, maxval)));
            }
        } else {
            let need = samples * 2;
            if data.len() - pos < need {
                return Err(format!("truncated 16-bit PPM raster: have {} bytes, need {need}", data.len() - pos));
            }
            for i in 0..samples {
                let v = ((data[pos + 2 * i] as u32) << 8) | data[pos + 2 * i + 1] as u32;
                rgb.push(scale_pnm_sample(v, maxval));
            }
        }
    } else {
        // P3: ASCII samples.
        for i in 0..samples {
            let tok = ppm_token(data, &mut pos)?;
            let s = std::str::from_utf8(tok).map_err(|_| format!("invalid PPM P3 sample at index {i}"))?;
            let v: u32 = s.parse().map_err(|_| format!("invalid PPM P3 sample {s:?}"))?;
            if v > maxval {
                return Err(format!("PPM P3 sample {v} exceeds maxval {maxval}"));
            }
            rgb.push(scale_pnm_sample(v, maxval));
        }
    }
    Ok(RgbImage { width: width_us, height: height_us, rgb })
}

// ============================================================================================
// BMP (uncompressed 24/32-bit)
// ============================================================================================

fn bmp_u16(data: &[u8], off: usize) -> Result<u16, String> {
    data.get(off..off + 2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .ok_or_else(|| "truncated BMP header".to_string())
}

fn bmp_u32(data: &[u8], off: usize) -> Result<u32, String> {
    data.get(off..off + 4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .ok_or_else(|| "truncated BMP header".to_string())
}

fn bmp_i32(data: &[u8], off: usize) -> Result<i32, String> {
    Ok(bmp_u32(data, off)? as i32)
}

fn decode_bmp(data: &[u8]) -> Result<RgbImage, String> {
    if data.len() < 26 || &data[..2] != b"BM" {
        return Err("not a BMP file".to_string());
    }
    let data_offset = bmp_u32(data, 10)? as usize;
    let dib_size = bmp_u32(data, 14)? as usize;

    let (width, height, top_down, bpp, compression): (usize, usize, bool, u16, u32);

    if dib_size == 12 {
        // BITMAPCOREHEADER (OS/2): 24-bit uncompressed only.
        let w = bmp_u16(data, 18)? as usize;
        let h = bmp_u16(data, 20)? as usize;
        let planes = bmp_u16(data, 22)?;
        let bits = bmp_u16(data, 24)?;
        if planes != 1 {
            return Err(format!("unsupported BMP core header planes={planes}"));
        }
        if w == 0 || h == 0 {
            return Err("BMP has zero width or height".to_string());
        }
        width = w;
        height = h;
        top_down = false;
        bpp = bits;
        compression = 0;
    } else if dib_size >= 40 {
        if data.len() < 14 + dib_size {
            return Err("truncated BMP DIB header".to_string());
        }
        let w = bmp_i32(data, 18)?;
        let h = bmp_i32(data, 22)?;
        let planes = bmp_u16(data, 26)?;
        let bits = bmp_u16(data, 28)?;
        let comp = bmp_u32(data, 30)?;
        if planes != 1 {
            return Err(format!("unsupported BMP planes={planes}"));
        }
        if w <= 0 || h == 0 {
            return Err(format!("invalid BMP dimensions {w}x{h}"));
        }
        width = w as usize;
        height = (h as i64).unsigned_abs() as usize;
        top_down = h < 0;
        bpp = bits;
        compression = comp;
        if compression == 3 {
            // BI_BITFIELDS: only the standard BGRA layout is accepted (masks sit right after the
            // 40-byte basic header even for V4/V5 headers).
            if bpp != 32 {
                return Err(format!("unsupported BMP BITFIELDS bit depth {bpp}"));
            }
            let (rm, gm, bm) = (bmp_u32(data, 54)?, bmp_u32(data, 58)?, bmp_u32(data, 62)?);
            if !(rm == 0x00FF_0000 && gm == 0x0000_FF00 && bm == 0x0000_00FF) {
                return Err(format!("unsupported BMP bitfield masks r={rm:#010x} g={gm:#010x} b={bm:#010x}"));
            }
        }
    } else {
        return Err(format!("unsupported BMP DIB header size {dib_size}"));
    }

    if bpp != 24 && bpp != 32 {
        return Err(format!("unsupported BMP bit depth {bpp} (only uncompressed 24/32-bit is supported)"));
    }
    if compression != 0 && compression != 3 {
        return Err(format!("unsupported BMP compression {compression} (only BI_RGB / BI_BITFIELDS)"));
    }
    if compression == 3 && bpp != 32 {
        return Err("BMP BI_BITFIELDS is only supported for 32-bit images".to_string());
    }

    let pixels = width
        .checked_mul(height)
        .filter(|&n| n <= MAX_IMAGE_PIXELS)
        .ok_or_else(|| format!("BMP dimensions {width}x{height} too large"))?;
    let bytes_pp = (bpp / 8) as usize;
    let row_bytes = width.checked_mul(bytes_pp).ok_or("BMP row size overflow")?;
    let stride = (row_bytes + 3) & !3;
    let image_bytes = stride.checked_mul(height).ok_or("BMP image size overflow")?;
    let end = data_offset.checked_add(image_bytes).ok_or("BMP data offset overflow")?;
    if data_offset > data.len() || end > data.len() {
        return Err(format!(
            "truncated BMP pixel data: need {} bytes at offset {data_offset}, file has {}",
            image_bytes,
            data.len()
        ));
    }

    let mut rgb = vec![0u8; pixels * CHANNELS];
    for y in 0..height {
        let src_row = if top_down { y } else { height - 1 - y };
        let row_start = data_offset + src_row * stride;
        let dst_row = &mut rgb[y * width * CHANNELS..(y + 1) * width * CHANNELS];
        for x in 0..width {
            let p = row_start + x * bytes_pp;
            dst_row[x * 3] = data[p + 2]; // R (stored BGR)
            dst_row[x * 3 + 1] = data[p + 1]; // G
            dst_row[x * 3 + 2] = data[p]; // B
        }
    }
    Ok(RgbImage { width, height, rgb })
}

// ============================================================================================
// PNG decoder (CRC32 + zlib inflate + PNG unfiltering)
// ============================================================================================

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Byte-at-a-time CRC32 table (polynomial 0xEDB8_8320), generated at compile time.
/// Produces exactly the same checksums as the per-bit loop it replaces.
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn crc32_update(mut crc: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        crc = CRC32_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}

fn adler32(bytes: &[u8]) -> u32 {
    // Deferred modulo: 5552 is zlib's NMAX, the longest run for which the u32
    // accumulators cannot overflow before reduction, so results are identical
    // to reducing after every byte.
    const NMAX: usize = 5552;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for chunk in bytes.chunks(NMAX) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= 65_521;
        b %= 65_521;
    }
    (b << 16) | a
}

/// LSB-first bit reader over a byte slice with a 64-bit lookahead buffer.
struct Inflater<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    nbits: u32,
}

impl<'a> Inflater<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, buf: 0, nbits: 0 }
    }

    fn refill(&mut self) {
        while self.nbits <= 56 && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << self.nbits;
            self.pos += 1;
            self.nbits += 8;
        }
    }

    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        if self.nbits < n {
            self.refill();
            if self.nbits < n {
                return Err("unexpected end of deflate stream".to_string());
            }
        }
        let v = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.nbits -= n;
        Ok(v)
    }

    /// Discards bits up to the next byte boundary.
    fn align_byte(&mut self) {
        let drop = self.nbits & 7;
        self.buf >>= drop;
        self.nbits -= drop;
    }

    /// Appends `len` whole bytes (stream must be byte-aligned).
    fn read_aligned(&mut self, out: &mut Vec<u8>, mut len: usize, limit: usize) -> Result<(), String> {
        if out.len().saturating_add(len) > limit {
            return Err("deflate output exceeds expected image size".to_string());
        }
        while len > 0 && self.nbits >= 8 {
            out.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.nbits -= 8;
            len -= 1;
        }
        if len > 0 {
            // After align_byte(), nbits is a multiple of 8, so nbits == 0 here and pos is byte aligned.
            if self.pos + len > self.data.len() {
                return Err("unexpected end of deflate stream in stored block".to_string());
            }
            out.extend_from_slice(&self.data[self.pos..self.pos + len]);
            self.pos += len;
        }
        Ok(())
    }
}

fn reverse_low_bits(mut v: u32, n: u32) -> u32 {
    let mut r = 0u32;
    for _ in 0..n {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

const HUFF_FAST_BITS: u32 = 9;
const HUFF_FAST_SIZE: usize = 1 << HUFF_FAST_BITS;

/// Canonical Huffman table for DEFLATE, with a 9-bit fast lookup table.
#[derive(Clone)]
struct Huffman {
    /// `(len << 12) | symbol` for codes of length <= 9, 0 if the lookup needs the slow path.
    fast: Vec<u16>,
    count: [u16; 16],
    first_code: [i32; 16],
    first_idx: [u16; 16],
    symbols: Vec<u16>,
}

impl Huffman {
    fn new(lengths: &[u8]) -> Result<Self, String> {
        let mut count = [0u16; 16];
        for &l in lengths {
            if l > 15 {
                return Err("invalid huffman code length".to_string());
            }
            if l > 0 {
                count[l as usize] += 1;
            }
        }
        // Reject oversubscribed trees.
        let mut left: i32 = 1;
        for l in 1..=15 {
            left <<= 1;
            left -= count[l] as i32;
            if left < 0 {
                return Err("oversubscribed huffman tree".to_string());
            }
        }
        let mut first_code = [0i32; 16];
        let mut first_idx = [0u16; 16];
        let mut code = 0i32;
        let mut idx = 0u16;
        for l in 1..=15 {
            code = (code + count[l - 1] as i32) << 1;
            first_code[l] = code;
            first_idx[l] = idx;
            idx += count[l];
        }
        let mut symbols = vec![0u16; idx as usize];
        let mut next = first_idx;
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let slot = &mut next[l as usize];
                symbols[*slot as usize] = sym as u16;
                *slot += 1;
            }
        }
        // Fast table for codes of length <= HUFF_FAST_BITS.
        let mut fast = vec![0u16; HUFF_FAST_SIZE];
        let mut next_code = first_code;
        for (sym, &l8) in lengths.iter().enumerate() {
            let l = l8 as usize;
            if l == 0 {
                continue;
            }
            let c = next_code[l];
            next_code[l] += 1;
            if l as u32 <= HUFF_FAST_BITS {
                let rev = reverse_low_bits(c as u32, l as u32) as usize;
                let entry = ((l as u16) << 12) | (sym as u16);
                let step = 1usize << l;
                let mut j = rev;
                while j < HUFF_FAST_SIZE {
                    fast[j] = entry;
                    j += step;
                }
            }
        }
        Ok(Self { fast, count, first_code, first_idx, symbols })
    }

    fn decode(&self, inf: &mut Inflater) -> Result<u16, String> {
        inf.refill();
        let peek = (inf.buf & (HUFF_FAST_SIZE as u64 - 1)) as usize;
        let entry = self.fast[peek];
        let len = (entry >> 12) as u32;
        if len != 0 && len <= inf.nbits {
            inf.buf >>= len;
            inf.nbits -= len;
            return Ok(entry & 0x0FFF);
        }
        // Slow path: canonical canonical-code decoding one bit at a time.
        let mut code = 0i32;
        for l in 1..=15u32 {
            let bit = inf.read_bits(1)? as i32;
            code = (code << 1) | bit;
            let c = self.count[l as usize] as i32;
            if c > 0 {
                let d = code - self.first_code[l as usize];
                if d >= 0 && d < c {
                    return Ok(self.symbols[self.first_idx[l as usize] as usize + d as usize]);
                }
            }
        }
        Err("invalid huffman code in deflate stream".to_string())
    }
}

const LEN_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227,
    258,
];
const LEN_EXTRA: [u32; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
    8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const CODE_LEN_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

fn inflate_fixed_tables() -> (Huffman, Huffman) {
    // The fixed literal/distance trees never change; build them once instead of
    // re-scattering hundreds of table entries for every fixed block.
    static FIXED: std::sync::OnceLock<(Huffman, Huffman)> = std::sync::OnceLock::new();
    FIXED
        .get_or_init(|| {
            let mut lit_lens = [0u8; 288];
            for (i, l) in lit_lens.iter_mut().enumerate() {
                *l = match i {
                    0..=143 => 8,
                    144..=255 => 9,
                    256..=279 => 7,
                    _ => 8,
                };
            }
            let dist_lens = [5u8; 32];
            (
                Huffman::new(&lit_lens).expect("fixed literal tree"),
                Huffman::new(&dist_lens).expect("fixed distance tree"),
            )
        })
        .clone()
}

/// Inflates a raw DEFLATE stream (RFC 1951) into `out`, failing if the output would exceed `limit`.
fn inflate_into(inf: &mut Inflater, out: &mut Vec<u8>, limit: usize) -> Result<(), String> {
    loop {
        let bfinal = inf.read_bits(1)?;
        let btype = inf.read_bits(2)?;
        match btype {
            0 => {
                // Stored block.
                inf.align_byte();
                let len = inf.read_bits(16)? as usize;
                let nlen = inf.read_bits(16)? as usize;
                if len ^ 0xFFFF != nlen {
                    return Err("corrupt deflate stored block (LEN/NLEN mismatch)".to_string());
                }
                inf.read_aligned(out, len, limit)?;
            }
            1 | 2 => {
                let (lit, dist) = if btype == 1 {
                    inflate_fixed_tables()
                } else {
                    let hlit = inf.read_bits(5)? as usize + 257;
                    let hdist = inf.read_bits(5)? as usize + 1;
                    let hclen = inf.read_bits(4)? as usize + 4;
                    if hlit > 286 || hdist > 30 {
                        return Err(format!("invalid deflate dynamic header (hlit={hlit}, hdist={hdist})"));
                    }
                    let mut cl_lens = [0u8; 19];
                    for &idx in CODE_LEN_ORDER.iter().take(hclen) {
                        cl_lens[idx] = inf.read_bits(3)? as u8;
                    }
                    let cl_tree = Huffman::new(&cl_lens)?;
                    let total = hlit + hdist;
                    let mut lens = vec![0u8; total];
                    let mut i = 0usize;
                    while i < total {
                        let sym = cl_tree.decode(inf)?;
                        match sym {
                            0..=15 => {
                                lens[i] = sym as u8;
                                i += 1;
                            }
                            16 => {
                                if i == 0 {
                                    return Err("deflate: repeat code 16 with no previous length".to_string());
                                }
                                let prev = lens[i - 1];
                                let rep = 3 + inf.read_bits(2)? as usize;
                                if i + rep > total {
                                    return Err("deflate: code length repeat overflows table".to_string());
                                }
                                for _ in 0..rep {
                                    lens[i] = prev;
                                    i += 1;
                                }
                            }
                            17 => {
                                let rep = 3 + inf.read_bits(3)? as usize;
                                if i + rep > total {
                                    return Err("deflate: zero repeat overflows table".to_string());
                                }
                                i += rep;
                            }
                            18 => {
                                let rep = 11 + inf.read_bits(7)? as usize;
                                if i + rep > total {
                                    return Err("deflate: long zero repeat overflows table".to_string());
                                }
                                i += rep;
                            }
                            _ => return Err("deflate: invalid code length symbol".to_string()),
                        }
                    }
                    if lens[256] == 0 {
                        return Err("deflate: literal/length tree has no end-of-block code".to_string());
                    }
                    (Huffman::new(&lens[..hlit])?, Huffman::new(&lens[hlit..])?)
                };

                // Decode symbols until end-of-block.
                loop {
                    let sym = lit.decode(inf)? as usize;
                    if sym < 256 {
                        if out.len() >= limit {
                            return Err("deflate output exceeds expected image size".to_string());
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let li = sym - 257;
                        if li >= LEN_BASE.len() {
                            return Err(format!("deflate: invalid length symbol {sym}"));
                        }
                        let length = LEN_BASE[li] + inf.read_bits(LEN_EXTRA[li])? as usize;
                        let dsym = dist.decode(inf)? as usize;
                        if dsym >= DIST_BASE.len() {
                            return Err(format!("deflate: invalid distance symbol {dsym}"));
                        }
                        let distance = DIST_BASE[dsym] + inf.read_bits(DIST_EXTRA[dsym])? as usize;
                        if distance == 0 || distance > out.len() {
                            return Err("deflate: distance points before start of output".to_string());
                        }
                        if out.len() + length > limit {
                            return Err("deflate output exceeds expected image size".to_string());
                        }
                        // Byte-by-byte semantics: each appended byte becomes source for
                        // later bytes when the match overlaps its own output. Copying
                        // in chunks of at most `distance` bytes from a stack snapshot
                        // preserves that exactly (each chunk reads only already-
                        // written bytes) while letting the copy run as memmove.
                        // Match lengths are at most 258, so the snapshot fits on stack.
                        let mut copied = 0usize;
                        while copied < length {
                            let chunk = (length - copied).min(distance);
                            let src = out.len() - distance;
                            let mut tmp = [0u8; 258];
                            tmp[..chunk].copy_from_slice(&out[src..src + chunk]);
                            out.extend_from_slice(&tmp[..chunk]);
                            copied += chunk;
                        }
                    }
                }
            }
            _ => return Err("deflate: invalid block type 3".to_string()),
        }
        if bfinal == 1 {
            break;
        }
    }
    Ok(())
}

/// Decompresses a zlib stream (RFC 1950), verifying header and Adler-32 checksum.
fn zlib_decompress(data: &[u8], limit: usize) -> Result<Vec<u8>, String> {
    if data.len() < 6 {
        return Err("zlib stream too short".to_string());
    }
    let cmf = data[0];
    let flg = data[1];
    if cmf & 0x0F != 8 {
        return Err(format!("zlib: unsupported compression method {}", cmf & 0x0F));
    }
    if cmf >> 4 > 7 {
        return Err("zlib: invalid window size".to_string());
    }
    if ((cmf as u16) << 8 | flg as u16) % 31 != 0 {
        return Err("zlib: header checksum mismatch".to_string());
    }
    if flg & 0x20 != 0 {
        return Err("zlib: preset dictionary not supported".to_string());
    }
    let payload = &data[2..];
    let mut inf = Inflater::new(payload);
    // PNG callers pass the exact expected inflated size; reserve it (capped) up
    // front instead of paying repeated Vec growth copies.
    let mut out = Vec::with_capacity(limit.min(1 << 26));
    inflate_into(&mut inf, &mut out, limit)?;
    // Locate the Adler-32 trailer: bytes loaded into the bit buffer but not consumed are whole
    // bytes (nbits is a multiple of 8 here), so the stream ended at pos - nbits/8.
    inf.align_byte();
    let consumed = inf.pos - (inf.nbits / 8) as usize;
    let trailer = 2 + consumed;
    if trailer + 4 > data.len() {
        return Err("zlib: missing Adler-32 trailer".to_string());
    }
    let expected = u32::from_be_bytes([data[trailer], data[trailer + 1], data[trailer + 2], data[trailer + 3]]);
    let actual = adler32(&out);
    if actual != expected {
        return Err(format!("zlib: Adler-32 mismatch (stored {expected:#010x}, computed {actual:#010x})"));
    }
    Ok(out)
}

fn png_paeth(a: i32, b: i32, c: i32) -> i32 {
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Reverses one PNG scanline filter into `dst` (`dst.len() == src.len() == row_bytes`),
/// reading the already-unfiltered previous row from `prev` when present.
fn unfilter_row_into(filter: u8, src: &[u8], prev: Option<&[u8]>, bpp: usize, dst: &mut [u8]) -> Result<(), String> {
    match filter {
        0 => dst.copy_from_slice(src),
        1 => {
            for x in 0..dst.len() {
                let a = if x >= bpp { dst[x - bpp] } else { 0 };
                dst[x] = src[x].wrapping_add(a);
            }
        }
        2 => match prev {
            Some(p) => {
                for (d, (s, b)) in dst.iter_mut().zip(src.iter().zip(p.iter())) {
                    *d = s.wrapping_add(*b);
                }
            }
            None => dst.copy_from_slice(src),
        },
        3 => match prev {
            Some(p) => {
                for x in 0..dst.len() {
                    let a = if x >= bpp { dst[x - bpp] as u32 } else { 0 };
                    dst[x] = src[x].wrapping_add(((a + p[x] as u32) >> 1) as u8);
                }
            }
            None => {
                for x in 0..dst.len() {
                    let a = if x >= bpp { dst[x - bpp] as u32 } else { 0 };
                    dst[x] = src[x].wrapping_add((a >> 1) as u8);
                }
            }
        },
        4 => match prev {
            Some(p) => {
                for x in 0..dst.len() {
                    let a = if x >= bpp { dst[x - bpp] as i32 } else { 0 };
                    let b = p[x] as i32;
                    let c = if x >= bpp { p[x - bpp] as i32 } else { 0 };
                    dst[x] = src[x].wrapping_add(png_paeth(a, b, c) as u8);
                }
            }
            // Paeth(a, 0, 0) == a, so a first row filters exactly like Sub.
            None => {
                for x in 0..dst.len() {
                    let a = if x >= bpp { dst[x - bpp] } else { 0 };
                    dst[x] = src[x].wrapping_add(a);
                }
            }
        },
        other => return Err(format!("invalid PNG filter type {other}")),
    }
    Ok(())
}

/// Reverses PNG scanline filters for one (non-interlaced or Adam7-pass) image.
/// `raw.len()` must be `height * (row_bytes + 1)`.
fn png_unfilter(raw: &[u8], width: usize, height: usize, bits_per_pixel: usize, bpp: usize) -> Result<Vec<u8>, String> {
    let row_bytes = (width * bits_per_pixel + 7) / 8;
    let stride = row_bytes + 1;
    if raw.len() != height * stride {
        return Err(format!("internal PNG pass size mismatch: {} vs {}", raw.len(), height * stride));
    }
    let mut out = vec![0u8; height * row_bytes];
    for y in 0..height {
        let filter = raw[y * stride];
        let src = &raw[y * stride + 1..y * stride + 1 + row_bytes];
        let (done, rest) = out.split_at_mut(y * row_bytes);
        let row = &mut rest[..row_bytes];
        let prev: Option<&[u8]> = if y > 0 { Some(&done[(y - 1) * row_bytes..y * row_bytes]) } else { None };
        unfilter_row_into(filter, src, prev, bpp, row)?;
    }
    Ok(out)
}

/// Extracts one sample (0..255) from a packed PNG scanline.
fn png_sample(row: &[u8], sample_idx: usize, bit_depth: u8, scale: bool) -> u8 {
    match bit_depth {
        1 | 2 | 4 => {
            let d = bit_depth as usize;
            let bit = sample_idx * d;
            let byte = row[bit / 8];
            let shift = 8 - d - (bit % 8);
            let v = ((byte >> shift) & ((1u8 << d) - 1)) as u32;
            if scale {
                (v * 255 / ((1u32 << d) - 1)) as u8
            } else {
                v as u8
            }
        }
        8 => row[sample_idx],
        16 => row[sample_idx * 2], // high byte of big-endian 16-bit sample
        _ => 0,
    }
}

/// Expands one unfiltered scanline into RGB8 (`width * 3` bytes in `dst`); alpha is dropped.
/// The common 8/16-bit layouts get dedicated loops (bit-identical to the generic
/// per-sample expansion); sub-byte grayscale and palette images use the generic path.
fn expand_row(row: &[u8], width: usize, color_type: u8, bit_depth: u8, palette: &[[u8; 3]], dst: &mut [u8]) -> Result<(), String> {
    debug_assert_eq!(dst.len(), width * 3);
    match (color_type, bit_depth) {
        (2, 8) => dst.copy_from_slice(&row[..width * 3]),
        (2, 16) => {
            for x in 0..width {
                dst[x * 3] = row[x * 6];
                dst[x * 3 + 1] = row[x * 6 + 2];
                dst[x * 3 + 2] = row[x * 6 + 4];
            }
        }
        (6, 8) => {
            for x in 0..width {
                dst[x * 3] = row[x * 4];
                dst[x * 3 + 1] = row[x * 4 + 1];
                dst[x * 3 + 2] = row[x * 4 + 2];
            }
        }
        (6, 16) => {
            for x in 0..width {
                dst[x * 3] = row[x * 8];
                dst[x * 3 + 1] = row[x * 8 + 2];
                dst[x * 3 + 2] = row[x * 8 + 4];
            }
        }
        (0, 8) | (4, 8) => {
            let step = if color_type == 0 { 1 } else { 2 };
            for x in 0..width {
                let g = row[x * step];
                dst[x * 3] = g;
                dst[x * 3 + 1] = g;
                dst[x * 3 + 2] = g;
            }
        }
        (0, 16) | (4, 16) => {
            let step = if color_type == 0 { 2 } else { 4 };
            for x in 0..width {
                let g = row[x * step];
                dst[x * 3] = g;
                dst[x * 3 + 1] = g;
                dst[x * 3 + 2] = g;
            }
        }
        _ => match color_type {
            0 => {
                for x in 0..width {
                    let g = png_sample(row, x, bit_depth, true);
                    dst[x * 3] = g;
                    dst[x * 3 + 1] = g;
                    dst[x * 3 + 2] = g;
                }
            }
            3 => {
                for x in 0..width {
                    let idx = png_sample(row, x, bit_depth, false) as usize;
                    let p = palette.get(idx).ok_or_else(|| {
                        format!("PNG palette index {idx} out of range (palette has {} entries)", palette.len())
                    })?;
                    dst[x * 3..x * 3 + 3].copy_from_slice(p);
                }
            }
            4 => {
                for x in 0..width {
                    let g = png_sample(row, x * 2, bit_depth, true);
                    dst[x * 3] = g;
                    dst[x * 3 + 1] = g;
                    dst[x * 3 + 2] = g;
                }
            }
            other => return Err(format!("unsupported PNG color type {other}")),
        },
    }
    Ok(())
}

/// Expands one unfiltered scanline into RGB8 appended to `out` (reset per call);
/// alpha is dropped. Retained for the Adam7 path, which scatters rows afterwards.
fn png_expand_row(row: &[u8], width: usize, color_type: u8, bit_depth: u8, palette: &[[u8; 3]], out: &mut Vec<u8>) -> Result<(), String> {
    out.clear();
    out.resize(width * 3, 0);
    expand_row(row, width, color_type, bit_depth, palette, out)
}

/// Adam7 interlace passes: (x_start, y_start, x_step, y_step).
const ADAM7_PASSES: [(usize, usize, usize, usize); 7] =
    [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)];

fn png_pass_dims(full: usize, start: usize, step: usize) -> usize {
    if full > start {
        (full - start + step - 1) / step
    } else {
        0
    }
}

#[derive(Clone, Copy, Debug)]
struct PngHeader {
    width: usize,
    height: usize,
    bit_depth: u8,
    color_type: u8,
    interlace: u8,
}

fn decode_png(data: &[u8]) -> Result<RgbImage, String> {
    if data.len() < 8 || data[..8] != PNG_SIGNATURE {
        return Err("not a PNG file (bad signature)".to_string());
    }
    let mut pos = 8usize;
    let mut header: Option<PngHeader> = None;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut idat: Vec<u8> = Vec::new();
    let mut seen_iend = false;

    while pos + 12 <= data.len() {
        let len = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let ctype = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let dstart = pos + 8;
        let dend = dstart.checked_add(len).ok_or("PNG chunk length overflow")?;
        let crc_end = dend.checked_add(4).ok_or("PNG chunk length overflow")?;
        if crc_end > data.len() {
            return Err("truncated PNG chunk".to_string());
        }
        let cdata = &data[dstart..dend];
        let stored_crc =
            u32::from_be_bytes([data[dend], data[dend + 1], data[dend + 2], data[dend + 3]]);
        let critical = ctype[0] & 0x20 == 0;
        if critical {
            let actual_crc = !crc32_update(crc32_update(0xFFFF_FFFF, &ctype), cdata);
            if actual_crc != stored_crc {
                return Err(format!(
                    "PNG CRC mismatch in chunk {:?} (stored {stored_crc:#010x}, computed {actual_crc:#010x})",
                    String::from_utf8_lossy(&ctype)
                ));
            }
        }

        if &ctype == b"IHDR" {
            if header.is_some() {
                return Err("PNG has multiple IHDR chunks".to_string());
            }
            if len != 13 {
                return Err(format!("invalid PNG IHDR length {len}"));
            }
            let w = u32::from_be_bytes([cdata[0], cdata[1], cdata[2], cdata[3]]) as usize;
            let h = u32::from_be_bytes([cdata[4], cdata[5], cdata[6], cdata[7]]) as usize;
            let bit_depth = cdata[8];
            let color_type = cdata[9];
            let compression = cdata[10];
            let filter_method = cdata[11];
            let interlace = cdata[12];
            if w == 0 || h == 0 || w > MAX_IMAGE_PIXELS || h > MAX_IMAGE_PIXELS || w.saturating_mul(h) > MAX_IMAGE_PIXELS {
                return Err(format!("invalid or unsupported PNG dimensions {w}x{h}"));
            }
            if compression != 0 || filter_method != 0 {
                return Err(format!("unsupported PNG compression/filter method {compression}/{filter_method}"));
            }
            if interlace > 1 {
                return Err(format!("unsupported PNG interlace method {interlace}"));
            }
            let valid = match color_type {
                0 => matches!(bit_depth, 1 | 2 | 4 | 8 | 16),
                2 => matches!(bit_depth, 8 | 16),
                3 => matches!(bit_depth, 1 | 2 | 4 | 8),
                4 | 6 => matches!(bit_depth, 8 | 16),
                _ => false,
            };
            if !valid {
                return Err(format!("unsupported PNG color type {color_type} with bit depth {bit_depth}"));
            }
            header = Some(PngHeader { width: w, height: h, bit_depth, color_type, interlace });
        } else if &ctype == b"PLTE" {
            if header.is_none() {
                return Err("PNG PLTE chunk before IHDR".to_string());
            }
            if len % 3 != 0 || len == 0 || len > 768 {
                return Err(format!("invalid PNG PLTE chunk length {len}"));
            }
            palette = cdata.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        } else if &ctype == b"IDAT" {
            if header.is_none() {
                return Err("PNG IDAT chunk before IHDR".to_string());
            }
            idat.extend_from_slice(cdata);
        } else if &ctype == b"IEND" {
            seen_iend = true;
            break;
        } else if critical {
            return Err(format!("unsupported critical PNG chunk {:?}", String::from_utf8_lossy(&ctype)));
        }
        pos = crc_end;
    }

    let hdr = header.ok_or("PNG missing IHDR chunk")?;
    if idat.is_empty() {
        return Err("PNG has no IDAT data".to_string());
    }
    if !seen_iend {
        return Err("PNG missing IEND chunk (truncated file?)".to_string());
    }
    if hdr.color_type == 3 && palette.is_empty() {
        return Err("indexed PNG is missing its PLTE palette".to_string());
    }

    let channels: usize = match hdr.color_type {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => unreachable!(),
    };
    let bit_depth = hdr.bit_depth as usize;
    let bits_per_pixel = channels * bit_depth;
    let filter_bpp = ((bits_per_pixel + 7) / 8).max(1);

    // Compute the exact expected inflated size to bound the inflater.
    let mut expected = 0usize;
    if hdr.interlace == 0 {
        let row_bytes = (hdr.width * bits_per_pixel + 7) / 8;
        expected = (row_bytes + 1) * hdr.height;
    } else {
        for &(x0, y0, dx, dy) in ADAM7_PASSES.iter() {
            let pw = png_pass_dims(hdr.width, x0, dx);
            let ph = png_pass_dims(hdr.height, y0, dy);
            if pw > 0 && ph > 0 {
                let row_bytes = (pw * bits_per_pixel + 7) / 8;
                expected += (row_bytes + 1) * ph;
            }
        }
    }
    let raw = zlib_decompress(&idat, expected)?;
    if raw.len() != expected {
        return Err(format!("PNG image data has {} bytes, expected {expected}", raw.len()));
    }

    let mut rgb = vec![0u8; hdr.width * hdr.height * 3];
    let mut row_rgb: Vec<u8> = Vec::new();
    let mut offset = 0usize;

    if hdr.interlace == 0 {
        // Fused unfilter+expand, one row at a time: no full-size unfiltered copy.
        let row_bytes = (hdr.width * bits_per_pixel + 7) / 8;
        let stride = row_bytes + 1;
        if hdr.color_type == 2 && hdr.bit_depth == 8 {
            // RGB8: unfiltered rows are already the RGB output, so unfilter
            // straight into the destination rows.
            for y in 0..hdr.height {
                let filter = raw[y * stride];
                let src = &raw[y * stride + 1..y * stride + 1 + row_bytes];
                let (done, rest) = rgb.split_at_mut(y * row_bytes);
                let prev: Option<&[u8]> = if y > 0 { Some(&done[(y - 1) * row_bytes..y * row_bytes]) } else { None };
                unfilter_row_into(filter, src, prev, filter_bpp, &mut rest[..row_bytes])?;
            }
        } else {
            let mut cur = vec![0u8; row_bytes];
            let mut prev_buf = vec![0u8; row_bytes];
            for y in 0..hdr.height {
                let filter = raw[y * stride];
                let src = &raw[y * stride + 1..y * stride + 1 + row_bytes];
                let prev: Option<&[u8]> = if y > 0 { Some(&prev_buf[..]) } else { None };
                unfilter_row_into(filter, src, prev, filter_bpp, &mut cur)?;
                expand_row(&cur, hdr.width, hdr.color_type, hdr.bit_depth, &palette, &mut rgb[y * hdr.width * 3..(y + 1) * hdr.width * 3])?;
                std::mem::swap(&mut cur, &mut prev_buf);
            }
        }
    } else {
        for &(x0, y0, dx, dy) in ADAM7_PASSES.iter() {
            let pw = png_pass_dims(hdr.width, x0, dx);
            let ph = png_pass_dims(hdr.height, y0, dy);
            if pw == 0 || ph == 0 {
                continue;
            }
            let row_bytes = (pw * bits_per_pixel + 7) / 8;
            let pass_len = (row_bytes + 1) * ph;
            let pass_raw = &raw[offset..offset + pass_len];
            offset += pass_len;
            let rows = png_unfilter(pass_raw, pw, ph, bits_per_pixel, filter_bpp)?;
            for py in 0..ph {
                png_expand_row(&rows[py * row_bytes..(py + 1) * row_bytes], pw, hdr.color_type, hdr.bit_depth, &palette, &mut row_rgb)?;
                let y = y0 + py * dy;
                for px in 0..pw {
                    let x = x0 + px * dx;
                    let dst = (y * hdr.width + x) * 3;
                    rgb[dst..dst + 3].copy_from_slice(&row_rgb[px * 3..px * 3 + 3]);
                }
            }
        }
    }
    Ok(RgbImage { width: hdr.width, height: hdr.height, rgb })
}

// ============================================================================================
// Bicubic resize (torchvision uint8 antialiased bicubic, exact fixed-point scheme)
// ============================================================================================

/// Keys cubic convolution kernel with a = -0.5 (PIL / torchvision antialias bicubic).
fn cubic_aa(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    } else {
        0.0
    }
}

/// Per-output-pixel filter taps for one axis, with weights quantized to int16.
struct AxisFilter {
    starts: Vec<usize>,
    counts: Vec<usize>,
    weights: Vec<i16>,
    stride: usize,
    precision: u32,
    /// True when every tap accumulator provably fits in i32: for every output,
    /// `rounding + 255 * sum_j |w_j| <= i32::MAX` (partial sums are bounded by
    /// the same quantity), so the i32 kernels are bit-identical to the i64 ones.
    i32_safe: bool,
}

/// Builds the antialiased bicubic filter for resampling one axis from `in_size` to `out_size`.
///
/// Follows PyTorch's `_compute_indices_min_size_weights_aa` + `_convert_weights_to_int16`:
/// support is scaled by `max(1, in/out)`, taps are clamped to the image (weights renormalized
/// over in-range taps, equivalent to edge clamping), and double weights are normalized then
/// quantized to int16 with the largest safe power-of-two precision (<= 22 bits).
fn compute_axis_filter(in_size: usize, out_size: usize) -> AxisFilter {
    let scale = in_size as f64 / out_size as f64;
    let support = if scale >= 1.0 { 2.0 * scale } else { 2.0 };
    let stride = (support.ceil() as usize) * 2 + 1;
    let inv_scale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };

    let mut starts = vec![0usize; out_size];
    let mut counts = vec![0usize; out_size];
    let mut w64 = vec![0f64; out_size * stride];
    let mut wt_max = 0.0f64;

    for i in 0..out_size {
        let center = scale * (i as f64 + 0.5);
        // C++ casts truncate toward zero before clamping, matching `as i64` then `.max(0)`.
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64);
        let xsize = if xmax > xmin as i64 { ((xmax - xmin as i64) as usize).min(stride) } else { 0 };
        starts[i] = xmin;
        counts[i] = xsize;

        let base = i * stride;
        let mut total = 0.0f64;
        for j in 0..xsize {
            let x = (j as f64 + xmin as f64 - center + 0.5) * inv_scale;
            let w = cubic_aa(x);
            w64[base + j] = w;
            total += w;
        }
        if total != 0.0 {
            let mut mx = 0.0f64;
            for j in 0..xsize {
                let w = w64[base + j] / total;
                w64[base + j] = w;
                if w > mx {
                    mx = w;
                }
            }
            wt_max = wt_max.max(mx);
        }
    }

    // Largest precision p in 0..22 such that max_weight * 2^p fits in int16.
    let mut precision: u32 = 22;
    for p in 0..22u32 {
        let next_value = (0.5 + wt_max * ((1u64 << (p + 1)) as f64)) as i64;
        if next_value >= (1i64 << 15) {
            precision = p;
            break;
        }
    }

    let mut weights = vec![0i16; out_size * stride];
    let mult = (1u64 << precision) as f64;
    for i in 0..out_size {
        let base = i * stride;
        for j in 0..counts[i] {
            let v = w64[base + j] * mult;
            let q = if v < 0.0 { (-0.5 + v) as i64 } else { (0.5 + v) as i64 };
            weights[base + j] = q.clamp(i16::MIN as i64, i16::MAX as i64) as i16;
        }
    }

    // Exact i32-accumulation bound from the quantized weights (see `i32_safe`).
    let max_abs_sum: i64 = (0..out_size)
        .map(|i| weights[i * stride..i * stride + counts[i]].iter().map(|w| i64::from(*w).abs()).sum::<i64>())
        .max()
        .unwrap_or(0);
    let i32_safe = precision >= 1 && (1i64 << (precision - 1)) + 255 * max_abs_sum <= i64::from(i32::MAX);

    AxisFilter { starts, counts, weights, stride, precision, i32_safe }
}

/// Worker count for a resample pass with the given work estimate. Small jobs stay
/// serial (thread spawn would cost more than they save); rows are independent, so
/// parallel results are bit-identical to the serial ones. `min_work` is per-pass:
/// a horizontal tap does three channel MACs on strided loads, a vertical tap one
/// MAC on a contiguous row (vectorized), and a patchify float one gather+store,
/// so their break-even work against ~40us/thread spawn differs (measured).
fn axis_threads(work: usize, min_work: usize) -> usize {
    if work < min_work {
        1
    } else {
        crate::pool::physical_cores().clamp(1, 8)
    }
}

/// Horizontal passes: ~3.7ns per tap-work unit serially (i32 segment kernel).
const H_MIN_WORK: usize = 200_000;
/// Vertical passes: ~0.4ns per tap-work unit serially (vectorized i32), so they
/// need much more work before spawning pays.
const V_MIN_WORK: usize = 1_000_000;
/// Patchify keeps the original 1M-float threshold: lowering it (and segment-gather
/// patchify variants) measured neutral at 640x480 in interleaved A/B (output
/// page-faults + spawn cost eat the parallel gain) and slower serially at 256x256.
const PATCHIFY_MIN_WORK: usize = 1_000_000;

/// Horizontal resample: RGB8 (in_w x height) -> RGB8 (out_w x height).
fn filter_horizontal(src: &[u8], height: usize, in_w: usize, out_w: usize, f: &AxisFilter) -> Vec<u8> {
    let mut out = vec![0u8; height * out_w * CHANNELS];
    let in_stride = in_w * CHANNELS;
    let out_stride = out_w * CHANNELS;
    let taps: usize = f.counts.iter().sum();
    let nthreads = axis_threads(height.saturating_mul(taps), H_MIN_WORK).min(height.max(1));
    // One output row: all three channels accumulate in a single tap loop, in the
    // same tap order (and with the same rounding offset) as three separate loops.
    // When `f.i32_safe` (proven at filter build), the identical integer products
    // accumulate in i32 over the exact-length source segment; integer addition
    // is exact, so results are bit-identical to the i64 path.
    let row_kernel = |y: usize, src: &[u8], dst: &mut [u8], f: &AxisFilter| {
        let row = &src[y * in_stride..(y + 1) * in_stride];
        if f.i32_safe {
            let rounding: i32 = 1i32 << (f.precision - 1);
            for x in 0..out_w {
                let start = f.starts[x];
                let count = f.counts[x];
                let ws = &f.weights[x * f.stride..x * f.stride + count];
                let seg = &row[start * CHANNELS..(start + count) * CHANNELS];
                let (mut a0, mut a1, mut a2) = (rounding, rounding, rounding);
                for (px, &w) in seg.chunks_exact(CHANNELS).zip(ws.iter()) {
                    let w = i32::from(w);
                    a0 += i32::from(px[0]) * w;
                    a1 += i32::from(px[1]) * w;
                    a2 += i32::from(px[2]) * w;
                }
                dst[x * CHANNELS] = (a0 >> f.precision).clamp(0, 255) as u8;
                dst[x * CHANNELS + 1] = (a1 >> f.precision).clamp(0, 255) as u8;
                dst[x * CHANNELS + 2] = (a2 >> f.precision).clamp(0, 255) as u8;
            }
        } else {
            let rounding: i64 = 1i64 << (f.precision - 1);
            for x in 0..out_w {
                let start = f.starts[x];
                let count = f.counts[x];
                let ws = &f.weights[x * f.stride..x * f.stride + count];
                let (mut a0, mut a1, mut a2) = (rounding, rounding, rounding);
                for j in 0..count {
                    let base = (start + j) * CHANNELS;
                    let w = ws[j] as i64;
                    a0 += row[base] as i64 * w;
                    a1 += row[base + 1] as i64 * w;
                    a2 += row[base + 2] as i64 * w;
                }
                dst[x * CHANNELS] = (a0 >> f.precision).clamp(0, 255) as u8;
                dst[x * CHANNELS + 1] = (a1 >> f.precision).clamp(0, 255) as u8;
                dst[x * CHANNELS + 2] = (a2 >> f.precision).clamp(0, 255) as u8;
            }
        }
    };
    if nthreads <= 1 {
        for (y, dst_row) in out.chunks_mut(out_stride).enumerate() {
            row_kernel(y, src, dst_row, f);
        }
    } else {
        let rows_per = height.div_ceil(nthreads);
        std::thread::scope(|scope| {
            for (chunk_idx, chunk) in out.chunks_mut(rows_per * out_stride).enumerate() {
                let y0 = chunk_idx * rows_per;
                scope.spawn(move || {
                    for (i, dst_row) in chunk.chunks_mut(out_stride).enumerate() {
                        row_kernel(y0 + i, src, dst_row, f);
                    }
                });
            }
        });
    }
    out
}

/// Vertical resample: RGB8 (width x in_h) -> RGB8 (width x out_h).
fn filter_vertical(src: &[u8], out_h: usize, width: usize, f: &AxisFilter) -> Vec<u8> {
    // Proven-identical i32 accumulators (see `AxisFilter::i32_safe`): the inner
    // loop vectorizes to 8-wide i32 MACs instead of 4-wide i64, ~2x faster.
    if f.i32_safe {
        return filter_vertical_i32(src, out_h, width, f);
    }
    let row_stride = width * CHANNELS;
    let mut out = vec![0u8; out_h * row_stride];
    let taps: usize = f.counts.iter().sum();
    let nthreads = axis_threads(width.saturating_mul(taps), V_MIN_WORK).min(out_h.max(1));
    // One output row, accumulating all channels interleaved in a single reused
    // accumulator (previously one fresh Vec per row per channel). Tap order per
    // output byte is unchanged, so results are bit-identical.
    let row_kernel = |y: usize, src: &[u8], dst: &mut [u8], f: &AxisFilter, acc: &mut [i64]| {
        let rounding: i64 = 1i64 << (f.precision - 1);
        acc.fill(rounding);
        let start = f.starts[y];
        let count = f.counts[y];
        let ws = &f.weights[y * f.stride..y * f.stride + count];
        for j in 0..count {
            let w = ws[j] as i64;
            let src_row = &src[(start + j) * row_stride..(start + j + 1) * row_stride];
            for i in 0..acc.len() {
                acc[i] += src_row[i] as i64 * w;
            }
        }
        for x in 0..width {
            dst[x * CHANNELS] = (acc[x * CHANNELS] >> f.precision).clamp(0, 255) as u8;
            dst[x * CHANNELS + 1] = (acc[x * CHANNELS + 1] >> f.precision).clamp(0, 255) as u8;
            dst[x * CHANNELS + 2] = (acc[x * CHANNELS + 2] >> f.precision).clamp(0, 255) as u8;
        }
    };
    if nthreads <= 1 {
        let mut acc = vec![0i64; row_stride];
        for (y, dst_row) in out.chunks_mut(row_stride).enumerate() {
            row_kernel(y, src, dst_row, f, &mut acc);
        }
    } else {
        let rows_per = out_h.div_ceil(nthreads);
        std::thread::scope(|scope| {
            for (chunk_idx, chunk) in out.chunks_mut(rows_per * row_stride).enumerate() {
                let y0 = chunk_idx * rows_per;
                scope.spawn(move || {
                    let mut acc = vec![0i64; row_stride];
                    for (i, dst_row) in chunk.chunks_mut(row_stride).enumerate() {
                        row_kernel(y0 + i, src, dst_row, f, &mut acc);
                    }
                });
            }
        });
    }
    out
}

/// Vertical resample with i32 accumulators. Caller guarantees `f.i32_safe`, so
/// every partial sum fits in i32 and results are bit-identical to `filter_vertical`.
fn filter_vertical_i32(src: &[u8], out_h: usize, width: usize, f: &AxisFilter) -> Vec<u8> {
    let row_stride = width * CHANNELS;
    let mut out = vec![0u8; out_h * row_stride];
    let taps: usize = f.counts.iter().sum();
    let nthreads = axis_threads(width.saturating_mul(taps), V_MIN_WORK).min(out_h.max(1));
    let row_kernel = |y: usize, src: &[u8], dst: &mut [u8], f: &AxisFilter, acc: &mut [i32]| {
        let rounding: i32 = 1i32 << (f.precision - 1);
        acc.fill(rounding);
        let start = f.starts[y];
        let count = f.counts[y];
        let ws = &f.weights[y * f.stride..y * f.stride + count];
        for j in 0..count {
            let w = i32::from(ws[j]);
            let src_row = &src[(start + j) * row_stride..(start + j + 1) * row_stride];
            for i in 0..acc.len() {
                acc[i] += src_row[i] as i32 * w;
            }
        }
        for i in 0..acc.len() {
            dst[i] = (acc[i] >> f.precision).clamp(0, 255) as u8;
        }
    };
    if nthreads <= 1 {
        let mut acc = vec![0i32; row_stride];
        for (y, dst_row) in out.chunks_mut(row_stride).enumerate() {
            row_kernel(y, src, dst_row, f, &mut acc);
        }
    } else {
        let rows_per = out_h.div_ceil(nthreads);
        std::thread::scope(|scope| {
            for (chunk_idx, chunk) in out.chunks_mut(rows_per * row_stride).enumerate() {
                let y0 = chunk_idx * rows_per;
                scope.spawn(move || {
                    let mut acc = vec![0i32; row_stride];
                    for (i, dst_row) in chunk.chunks_mut(row_stride).enumerate() {
                        row_kernel(y0 + i, src, dst_row, f, &mut acc);
                    }
                });
            }
        });
    }
    out
}

// ============================================================================================
// smart_resize / patch ordering / preprocessing
// ============================================================================================

/// Reference `smart_resize` from `image_processing_lfm3_vl.py`:
/// picks `(resized_h, resized_w)` so both are multiples of `factor`, the total pixel count lies in
/// `[min_pixels, max_pixels]`, and the aspect ratio is preserved as closely as possible.
///
/// Uses Python's round-half-to-even semantics for the initial rounding (e.g. 80/32 = 2.5 -> 2).
/// Errors if the absolute aspect ratio exceeds 200, matching the reference `ValueError`.
///
/// One deliberate deviation: where the reference would return a zero dimension (only possible when
/// `min_pixels` is tiny relative to `factor`, e.g. `smart_resize(1, 1, 32, 0, ..)` -> `(0, 0)`),
/// this function returns `Err` instead of an unusable zero-sized result.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), String> {
    if height == 0 || width == 0 {
        return Err(format!("smart_resize: image dimensions must be non-zero, got {height}x{width}"));
    }
    if factor == 0 {
        return Err("smart_resize: factor must be non-zero".to_string());
    }
    if max_pixels == 0 {
        return Err("smart_resize: max_pixels must be non-zero".to_string());
    }
    // Keep every intermediate product far inside i128 range.
    const MAX_DIM: usize = 1 << 40;
    if height > MAX_DIM || width > MAX_DIM || factor > MAX_DIM {
        return Err(format!(
            "smart_resize: dimensions too large (height={height}, width={width}, factor={factor})"
        ));
    }
    let h = height as f64;
    let w = width as f64;
    let f = factor as f64;
    let fac = factor as i128;
    let ratio = h.max(w) / h.min(w);
    if ratio > 200.0 {
        return Err(format!(
            "absolute aspect ratio must be smaller than 200, got {ratio} (height={height}, width={width})"
        ));
    }

    // Python's round() is round-half-to-even.
    let mut h_bar: i128 = (h / f).round_ties_even() as i128 * fac;
    let mut w_bar: i128 = (w / f).round_ties_even() as i128 * fac;
    let min_px = min_pixels as i128;
    let max_px = max_pixels as i128;

    if h_bar * w_bar > max_px {
        let beta = ((height as f64 * width as f64) / max_pixels as f64).sqrt();
        h_bar = ((h / beta / f).floor() as i128 * fac).max(fac);
        w_bar = ((w / beta / f).floor() as i128 * fac).max(fac);
    } else if h_bar * w_bar < min_px {
        let beta = (min_pixels as f64 / (height as f64 * width as f64)).sqrt();
        h_bar = (h * beta / f).ceil() as i128 * fac;
        w_bar = (w * beta / f).ceil() as i128 * fac;
    }

    if h_bar <= 0 || w_bar <= 0 {
        return Err(format!(
            "smart_resize: degenerate result {h_bar}x{w_bar} for input {height}x{width} (factor={factor}, min_pixels={min_pixels}, max_pixels={max_pixels})"
        ));
    }
    let h_out = usize::try_from(h_bar).map_err(|_| format!("smart_resize: height {h_bar} does not fit in usize"))?;
    let w_out = usize::try_from(w_bar).map_err(|_| format!("smart_resize: width {w_bar} does not fit in usize"))?;
    Ok((h_out, w_out))
}

/// Converts a patch index `k` from merge-block order (HF `pixel_values` order) to raster
/// (row-major) order for a patch grid of `grid_h x grid_w` patches (both even).
///
/// Merge-block order enumerates 2x2 blocks row-major and inside each block the patches
/// (top-left, top-right, bottom-left, bottom-right). Raster order is `row * grid_w + col`.
pub fn merge_to_raster_index(merge_index: usize, grid_h: usize, grid_w: usize) -> usize {
    assert!(grid_h % MERGE_SIZE == 0 && grid_w % MERGE_SIZE == 0, "grid dimensions must be even (got {grid_h}x{grid_w})");
    assert!(merge_index < grid_h * grid_w, "merge index {merge_index} out of range for {grid_h}x{grid_w} grid");
    let (row, col) = merge_index_to_row_col(merge_index, grid_w);
    row * grid_w + col
}

/// Converts a raster (row-major) patch index to merge-block order (inverse of
/// [`merge_to_raster_index`]).
pub fn raster_to_merge_index(raster_index: usize, grid_h: usize, grid_w: usize) -> usize {
    assert!(grid_h % MERGE_SIZE == 0 && grid_w % MERGE_SIZE == 0, "grid dimensions must be even (got {grid_h}x{grid_w})");
    assert!(raster_index < grid_h * grid_w, "raster index {raster_index} out of range for {grid_h}x{grid_w} grid");
    let row = raster_index / grid_w;
    let col = raster_index % grid_w;
    let block_row = row / MERGE_SIZE;
    let block_col = col / MERGE_SIZE;
    let in_row = row % MERGE_SIZE;
    let in_col = col % MERGE_SIZE;
    ((block_row * (grid_w / MERGE_SIZE) + block_col) * MERGE_SIZE + in_row) * MERGE_SIZE + in_col
}

/// Grid `(row, col)` of merge-block-order patch index `merge_index`.
fn merge_index_to_row_col(merge_index: usize, grid_w: usize) -> (usize, usize) {
    let blocks_w = grid_w / MERGE_SIZE;
    let block = merge_index / (MERGE_SIZE * MERGE_SIZE);
    let within = merge_index % (MERGE_SIZE * MERGE_SIZE);
    let block_row = block / blocks_w;
    let block_col = block % blocks_w;
    let in_row = within / MERGE_SIZE;
    let in_col = within % MERGE_SIZE;
    (block_row * MERGE_SIZE + in_row, block_col * MERGE_SIZE + in_col)
}

/// Output of [`preprocess_image`]: flattened, normalized patches plus shape metadata.
///
/// `pixel_values` has `num_patches * 1536` floats: patch rows in merge-block order, each row
/// `[channel(3), temporal(2), patch_h(16), patch_w(16)]`. `positions[k] = (row, col)` is the
/// patch-grid coordinate of patch `k` in the same order (HF vision RoPE `(h, w)` coordinates).
#[derive(Clone, Debug)]
pub struct ProcessedImage {
    /// `[num_patches, 3*2*16*16]` normalized pixel values in merge-block order (HF layout).
    pub pixel_values: Vec<f32>,
    /// Patch grid height: `resized_h / 16` (even).
    pub grid_h: usize,
    /// Patch grid width: `resized_w / 16` (even).
    pub grid_w: usize,
    /// Height after `smart_resize` (multiple of 32).
    pub resized_h: usize,
    /// Width after `smart_resize` (multiple of 32).
    pub resized_w: usize,
    /// `grid_h * grid_w`.
    pub num_patches: usize,
    /// `num_patches / 4` (one LM image token per 2x2 merge block).
    pub num_image_tokens: usize,
    /// Per patch (merge-block order): `(row, col)` in the patch grid, i.e. HF `get_vision_position_ids`
    /// `(h, w)` for `image_grid_thw = [[1, grid_h, grid_w]]`.
    pub positions: Vec<(usize, usize)>,
}

impl ProcessedImage {
    /// `(row, col)` coordinates in raster order: `[(0,0), (0,1), ..., (grid_h-1, grid_w-1)]`.
    /// Use these with a vision encoder fed with [`ProcessedImage::pixels_raster_order`].
    pub fn positions_raster(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::with_capacity(self.num_patches);
        for row in 0..self.grid_h {
            for col in 0..self.grid_w {
                out.push((row, col));
            }
        }
        out
    }

    /// Copy of `pixel_values` reordered to raster (row-major) patch order. Patch
    /// `r` (at grid position `(r / grid_w, r % grid_w)`) occupies
    /// `out[r*1536 .. (r+1)*1536]`.
    pub fn pixels_raster_order(&self) -> Vec<f32> {
        let mut out = vec![0f32; self.pixel_values.len()];
        for m in 0..self.num_patches {
            let r = merge_to_raster_index(m, self.grid_h, self.grid_w);
            out[r * PATCH_DIM..(r + 1) * PATCH_DIM]
                .copy_from_slice(&self.pixel_values[m * PATCH_DIM..(m + 1) * PATCH_DIM]);
        }
        out
    }

    /// Reorders arbitrary per-patch data (e.g. vision hidden states, `stride` values per patch)
    /// from merge-block order to raster order.
    pub fn patches_merge_to_raster<T: Copy>(&self, per_patch: &[T], stride: usize) -> Vec<T> {
        assert_eq!(per_patch.len(), self.num_patches * stride, "per-patch data size mismatch");
        if per_patch.is_empty() {
            return Vec::new();
        }
        let mut out = vec![per_patch[0]; self.num_patches * stride];
        for m in 0..self.num_patches {
            let r = merge_to_raster_index(m, self.grid_h, self.grid_w);
            out[r * stride..(r + 1) * stride].copy_from_slice(&per_patch[m * stride..(m + 1) * stride]);
        }
        out
    }

    /// Reorders arbitrary per-patch data from raster order back to merge-block order (the order the
    /// 2x2 projector expects: consecutive groups of 4 patches form one 2x2 merge block).
    pub fn patches_raster_to_merge<T: Copy>(&self, per_patch: &[T], stride: usize) -> Vec<T> {
        assert_eq!(per_patch.len(), self.num_patches * stride, "per-patch data size mismatch");
        if per_patch.is_empty() {
            return Vec::new();
        }
        let mut out = vec![per_patch[0]; self.num_patches * stride];
        for r in 0..self.num_patches {
            let m = raster_to_merge_index(r, self.grid_h, self.grid_w);
            out[m * stride..(m + 1) * stride].copy_from_slice(&per_patch[r * stride..(r + 1) * stride]);
        }
        out
    }
}

/// Normalization lookup table matching HF's fused rescale+normalize for the torchvision backend:
/// `mean = 0.5 * 255 = 127.5`, `std = 0.5 * 255 = 127.5`, computed in f32: `(p - 127.5) / 127.5`.
fn normalized_lut() -> [f32; 256] {
    let mut lut = [0f32; 256];
    let mut i = 0;
    while i < 256 {
        lut[i] = (i as f32 - 127.5f32) / 127.5f32;
        i += 1;
    }
    lut
}

/// Full LFM3-VL image preprocessing: smart resize -> bicubic antialias resize -> normalize ->
/// patchify into merge-block order (see the module docs for the exact layout).
///
/// Uses the model's fixed configuration: `patch_size=16`, `temporal_patch_size=2`,
/// `merge_size=2`, `min_pixels=65536`, `max_pixels=16777216`.
pub fn preprocess_image(img: &RgbImage) -> Result<ProcessedImage, String> {
    if img.width == 0 || img.height == 0 {
        return Err(format!("image has zero dimension ({}x{})", img.width, img.height));
    }
    let expected = img
        .width
        .checked_mul(img.height)
        .and_then(|p| p.checked_mul(CHANNELS))
        .ok_or_else(|| format!("image dimensions {}x{} overflow", img.width, img.height))?;
    if img.rgb.len() != expected {
        return Err(format!(
            "RgbImage buffer has {} bytes, expected {expected} for {}x{} RGB",
            img.rgb.len(),
            img.width,
            img.height
        ));
    }

    let (resized_h, resized_w) = smart_resize(img.height, img.width, IMAGE_FACTOR, MIN_PIXELS, MAX_PIXELS)?;
    if resized_h % IMAGE_FACTOR != 0 || resized_w % IMAGE_FACTOR != 0 {
        return Err(format!("smart_resize returned unaligned size {resized_h}x{resized_w}"));
    }

    // Avoid an owned copy when smart_resize returns the input size unchanged.
    let resized_owned;
    let resized_rgb: &[u8] = if resized_w == img.width && resized_h == img.height {
        &img.rgb
    } else {
        resized_owned = img.resize_bicubic(resized_w, resized_h);
        &resized_owned.rgb
    };
    let grid_h = resized_h / PATCH_SIZE;
    let grid_w = resized_w / PATCH_SIZE;
    if grid_h % MERGE_SIZE != 0 || grid_w % MERGE_SIZE != 0 {
        return Err(format!("patch grid {grid_h}x{grid_w} is not a multiple of merge_size={MERGE_SIZE}"));
    }
    let num_patches = grid_h * grid_w;
    let lut = normalized_lut();

    // Patch (row, col) coordinates in merge-block order.
    let mut positions = Vec::with_capacity(num_patches);
    for block_row in 0..grid_h / MERGE_SIZE {
        for block_col in 0..grid_w / MERGE_SIZE {
            for in_row in 0..MERGE_SIZE {
                for in_col in 0..MERGE_SIZE {
                    positions.push((block_row * MERGE_SIZE + in_row, block_col * MERGE_SIZE + in_col));
                }
            }
        }
    }

    // Patch layout: [channel, temporal, patch_h, patch_w]; temporal duplicates the
    // still frame, so each channel plane is gathered once and copied to both slots.
    let row_stride = resized_w * CHANNELS;
    let plane_len = PATCH_SIZE * PATCH_SIZE;
    let fill_patch = |dst: &mut [std::mem::MaybeUninit<f32>], row: usize, col: usize| {
        let y0 = row * PATCH_SIZE;
        let x0 = col * PATCH_SIZE;
        let mut plane = [0f32; PATCH_SIZE * PATCH_SIZE];
        for c in 0..CHANNELS {
            for py in 0..PATCH_SIZE {
                let base = (y0 + py) * row_stride + x0 * CHANNELS + c;
                for px in 0..PATCH_SIZE {
                    plane[py * PATCH_SIZE + px] = lut[resized_rgb[base + px * CHANNELS] as usize];
                }
            }
            let t0 = c * TEMPORAL_PATCH_SIZE * plane_len;
            for (d, v) in dst[t0..t0 + plane_len].iter_mut().zip(plane.iter()) {
                *d = std::mem::MaybeUninit::new(*v);
            }
            dst.copy_within(t0..t0 + plane_len, t0 + plane_len);
        }
    };

    // Fill the exact-size output through its spare capacity (no per-element push
    // checks, no zero-initialization pass); patches are independent, so large
    // images patchify in parallel with bit-identical results.
    let total = num_patches * PATCH_DIM;
    let positions_ref: &[(usize, usize)] = &positions;
    let mut pixel_values: Vec<f32> = Vec::with_capacity(total);
    {
        let buf = &mut pixel_values.spare_capacity_mut()[..total];
        let nthreads = axis_threads(total, PATCHIFY_MIN_WORK).min(num_patches.max(1));
        if nthreads <= 1 {
            for (k, &(row, col)) in positions.iter().enumerate() {
                fill_patch(&mut buf[k * PATCH_DIM..(k + 1) * PATCH_DIM], row, col);
            }
        } else {
            let patches_per = num_patches.div_ceil(nthreads);
            std::thread::scope(|scope| {
                for (chunk_idx, chunk) in buf.chunks_mut(patches_per * PATCH_DIM).enumerate() {
                    let start_patch = chunk_idx * patches_per;
                    scope.spawn(move || {
                        for (i, patch_dst) in chunk.chunks_mut(PATCH_DIM).enumerate() {
                            let (row, col) = positions_ref[start_patch + i];
                            fill_patch(patch_dst, row, col);
                        }
                    });
                }
            });
        }
    }
    // SAFETY: fill_patch wrote every slot of buf[..total] above (each patch writes
    // all PATCH_DIM slots) before this point; pixel_values still has length 0, so
    // no uninitialized values can be observed on any earlier return path.
    unsafe {
        pixel_values.set_len(total);
    }

    debug_assert_eq!(pixel_values.len(), num_patches * PATCH_DIM);
    debug_assert_eq!(positions.len(), num_patches);
    debug_assert_eq!(num_patches % PATCHES_PER_TOKEN, 0);

    Ok(ProcessedImage {
        pixel_values,
        grid_h,
        grid_w,
        resized_h,
        resized_w,
        num_patches,
        num_image_tokens: num_patches / PATCHES_PER_TOKEN,
        positions,
    })
}

// ============================================================================================
// Tests
// ============================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        let cleaned: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
        assert!(cleaned.len() % 2 == 0, "hex string must have even length");
        cleaned
            .chunks(2)
            .map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap())
            .collect()
    }

    fn fnv1a(bytes: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    // ------------------------------------------------------------------ PPM

    #[test]
    fn ppm_p6_basic() {
        let mut data = b"P6\n2 2\n255\n".to_vec();
        data.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30]);
        let img = RgbImage::load_bytes(&data).unwrap();
        assert_eq!((img.width, img.height), (2, 2));
        assert_eq!(img.rgb, vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30]);
    }

    #[test]
    fn ppm_p6_comments_and_whitespace() {
        let data = b"P6 # leading comment\n# another\r\n 1\t2 # dims\n255\r\n\x01\x02\x03\x04\x05\x06";
        let img = RgbImage::load_bytes(data).unwrap();
        assert_eq!((img.width, img.height), (1, 2));
        assert_eq!(img.rgb, vec![1, 2, 3, 4, 5, 6]);
        // CRLF after maxval must be consumed as a single terminator.
        let data2 = b"P6\n1 1\n255\r\n\x09\x08\x07";
        let img2 = RgbImage::load_bytes(data2).unwrap();
        assert_eq!(img2.rgb, vec![9, 8, 7]);
    }

    #[test]
    fn ppm_p6_maxval_scaling() {
        // maxval 15: 15 -> 255, 0 -> 0, 7 -> round(7*255/15)=119
        let data = b"P6 2 1 15\n\x0f\x00\x07\x01\x08\x0e";
        let img = RgbImage::load_bytes(data).unwrap();
        assert_eq!(img.rgb, vec![255, 0, 119, 17, 136, 238]);
        // 16-bit big-endian samples with maxval 65535 -> high byte
        let data = b"P6\n2 1\n65535\n\xff\xff\x00\x00\x80\x80\x12\x34\xab\xcd\xff\xfe";
        let img = RgbImage::load_bytes(data).unwrap();
        assert_eq!(img.rgb, vec![255, 0, 128, 18, 171, 255]);
    }

    #[test]
    fn ppm_p3_ascii() {
        let data = b"P3\n# c\n2 1\n255\n255 0 0\n0 128 255\n";
        let img = RgbImage::load_bytes(data).unwrap();
        assert_eq!(img.rgb, vec![255, 0, 0, 0, 128, 255]);
    }

    #[test]
    fn ppm_errors() {
        assert!(RgbImage::load_bytes(b"P6\n2 2\n255\nabc").is_err()); // truncated
        assert!(RgbImage::load_bytes(b"P6\n0 2\n255\n").is_err());
        assert!(RgbImage::load_bytes(b"P6\n2 2\n0\n").is_err()); // maxval 0
        assert!(RgbImage::load_bytes(b"P6\n2 2\n70000\n").is_err());
        assert!(RgbImage::load_bytes(b"P5\n2 2\n255\nabcd").is_err()); // PGM unsupported
        assert!(RgbImage::load_bytes(b"P3\n1 1\n255\n256 0 0").is_err()); // sample > maxval
    }

    // ---------------------------------------------------------- external fallback (bytes)

    /// Locates `validation/images/<name>` relative to CARGO_MANIFEST_DIR (as the
    /// tokenizer tests do), falling back to the test working directory.
    fn validation_image_fixture(name: &str) -> Option<std::path::PathBuf> {
        let mut candidates = Vec::new();
        if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
            candidates.push(std::path::PathBuf::from(manifest).join("validation/images").join(name));
        }
        candidates.push(std::path::PathBuf::from("validation/images").join(name));
        candidates.into_iter().find(|p| p.is_file())
    }

    /// Whether an executable `magick`, `convert`, or `ffmpeg` is present in PATH.
    fn converter_in_path() -> bool {
        let Some(path_var) = std::env::var_os("PATH") else { return false };
        for dir in std::env::split_paths(&path_var) {
            for name in ["magick", "convert", "ffmpeg"] {
                let p = dir.join(name);
                let Ok(meta) = fs::metadata(&p) else { continue };
                if !meta.is_file() {
                    continue;
                }
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    if meta.permissions().mode() & 0o111 == 0 {
                        continue;
                    }
                }
                return true;
            }
        }
        false
    }

    #[test]
    fn load_bytes_with_fallback_png_native() {
        // Native path unchanged: PNG bytes decode without any converter.
        let img = RgbImage::load_bytes_with_fallback(&hex(PNG_PILLOW_1X1)).unwrap();
        assert_eq!((img.width, img.height), (1, 1));
        assert_eq!(img.rgb, vec![13, 200, 77]);
        if let Some(path) = validation_image_fixture("shapes.png") {
            let bytes = fs::read(&path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
            let img = RgbImage::load_bytes_with_fallback(&bytes).unwrap();
            assert_eq!((img.width, img.height), (512, 384));
            assert_eq!(img.rgb.len(), 512 * 384 * 3);
        } else {
            eprintln!("skipping shapes.png native-path check: fixture not found relative to CARGO_MANIFEST_DIR");
        }
    }

    #[test]
    fn load_bytes_with_fallback_jpeg_fixture() {
        let Some(path) = validation_image_fixture("cat_couch.jpg") else {
            eprintln!("skipping JPEG fallback test: validation/images/cat_couch.jpg not found relative to CARGO_MANIFEST_DIR");
            return;
        };
        let bytes = fs::read(&path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        // Precondition: the native decoders alone reject JPEG, so success must come via the fallback.
        assert!(RgbImage::load_bytes(&bytes).is_err());
        match RgbImage::load_bytes_with_fallback(&bytes) {
            Ok(img) => {
                assert!(converter_in_path(), "JPEG decoded without a converter in PATH?");
                assert_eq!((img.width, img.height), (640, 480));
                assert_eq!(img.rgb.len(), 640 * 480 * 3);
            }
            Err(e) => {
                assert!(!converter_in_path(), "JPEG fallback failed even though a converter is in PATH: {e}");
                assert!(e.contains("failed to decode image"), "error must say decoding failed, got: {e}");
                assert!(
                    e.contains("no converter (magick/convert/ffmpeg) was found in PATH"),
                    "error must clearly report the missing converter, got: {e}"
                );
                assert!(!e.contains("brr-image-"), "error must not leak the temp path, got: {e}");
                eprintln!("skipping JPEG success check: no magick/convert/ffmpeg in PATH ({e})");
            }
        }
    }

    // ------------------------------------------------------------------ BMP

    /// Builds an uncompressed BMP (BITMAPINFOHEADER) for testing.
    fn make_bmp(width: usize, height: usize, bpp: usize, top_down: bool, pixels_top_down: &[[u8; 3]]) -> Vec<u8> {
        let bytes_pp = bpp / 8;
        let row_bytes = width * bytes_pp;
        let stride = (row_bytes + 3) & !3;
        let image_size = stride * height;
        let mut out = Vec::new();
        out.extend_from_slice(b"BM");
        out.extend_from_slice(&((54 + image_size) as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&54u32.to_le_bytes());
        out.extend_from_slice(&40u32.to_le_bytes());
        out.extend_from_slice(&(width as i32).to_le_bytes());
        let h_field: i32 = if top_down { -(height as i32) } else { height as i32 };
        out.extend_from_slice(&h_field.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&(bpp as u16).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
        out.extend_from_slice(&(image_size as u32).to_le_bytes());
        out.extend_from_slice(&2835u32.to_le_bytes());
        out.extend_from_slice(&2835u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for y in 0..height {
            let src_y = if top_down { y } else { height - 1 - y };
            let mut row = Vec::with_capacity(stride);
            for x in 0..width {
                let [r, g, b] = pixels_top_down[src_y * width + x];
                row.push(b);
                row.push(g);
                row.push(r);
                if bytes_pp == 4 {
                    row.push(0x7F); // alpha byte must be ignored
                }
            }
            row.resize(stride, 0xAB); // padding must be ignored
            out.extend_from_slice(&row);
        }
        out
    }

    #[test]
    fn bmp_bottom_up_24_padded() {
        // 3x2 image: row size 9 bytes padded to 12.
        let pixels = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [10, 20, 30], [40, 50, 60], [70, 80, 90]];
        let data = make_bmp(3, 2, 24, false, &pixels);
        let img = RgbImage::load_bytes(&data).unwrap();
        assert_eq!((img.width, img.height), (3, 2));
        assert_eq!(img.rgb, pixels.iter().flatten().copied().collect::<Vec<u8>>());
    }

    #[test]
    fn bmp_top_down_32() {
        let pixels = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [200, 100, 50], [25, 50, 75], [0, 0, 0]];
        let data = make_bmp(3, 2, 32, true, &pixels);
        let img = RgbImage::load_bytes(&data).unwrap();
        assert_eq!(img.rgb, pixels.iter().flatten().copied().collect::<Vec<u8>>());
    }

    #[test]
    fn bmp_bottom_up_32() {
        let pixels = [[9, 8, 7], [6, 5, 4], [3, 2, 1], [11, 22, 33], [44, 55, 66], [77, 88, 99]];
        let data = make_bmp(3, 2, 32, false, &pixels);
        let img = RgbImage::load_bytes(&data).unwrap();
        assert_eq!(img.rgb, pixels.iter().flatten().copied().collect::<Vec<u8>>());
    }

    #[test]
    fn bmp_errors() {
        let mut data = make_bmp(2, 2, 24, false, &[[0; 3]; 4]);
        let good = RgbImage::load_bytes(&data).unwrap();
        assert_eq!((good.width, good.height), (2, 2));
        data.truncate(data.len() - 1);
        assert!(RgbImage::load_bytes(&data).is_err());
        let mut bad = make_bmp(2, 2, 32, false, &[[0; 3]; 4]);
        bad[28] = 16; // unsupported 16 bpp
        bad[29] = 0;
        assert!(RgbImage::load_bytes(&bad).is_err());
    }

    // ------------------------------------------------------------------ PNG

    // PNG fixtures (hex-encoded; generated with Pillow 13 / zlib / manual builders and verified
    // against Pillow's decoded RGB output). Expected RGB bytes are checked via FNV-1a.
    // pillow_1x1: 69 bytes, 1x1, expected fnv1a(rgb)=0xf0a2201878863687
    const PNG_PILLOW_1X1: &str = "
    89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de0000000c4944415478da63e03de10b00020801234b525d6e0000000049454e44ae426082
    ";
    // pillow_3x2_stored: 88 bytes, 3x2, expected fnv1a(rgb)=0x1b7d765cc4fd2c3f
    const PNG_PILLOW_3X2_STORED: &str = "
    89504e470d0a1a0a0000000d49484452000000030000000208020000001216f14d0000001f494441547801011400ebff01a5798ea2d3024d15ef01f7f037c7f7224aaeef63020a5c31b9462900000000
    49454e44ae426082
    ";
    // pillow_palette4: 271 bytes, 19x13, expected fnv1a(rgb)=0x16fe947a118243be
    const PNG_PILLOW_PALETTE4: &str = "
    89504e470d0a1a0a0000000d49484452000000130000000d0403000000b9a2481400000030504c5445b3ec8ec5c769eaa16fa79d7b67dd591fe5744cb35e479586be6f78b64d92db1968aa245b4e7588
    474d8b6b1a7d2b1e7792f6c1590000009a49444154789c018f0070ff0161d2e1f5276404af0b8e019c23a3e6334b8448e9c500bb0b0745ccf7a567b910005fb822dbe60004c1ce1000c0a9cb0ff554b0
    10b8c004f9e285cc99efb3eaffd7041a7dcf5300d30822d000017cee334c394f2e3d493b003a2b4ff3829b036dba4002fd570941f0799763db10025d22e8ebc9b3fcb907b000e714bfde0ea71fec6050
    025717e717830b21591de062014017194445a50000000049454e44ae426082
    ";
    // pillow_rgba: 327 bytes, 9x7, expected fnv1a(rgb)=0x28a0d07a235a8747
    const PNG_PILLOW_RGBA: &str = "
    89504e470d0a1a0a0000000d4948445200000009000000070806000000da9b67600000010e49444154789c010301fcfe007c2a5673b52eb9acd18b0419649b168405c0e036f6c3642ed8860ec8f33ed8
    09cbbac7c502d5ad57d590632c121be6b6c452ff4175ed86fc2973232fc891c355fdde7b0edca538fa3701043523ef28efe6e11adf488f710a5b9dac51abe61134109a58eb279c1e5afedbbf58ccb704
    3a59f1438feba5feeeb63a002a506072d94e87438c5699bd9cebdedf51b91e0d95f100a00455d34877d906efe9050cca2d32cd151e57901c9a2917f40debaf116f1434f7dd800528de021283d366a2c4
    b953fa9a2877eef3267229ebf0586910585971d6d729fe8af53af2efc4170241b96a657a03167cc4000472ce582ab93c5d9ba0fca63ef57596b90f3d03608adff5d99ab2ed7f2eadf338540000000049
    454e44ae426082
    ";
    // manual_rgb_filters: 175 bytes, 6x5, expected fnv1a(rgb)=0xbc0851da17b0eec2
    const PNG_MANUAL_RGB_FILTERS: &str = "
    89504e470d0a1a0a0000000d4948445200000006000000050802000000e93a0ab100000035494441547801015f00a0ff00af69ef1ee5fefb338b8fd49c7a1f801d9b120131bf5fc7054549ebc1b55013
    0c0c82419daf028a21bd3575fe3d0a6d588d0000003549444154e46eef91623fc46d631c6b034e6077d63bd14ef4b1afa1bd3e07d9403730049f0f172f2321b382934b6e54f1ac61fcf490282b2b74c1
    7753f00000000049454e44ae426082
    ";
    // manual_rgb16: 192 bytes, 5x4, expected fnv1a(rgb)=0x3b998feb9292ce66
    const PNG_MANUAL_RGB16: &str = "
    89504e470d0a1a0a0000000d494844520000000500000004100200000099c1be54000000874944415478da017c0083ff014e28784b9e45596994f88ca9eca1cc18fed7d3e4aed2022dd50acef9ae9b02
    ebd52691cb49c5bc46625a47d7bef75ec750440a43c45f836a9014b005d103d70ed108e02e0dc652ab03cf510315826f67ec327cd39a0a154cdf92dbc30439c39343ab7a4e1847ec39e8347b1fc4e5b4
    bae1d42e9c7b9db7796afc8f3cf53e68259df3ba0000000049454e44ae426082
    ";
    // manual_interlaced_pal1: 124 bytes, 11x9, expected fnv1a(rgb)=0xf645296bfe4f0271
    const PNG_MANUAL_INTERLACED_PAL1: &str = "
    89504e470d0a1a0a0000000d494844520000000b000000090103000001a9ad74f800000006504c5445fa0a1405c8f03cf03668000000314944415478da6360606c606860646078c0a0c0d8c0b4802187
    3182a183d181290028ba83e1f902c6d9a94c671a18dc1a00beb30adba0b0ad6f0000000049454e44ae426082
    ";
    // manual_gray2: 74 bytes, 7x3, expected fnv1a(rgb)=0x698baefb9f267705
    const PNG_MANUAL_GRAY2: &str = "
    89504e470d0a1a0a0000000d4948445200000007000000030200000000301852b8000000114944415478da6398d2c338a98fe9ad0c000f91034dcc812b510000000049454e44ae426082
    ";

    fn check_png(name: &str, hex_png: &str, w: usize, h: usize, expected_fnv: u64) {
        let bytes = hex(hex_png);
        let img = RgbImage::load_bytes(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!((img.width, img.height), (w, h), "{name}: dimensions");
        assert_eq!(img.rgb.len(), w * h * 3, "{name}: rgb length");
        assert_eq!(fnv1a(&img.rgb), expected_fnv, "{name}: decoded RGB differs from reference");
    }

    #[test]
    fn png_pillow_fixtures() {
        // Pillow-written PNGs: 1x1 RGB, 3x2 stored (uncompressed) deflate, 4-bit palette, RGBA.
        check_png("pillow_1x1", PNG_PILLOW_1X1, 1, 1, 0xf0a2_2018_7886_3687);
        assert_eq!(RgbImage::load_bytes(&hex(PNG_PILLOW_1X1)).unwrap().rgb, vec![13, 200, 77]);
        check_png("pillow_3x2_stored", PNG_PILLOW_3X2_STORED, 3, 2, 0x1b7d_765c_c4fd_2c3f);
        check_png("pillow_palette4", PNG_PILLOW_PALETTE4, 19, 13, 0x16fe_947a_1182_43be);
        check_png("pillow_rgba", PNG_PILLOW_RGBA, 9, 7, 0x28a0_d07a_235a_8747);
    }

    #[test]
    fn png_manual_fixtures() {
        // Manual PNGs: RGB8 cycling filters 0-4 with split IDATs and fixed Huffman; RGB16 filters;
        // Adam7-interlaced 1-bit palette; 2-bit grayscale.
        check_png("manual_rgb_filters", PNG_MANUAL_RGB_FILTERS, 6, 5, 0xbc08_51da_17b0_eec2);
        check_png("manual_rgb16", PNG_MANUAL_RGB16, 5, 4, 0x3b99_8feb_9292_ce66);
        check_png("manual_interlaced_pal1", PNG_MANUAL_INTERLACED_PAL1, 11, 9, 0xf645_296b_fe4f_0271);
        check_png("manual_gray2", PNG_MANUAL_GRAY2, 7, 3, 0x6a38_a436_1818_52cd);
    }

    #[test]
    fn png_error_cases() {
        let good = hex(PNG_PILLOW_1X1);
        // Corrupt critical chunk CRC (byte inside IHDR height) -> CRC error.
        let mut bad = good.clone();
        bad[20] ^= 0x01;
        let err = RgbImage::load_bytes(&bad).unwrap_err();
        assert!(err.contains("CRC"), "expected CRC error, got: {err}");
        // Truncated file (missing tail of IEND).
        assert!(RgbImage::load_bytes(&good[..good.len() - 8]).is_err());
        // Signature only.
        assert!(RgbImage::load_bytes(&good[..8]).is_err());
        // Corrupt IDAT payload -> CRC mismatch.
        let mut bad = good.clone();
        let n = bad.len();
        bad[n - 20] ^= 0xFF;
        assert!(RgbImage::load_bytes(&bad).is_err());
        // Broken signature is not recognized as PNG.
        let mut bad = good.clone();
        bad[1] = b'X';
        assert!(RgbImage::load_bytes(&bad).is_err());
    }

    // ------------------------------------------------------------------ resize

    // Resize fixtures: input RGB8 (hex) and expected torchvision bicubic-AA RGB8 output (hex).
    // up_5x4_to_8x6: input 5x4 -> output 8x6; PIL max diff 0
    const R_IN_UP_5X4_TO_8X6: &str = "e8cad43d564803add9d0a317a4e2dd36e1605151903f384fe43b9fe863cfa9cc72a553eae7e2ecfe08ec1a14e34d692467a630de485b2714462e7e2a";
    const R_OUT_UP_5X4_TO_8X6: &str = "ffd0e6ae97973457450098c135b7adc9a910bdd1819cefed93dfa172a1843e5165126086476f7dd17451dd969ecfafde38eb5849a87b5e4ca04f476a7f3f6de62faee442cad153d59ede6a9c98a3a04fedc2bbe5eda8e3ff14ed8908ed2317eb7e98457e8c638d7f90d89ca4de73a7920f9a42298b114c80455e1e4c851f68a926cc6147b0264f20133d1d5728318d1c";
    // down_9x11_to_4x5: input 11x9 -> output 5x4; PIL max diff 0
    const R_IN_DOWN_9X11_TO_4X5: &str = "2e784a2ec4e2efe995d1115cc8608a43ca2a6c2b28545f7535eeb8961c91d9cce318e79d5fb76afc4f8efa1af49ad67c0ac0d390600804b086682f014438dd33460d127799aff3105860c2f941373ba49657a7cc9361f883c259c9985b4b5d58701d4a536ad02b215ff4d234f1cf4bc477765671dff775d39eb82d47f1c28eb8ac3cfddf26d35dd4d47a913622da285eaceb3446757fbdcc897aa3ce9aab62710a97b34480139c10aac49f4418249126014f25120d1565c82fff9a77e00038f8bbf7a2430960856295b491e375d2ce9d2c284c494c9a195ff29615c6abd8165d4714bc7c276f3e7da418d0779300b47c87aa05f7cea1c83d013af2e57d011832cf973b1457c0185103b5c53e2a51b6a3bb344e2f88375e340c34cde7fcbd02d0ccefc78dcd5724eaff";
    const R_OUT_DOWN_9X11_TO_4X5: &str = "54b587d4649a609377547a626f5b83638d6ec68554838eb294ab876d838e7b9d79864f3a8151628081b8586b7d6d858875855f9967638982965b8979";
    // mixed_7x13_to_10x6: input 13x7 -> output 6x10; PIL max diff 1
    const R_IN_MIXED_7X13_TO_10X6: &str = "2d8844129c467ad577e19316e22849599a6a617544e180aed438b51fd52e753a0ee1e7158d7e1c06bbcd832e8cda34b20c88b58a9cfb3b56384cc7afaed38c57587992fdd2819d468d90dbad26105840df123792996ff291b046dbeaee9977559fce8b1b16faf36c6d43829bf8abb1335d2f12ffe924528126a8ac7ef3efdb950d9f578f95ca986befbb578d374b48676aa768fe863ca6f18fd9ef8b7da5570c4153be576a927953f8370baa05afd88474e64a20ad4a3499de99470322dad30a2e64f3035801c33d2f6c6fef64bee30dd690019a9ea4fa0171bfbd0c23007552a38dde2947113168d6c05a0db3d9f2db2a6ad6736031730318d0250074375bb735e6e05c96e7fa74786056adba9ecd966a";
    const R_OUT_MIXED_7X13_TO_10X6: &str = "21a549bd993a8a6c4dbb6b9a698336b1a60c47847e927887647c7397979173a56daa7d415e57b6776dc45f979476a09789b39d836e7d403cc2999ea5aab28c7559b2a4859041aa902f79b8a8ae889abc965281829f8669a4dd89368f91af8e61aa838b7c8655938551bfca79526c58a95b4dcb366ed2614384794f78826b644c326d95c148b87b75924d63684f5f81697b637d5a86ae58844a8377828c86628490738c88db615b66a4100fbe43b4c5ad76b49d7e";
    // row_1x8_to_3x5: input 8x1 -> output 5x3; PIL max diff 0
    const R_IN_ROW_1X8_TO_3X5: &str = "ca1a7a2576a1c7c3682f4dcd9c09a58ddafe19612c21bf4a";
    const R_OUT_ROW_1X8_TO_3X5: &str = "873d897da5886e2fbe7697b9199a38873d897da5886e2fbe7697b9199a38873d897da5886e2fbe7697b9199a38";
    // col_8x1_to_5x3: input 1x8 -> output 3x5; PIL max diff 0
    const R_IN_COL_8X1_TO_5X3: &str = "29aee9687b4654c7fda6d990d2aa7e308749be420896df30";
    const R_OUT_COL_8X1_TO_5X3: &str = "4097a54097a54097a565b7ba65b7ba65b7bab9c78fb9c78fb9c78f6e723e6e723e6e723ea89e1da89e1da89e1d";
    // tiny_2x2_to_1x1: input 2x2 -> output 1x1; PIL max diff 0
    const R_IN_TINY_2X2_TO_1X1: &str = "fd2fb56fabfe474a1d7d8322";
    const R_OUT_TINY_2X2_TO_1X1: &str = "8c6a7d";
    // big_3x2_to_9x7: input 3x2 -> output 7x9; PIL max diff 0
    const R_IN_BIG_3X2_TO_9X7: &str = "bab056a5c9acf0b3136b2d56235ebe19c0bd";
    const R_OUT_BIG_3X2_TO_9X7: &str = "c4bd4ec0c25fb5cd90b4d5aad8c764ffb510ffae00c1b74ebcbc5fb0c790aed0abd0c468f7b518ffaf00baaa4eb4af5fa6bb90a1c5adbfbf71e2b527f0b20aaa8e4ea3945f91a19086b0b09cb482b8b547c2b730976b4d8e72607681906494b570a79981b67088bd6184484c7850605b60904277ba4399b04ab7994dc391742c4c6735604646902762bd208ec120b7b91fc8b76d1f4c5f28603c3a901a57bf0f89ca0bb7c809cbc96a194c5b22603734901452c00786ce01b7d000ccd2";


    #[test]
    fn resize_identity_and_constant() {
        let img = RgbImage { width: 4, height: 3, rgb: (0..36u8).map(|i| i * 7).collect() };
        assert_eq!(img.resize_bicubic(4, 3), img);
        let flat = RgbImage { width: 5, height: 7, rgb: vec![100; 5 * 7 * 3] };
        let out = flat.resize_bicubic(13, 9);
        assert_eq!((out.width, out.height), (13, 9));
        assert!(out.rgb.iter().all(|&v| v == 100), "constant image must stay constant");
    }

    fn check_resize(name: &str, in_w: usize, in_h: usize, out_w: usize, out_h: usize, in_hex: &str, out_hex: &str) {
        let input = hex(in_hex);
        let expected = hex(out_hex);
        assert_eq!(input.len(), in_w * in_h * 3, "{name}: bad fixture input size");
        assert_eq!(expected.len(), out_w * out_h * 3, "{name}: bad fixture output size");
        let img = RgbImage { width: in_w, height: in_h, rgb: input };
        let out = img.resize_bicubic(out_w, out_h);
        assert_eq!((out.width, out.height), (out_w, out_h), "{name}: output dims");
        assert_eq!(out.rgb, expected, "{name}: resize output differs from the torchvision reference");
    }

    #[test]
    fn resize_matches_torchvision_reference() {
        // Reference outputs produced by torchvision.transforms.v2.functional.resize(uint8 CHW,
        // [out_h, out_w], InterpolationMode.BICUBIC, antialias=True) on PyTorch 2.16.0+cpu.
        check_resize("up 5x4 -> 8x6", 5, 4, 8, 6, R_IN_UP_5X4_TO_8X6, R_OUT_UP_5X4_TO_8X6);
        check_resize("down 11x9 -> 5x4", 11, 9, 5, 4, R_IN_DOWN_9X11_TO_4X5, R_OUT_DOWN_9X11_TO_4X5);
        check_resize("mixed 13x7 -> 6x10", 13, 7, 6, 10, R_IN_MIXED_7X13_TO_10X6, R_OUT_MIXED_7X13_TO_10X6);
        check_resize("row 8x1 -> 5x3", 8, 1, 5, 3, R_IN_ROW_1X8_TO_3X5, R_OUT_ROW_1X8_TO_3X5);
        check_resize("col 1x8 -> 3x5", 1, 8, 3, 5, R_IN_COL_8X1_TO_5X3, R_OUT_COL_8X1_TO_5X3);
        check_resize("tiny 2x2 -> 1x1", 2, 2, 1, 1, R_IN_TINY_2X2_TO_1X1, R_OUT_TINY_2X2_TO_1X1);
        check_resize("big 3x2 -> 7x9 (w x h)", 3, 2, 7, 9, R_IN_BIG_3X2_TO_9X7, R_OUT_BIG_3X2_TO_9X7);
    }

    #[test]
    fn resize_i32_path_matches_i64_path() {
        // The i32 accumulators (chosen when `i32_safe` proves no overflow) must
        // be bit-identical to the i64 kernels for every shape, including extreme
        // downscales (large tap counts / precision) and 1-pixel axes. Replicates
        // `resize_bicubic`'s two passes with the flag forced each way.
        let resize_with = |img: &RgbImage, ow: usize, oh: usize, i32_safe: bool| -> Vec<u8> {
            let fh = |a: usize, b: usize| {
                let mut f = compute_axis_filter(a, b);
                f.i32_safe = i32_safe;
                f
            };
            let mid = if ow != img.width {
                let f = fh(img.width, ow);
                filter_horizontal(&img.rgb, img.height, img.width, ow, &f)
            } else {
                img.rgb.clone()
            };
            if oh != img.height {
                let f = fh(img.height, oh);
                filter_vertical(&mid, oh, ow, &f)
            } else {
                mid
            }
        };
        let gradient = |w: usize, h: usize| {
            let mut rgb = vec![0u8; w * h * 3];
            for y in 0..h {
                for x in 0..w {
                    for c in 0..3 {
                        rgb[(y * w + x) * 3 + c] = ((x * 7 + y * 13 + c * 41) % 256) as u8;
                    }
                }
            }
            RgbImage { width: w, height: h, rgb }
        };
        for (w, h, ow, oh) in [
            (37, 29, 16, 16),
            (64, 48, 128, 96),
            (400, 300, 32, 32),
            (1000, 750, 992, 736),
            (1, 1, 32, 32),
            (5, 3, 7, 9),
            (512, 384, 512, 736),
            (384, 512, 736, 512),
        ] {
            let img = gradient(w, h);
            assert_eq!(
                resize_with(&img, ow, oh, true),
                resize_with(&img, ow, oh, false),
                "i32 vs i64 resize mismatch for {w}x{h} -> {ow}x{oh}"
            );
            assert_eq!(resize_with(&img, ow, oh, true), img.resize_bicubic(ow, oh).rgb);
        }
    }

    // ------------------------------------------------------------------ smart_resize

    #[test]
    fn smart_resize_basic_cases() {
        // 100x100 -> upscaled to exactly 65536 pixels (256x256).
        assert_eq!(smart_resize(100, 100, 32, 65536, 16_777_216).unwrap(), (256, 256));
        // Already aligned and within range -> unchanged.
        assert_eq!(smart_resize(480, 640, 32, 65536, 16_777_216).unwrap(), (480, 640));
        // COCO cats 480x640.
        assert_eq!(smart_resize(480, 640, 32, 65536, 16_777_216).unwrap(), (480, 640));
        // 1080p: 1080 -> 34*32 = 1088 (33.75 rounds up), 1920 stays.
        assert_eq!(smart_resize(1080, 1920, 32, 65536, 16_777_216).unwrap(), (1088, 1920));
        // 3000x4000 -> 94*32=3008 x 4000, still below max pixels.
        assert_eq!(smart_resize(3000, 4000, 32, 65536, 16_777_216).unwrap(), (3008, 4000));
    }

    #[test]
    fn smart_resize_half_to_even_rounding() {
        // Python round(): 2.5 -> 2, 3.5 -> 4, 4.5 -> 4.
        let big = 1usize << 40;
        assert_eq!(smart_resize(80, 80, 32, 1, big).unwrap(), (64, 64));
        assert_eq!(smart_resize(112, 112, 32, 1, big).unwrap(), (128, 128));
        assert_eq!(smart_resize(144, 144, 32, 1, big).unwrap(), (128, 128));
        // 1200/32 = 37.5 -> 38 => 1216.
        assert_eq!(smart_resize(1200, 1600, 32, 1, big).unwrap(), (1216, 1600));
    }

    #[test]
    fn smart_resize_min_max_branches() {
        // Upscale branch with aspect ratio: 57x40 -> 224x320.
        assert_eq!(smart_resize(40, 57, 32, 65536, 16_777_216).unwrap(), (224, 320));
        // Wide aspect: 640x200 -> 640x192 (one axis snapped down, still >= min pixels).
        assert_eq!(smart_resize(200, 640, 32, 65536, 16_777_216).unwrap(), (192, 640));
        // Tiny 5x7 -> 224x320.
        assert_eq!(smart_resize(5, 7, 32, 65536, 16_777_216).unwrap(), (224, 320));
        // Max-pixels branch: 1000x1000 with max 65536 -> 256x256.
        assert_eq!(smart_resize(1000, 1000, 32, 1, 65536).unwrap(), (256, 256));
        // 4000x6000 exceeds 16.7M pixels -> downscaled below max while keeping aspect.
        let (h, w) = smart_resize(4000, 6000, 32, 65536, 16_777_216).unwrap();
        assert!(h * w <= 16_777_216);
        assert!(h % 32 == 0 && w % 32 == 0);
        assert_eq!((h, w), (3328, 4992)); // verified against the Python reference
    }

    #[test]
    fn smart_resize_errors() {
        assert!(smart_resize(1, 201, 32, 65536, 16_777_216).is_err()); // ratio 201 > 200
        assert_eq!(smart_resize(1, 200, 32, 65536, 16_777_216).unwrap(), (32, 3648));
        assert!(smart_resize(0, 10, 32, 65536, 16_777_216).is_err());
        assert!(smart_resize(10, 10, 0, 65536, 16_777_216).is_err());
        assert!(smart_resize(10, 10, 32, 65536, 0).is_err());
        // Reference returns (0, 0) here; we refuse to return a zero dimension.
        assert!(smart_resize(1, 1, 32, 0, 1 << 30).is_err());
    }

    // ------------------------------------------------------------------ ordering helpers

    #[test]
    fn merge_raster_helpers_roundtrip() {
        let (gh, gw) = (6, 8);
        let mut seen = vec![false; gh * gw];
        for r in 0..gh * gw {
            let m = raster_to_merge_index(r, gh, gw);
            assert!(m < gh * gw);
            assert!(!seen[m]);
            seen[m] = true;
            assert_eq!(merge_to_raster_index(m, gh, gw), r);
        }
        // First 2x2 block: merge indices 0,1,2,3 are raster 0,1,8,9.
        assert_eq!(merge_to_raster_index(0, gh, gw), 0);
        assert_eq!(merge_to_raster_index(1, gh, gw), 1);
        assert_eq!(merge_to_raster_index(2, gh, gw), 8);
        assert_eq!(merge_to_raster_index(3, gh, gw), 9);
        // Next block to the right: raster 2,3,10,11.
        assert_eq!(merge_to_raster_index(4, gh, gw), 2);
        assert_eq!(merge_to_raster_index(5, gh, gw), 3);
        assert_eq!(merge_to_raster_index(6, gh, gw), 10);
        assert_eq!(merge_to_raster_index(7, gh, gw), 11);
        // Next block row.
        assert_eq!(raster_to_merge_index(16, gh, gw), 4 * (gw / 2));
    }

    // ------------------------------------------------------------------ preprocessing

    /// Deterministic 256x256 test image (already the target size: 65536 px, no resize) whose
    /// pixel values encode their coordinates: R = x, G = y, B = (x + y) & 255.
    fn coord_image_256() -> RgbImage {
        let mut rgb = Vec::with_capacity(256 * 256 * 3);
        for y in 0..256usize {
            for x in 0..256usize {
                rgb.push(x as u8);
                rgb.push(y as u8);
                rgb.push(((x + y) & 255) as u8);
            }
        }
        RgbImage { width: 256, height: 256, rgb }
    }

    #[test]
    fn preprocess_layout_and_values_256() {
        let img = coord_image_256();
        // 256x256 is already 8x8 blocks of 32, so no resize occurs.
        assert_eq!(smart_resize(256, 256, 32, 65536, 16_777_216).unwrap(), (256, 256));
        let out = preprocess_image(&img).unwrap();
        assert_eq!((out.resized_h, out.resized_w), (256, 256));
        assert_eq!((out.grid_h, out.grid_w), (16, 16));
        assert_eq!(out.num_patches, 256);
        assert_eq!(out.num_image_tokens, 64);
        assert_eq!(out.pixel_values.len(), 256 * PATCH_DIM);
        assert_eq!(out.positions.len(), 256);
        assert!(out.pixel_values.iter().all(|v| (-1.0..=1.0).contains(v)));

        let lut = normalized_lut();
        // Check every patch's position and a sample of its values.
        for (k, &(row, col)) in out.positions.iter().enumerate() {
            let pv = &out.pixel_values[k * PATCH_DIM..(k + 1) * PATCH_DIM];
            for c in 0..3usize {
                for t in 0..2usize {
                    for py in 0..16usize {
                        for px in 0..16usize {
                            let off = ((c * 2 + t) * 16 + py) * 16 + px;
                            let x = col * 16 + px;
                            let y = row * 16 + py;
                            let p: u8 = match c {
                                0 => x as u8,
                                1 => y as u8,
                                _ => ((x + y) & 255) as u8,
                            };
                            assert_eq!(pv[off], lut[p as usize], "patch {k} ({row},{col}) c={c} t={t} py={py} px={px}");
                        }
                    }
                }
            }
        }
        // Temporal duplication: plane t=1 equals plane t=0 for each channel.
        let pv0 = &out.pixel_values[..PATCH_DIM];
        for c in 0..3usize {
            let t0 = &pv0[(c * 2) * 256..(c * 2 + 1) * 256];
            let t1 = &pv0[(c * 2 + 1) * 256..(c * 2 + 2) * 256];
            assert_eq!(t0, t1);
        }
        // Normalization endpoints.
        assert_eq!(lut[0], -1.0f32);
        assert_eq!(lut[255], 1.0f32);
        assert_eq!(lut[128], (0.5f32) / 127.5f32);
    }

    #[test]
    fn preprocess_merge_block_order_explicit() {
        let out = preprocess_image(&coord_image_256()).unwrap();
        // Merge order of the first merge-block row (grid_w = 16 -> 8 blocks per row):
        // blocks (0,0), (0,1), (0,2) ... produce rows {0,1} x cols {0,1}, {2,3}, {4,5} ...
        let expected_first: [(usize, usize); 12] = [
            (0, 0), (0, 1), (1, 0), (1, 1), // block (0,0)
            (0, 2), (0, 3), (1, 2), (1, 3), // block (0,1)
            (0, 4), (0, 5), (1, 4), (1, 5), // block (0,2)
        ];
        assert_eq!(&out.positions[..12], &expected_first);
        // After 8 blocks the next merge-block row starts at rows 2,3 / cols 0,1.
        assert_eq!(out.positions[32], (2, 0));
        assert_eq!(out.positions[33], (2, 1));
        assert_eq!(out.positions[34], (3, 0));
        assert_eq!(out.positions[35], (3, 1));
        // Index 39: block 9 (row 1, col 1), fourth patch of that block -> (3, 3).
        assert_eq!(out.positions[39], (3, 3));
        // Index 40: block 10 (row 1, col 2), first patch -> (2, 4).
        assert_eq!(out.positions[40], (2, 4));

        // Patch 4 (fifth in merge order) is block (0,1), patch (0,2): covers x 32..48, y 0..16.
        let pv4 = &out.pixel_values[4 * PATCH_DIM..5 * PATCH_DIM];
        // R plane, t=0: first row values are x = 32..48.
        let expected_r: Vec<f32> = (32..48).map(|x| normalized_lut()[x]).collect();
        assert_eq!(&pv4[..16], &expected_r[..]);
        // G plane, t=0 starts at offset 2*256: first row all y=0.
        assert!(pv4[512..528].iter().all(|&v| v == normalized_lut()[0]));
        // Second row of R plane: y=1, x=32..48 (unchanged R).
        assert_eq!(&pv4[16..32], &expected_r[..]);
        // Channel 1 (G) starts at offset 2*256; first row has y = 0.
        let expected_g0: Vec<f32> = (0..16).map(|_| normalized_lut()[0]).collect();
        assert_eq!(&pv4[512..528], &expected_g0[..]);
        // Patch 2 (third in merge order) is (1,0): covers x 0..16, y 16..32.
        let pv2 = &out.pixel_values[2 * PATCH_DIM..3 * PATCH_DIM];
        let expected_x_0_16: Vec<f32> = (0..16).map(|x| normalized_lut()[x]).collect();
        assert_eq!(&pv2[..16], &expected_x_0_16[..]); // R plane row 0 (y = 16)
        assert_eq!(&pv2[16..32], &expected_x_0_16[..]); // R plane row 1 (y = 17)
        // G plane rows 0 and 1 hold y = 16 and y = 17.
        let expected_g_16_17: Vec<f32> =
            (16..18).flat_map(|y| std::iter::repeat(normalized_lut()[y]).take(16)).collect();
        assert_eq!(&pv2[512..544], &expected_g_16_17[..]);
    }

    #[test]
    fn preprocess_small_image_upscale_metadata() {
        // 40x57 gradient: smart_resize -> 224x320, grid 14x20, 280 patches, 70 tokens.
        let (w, h) = (57usize, 40usize);
        let mut rgb = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                rgb.push((x * 255 / (w - 1)) as u8);
                rgb.push((y * 255 / (h - 1)) as u8);
                rgb.push(((x + y) * 3 & 255) as u8);
            }
        }
        let img = RgbImage { width: w, height: h, rgb };
        let out = preprocess_image(&img).unwrap();
        assert_eq!((out.resized_h, out.resized_w), (224, 320));
        assert_eq!((out.grid_h, out.grid_w), (14, 20));
        assert_eq!(out.num_patches, 280);
        assert_eq!(out.num_image_tokens, 70);
        assert_eq!(out.pixel_values.len(), 280 * 1536);
        assert_eq!(out.positions.len(), 280);
        assert_eq!(out.positions[0], (0, 0));
        assert_eq!(out.positions[1], (0, 1));
        assert_eq!(out.positions[2], (1, 0));
        assert_eq!(out.positions[3], (1, 1));
        assert_eq!(out.positions[4], (0, 2));
        assert_eq!(out.positions[279], (13, 19));
        assert!(out.pixel_values.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));

        // Raster-order helpers preserve the covered grid and invert each other.
        let raster = out.pixels_raster_order();
        assert_eq!(raster.len(), out.pixel_values.len());
        for r in 0..out.num_patches {
            let m = raster_to_merge_index(r, out.grid_h, out.grid_w);
            assert_eq!(&raster[r * PATCH_DIM..(r + 1) * PATCH_DIM], &out.pixel_values[m * PATCH_DIM..(m + 1) * PATCH_DIM]);
        }
        let pos_r = out.positions_raster();
        assert_eq!(pos_r[0], (0, 0));
        assert_eq!(pos_r[1], (0, 1));
        assert_eq!(pos_r[out.grid_w], (1, 0));
        assert_eq!(pos_r[out.num_patches - 1], (13, 19));
        // Per-patch merge->raster->merge round trip.
        let per_patch: Vec<usize> = (0..out.num_patches).collect();
        let rr = out.patches_merge_to_raster(&per_patch, 1);
        // Raster index 3 is grid (0, 3), which lives at merge index 5: rr[3] == original merge index 5.
        assert_eq!(raster_to_merge_index(3, 14, 20), 5);
        assert_eq!(rr[0], 0);
        assert_eq!(rr[3], 5);
        assert_eq!(rr[merge_to_raster_index(5, 14, 20)], 5);
        assert_eq!(rr[out.num_patches - 1], out.num_patches - 1);
        assert_eq!(out.patches_raster_to_merge(&rr, 1), per_patch);
    }

    #[test]
    fn preprocess_errors() {
        let bad = RgbImage { width: 2, height: 2, rgb: vec![0; 5] };
        assert!(preprocess_image(&bad).is_err());
        let zero = RgbImage { width: 0, height: 0, rgb: vec![] };
        assert!(preprocess_image(&zero).is_err());
        // Aspect ratio > 200 is rejected by smart_resize.
        let extreme = RgbImage { width: 201, height: 1, rgb: vec![128; 201 * 3] };
        assert!(preprocess_image(&extreme).is_err());
    }
}
