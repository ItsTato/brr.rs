//! brr: a from-scratch CPU inference engine for LFM3-VL-2B.
//! No third-party crates: GGUF parsing, tokenization, quantization kernels,
//! transformer runtime, vision encoder and sampling are all implemented here.

pub mod chat;
pub mod draft;
pub mod gguf;
pub mod image;
pub mod kernels;
pub mod lookup;
pub mod model;
pub mod opencl;
pub mod pool;
pub mod quant;
pub mod sampler;

pub mod tokenizer;
pub mod vision;
