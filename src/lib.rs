//! brr: a from-scratch CPU inference engine for LFM3-VL-2B.
//! No third-party crates: GGUF parsing, tokenization, quantization kernels,
//! transformer runtime, vision encoder and sampling are all implemented here.

pub mod gguf;
pub mod kernels;
pub mod model;
pub mod pool;
pub mod quant;

pub mod tokenizer;
