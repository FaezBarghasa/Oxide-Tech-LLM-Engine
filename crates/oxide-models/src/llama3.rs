use crate::flash_attn::{FlashAttentionConfig, FlashAttentionEngine};
use crate::formats::{GgufFile, SafeTensorsHeader};
use crate::rope::{RopeConfig, RopeScalingEngine, RopeScalingType};
use oxide_core::error::Result;
use oxide_core::traits::ModelConfig;

/// Dense Transformer baseline LLaMA 3.1 8B configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Llama3Config {
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub head_dim_full: Option<usize>,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rms_norm_eps: u32, // Store scaled integer eps (e.g. 1e-5 represented as bits or f32)
    pub eos_token_id: Option<u32>,
    pub rope_theta: u32,
    pub rope_theta_swa: Option<u32>,
    pub sliding_window: Option<usize>,
    pub is_gemma: bool,
    pub is_qwen: bool,
    pub is_lfm3: bool,
    pub shortconv_layers_mask: u64,
    pub conv_l_cache: usize,
    pub final_logit_softcapping: Option<u32>,
    pub rope_scaling_factor: Option<u32>,
    pub rope_scaling_orig_ctx: Option<usize>,
}

impl Default for Llama3Config {
    fn default() -> Self {
        Self {
            hidden_dim: 4096,
            intermediate_dim: 14336,
            num_layers: 32,
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            head_dim_full: None,
            vocab_size: 128_256,
            max_seq_len: 131_072,
            rms_norm_eps: 1e-5f32.to_bits(),
            eos_token_id: Some(128_001),
            rope_theta: 500_000.0f32.to_bits(),
            rope_theta_swa: None,
            sliding_window: None,
            is_gemma: false,
            is_qwen: false,
            is_lfm3: false,
            shortconv_layers_mask: 0,
            conv_l_cache: 7,
            final_logit_softcapping: None,
            rope_scaling_factor: None,
            rope_scaling_orig_ctx: None,
        }
    }
}

impl Llama3Config {
    /// Scaled down lightweight config for low-latency testing, CI, and local host inference.
    #[must_use]
    pub const fn tiny_test_config() -> Self {
        Self {
            hidden_dim: 128,
            intermediate_dim: 256,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            head_dim_full: None,
            vocab_size: 1024,
            max_seq_len: 2048,
            rms_norm_eps: 1e-5f32.to_bits(),
            eos_token_id: Some(2),
            rope_theta: 10_000.0f32.to_bits(),
            rope_theta_swa: None,
            sliding_window: None,
            is_gemma: false,
            is_qwen: false,
            is_lfm3: false,
            shortconv_layers_mask: 0,
            conv_l_cache: 7,
            final_logit_softcapping: None,
            rope_scaling_factor: None,
            rope_scaling_orig_ctx: None,
        }
    }

    #[must_use]
    pub const fn is_layer_shortconv(&self, layer_idx: usize) -> bool {
        if layer_idx < 64 {
            (self.shortconv_layers_mask & (1u64 << layer_idx)) != 0
        } else {
            false
        }
    }

    #[must_use]
    pub fn max_head_dim(&self) -> usize {
        self.head_dim_full
            .unwrap_or(self.head_dim)
            .max(self.head_dim)
    }

    #[must_use]
    pub fn rms_norm_eps_f32(&self) -> f32 {
        f32::from_bits(self.rms_norm_eps)
    }

    #[must_use]
    pub fn rope_theta_f32(&self) -> f32 {
        f32::from_bits(self.rope_theta)
    }

    #[must_use]
    pub fn rope_theta_swa_f32(&self) -> Option<f32> {
        self.rope_theta_swa.map(f32::from_bits)
    }

    #[must_use]
    pub fn rope_scaling_factor_f32(&self) -> Option<f32> {
        self.rope_scaling_factor.map(f32::from_bits)
    }

    #[must_use]
    pub fn final_logit_softcapping_f32(&self) -> Option<f32> {
        self.final_logit_softcapping.map(f32::from_bits)
    }

    /// Construct configuration from a ModelSpecification in the catalog.
    #[must_use]
    pub fn from_spec(spec: &crate::registry::ModelSpecification) -> Self {
        Self {
            hidden_dim: spec.hidden_dim as usize,
            intermediate_dim: spec.intermediate_dim as usize,
            num_layers: spec.num_layers as usize,
            num_heads: spec.num_heads as usize,
            num_kv_heads: spec.num_kv_heads as usize,
            head_dim: spec.head_dim as usize,
            head_dim_full: None,
            vocab_size: spec.vocab_size as usize,
            max_seq_len: spec.max_context_tokens as usize,
            rms_norm_eps: 1e-5f32.to_bits(),
            eos_token_id: None,
            rope_theta: 500_000.0f32.to_bits(),
            rope_theta_swa: None,
            sliding_window: None,
            is_gemma: false,
            is_qwen: false,
            is_lfm3: false,
            shortconv_layers_mask: 0,
            conv_l_cache: 7,
            final_logit_softcapping: None,
            rope_scaling_factor: None,
            rope_scaling_orig_ctx: None,
        }
    }

    /// Construct configuration dynamically from a parsed GGUF file header.
    #[must_use]
    pub fn from_gguf(gguf: &GgufFile) -> Self {
        let arch = gguf.architecture();
        let hidden_dim = gguf
            .get_u64(&format!("{arch}.embedding_length"))
            .unwrap_or(4096) as usize;
        let num_layers = gguf.get_u64(&format!("{arch}.block_count")).unwrap_or(32) as usize;
        let num_heads = gguf
            .get_u64(&format!("{arch}.attention.head_count"))
            .unwrap_or(32) as usize;
        let num_kv_heads = gguf
            .get_u64(&format!("{arch}.attention.head_count_kv"))
            .unwrap_or(num_heads as u64) as usize;

        // Determine accurate head_dim from tensor shapes
        let head_dim = if let Some(t) = gguf.tensors.get("blk.0.attn_q.weight") {
            if t.dimensions.len() >= 2 && num_heads > 0 {
                (t.dimensions[1] as usize) / num_heads
            } else {
                hidden_dim.checked_div(num_heads).unwrap_or(128)
            }
        } else if let Some(t) = gguf.tensors.get("blk.3.attn_q.weight") {
            if t.dimensions.len() >= 2 && num_heads > 0 {
                (t.dimensions[1] as usize) / num_heads
            } else {
                hidden_dim.checked_div(num_heads).unwrap_or(128)
            }
        } else if let Some(t) = gguf.tensors.get("blk.0.attn_qkv.weight") {
            let total_heads = num_heads + 2 * num_kv_heads;
            if t.dimensions.len() >= 2 && total_heads > 0 {
                (t.dimensions[1] as usize) / total_heads
            } else {
                hidden_dim.checked_div(num_heads).unwrap_or(128)
            }
        } else {
            hidden_dim.checked_div(num_heads).unwrap_or(128)
        };

        // Determine accurate intermediate_dim from ffn tensor shapes
        let intermediate_dim = if let Some(t) = gguf
            .tensors
            .get("blk.0.ffn_gate.weight")
            .or_else(|| gguf.tensors.get("blk.0.ffn_up.weight"))
        {
            if t.dimensions.len() >= 2 {
                t.dimensions[1] as usize
            } else {
                gguf.get_u64(&format!("{arch}.feed_forward_length"))
                    .unwrap_or((hidden_dim * 4) as u64) as usize
            }
        } else {
            gguf.get_u64(&format!("{arch}.feed_forward_length"))
                .unwrap_or((hidden_dim * 4) as u64) as usize
        };

        let max_seq_len = gguf
            .get_u64(&format!("{arch}.context_length"))
            .unwrap_or(8192) as usize;
        let eps = gguf
            .get_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .or_else(|| gguf.get_f32(&format!("{arch}.layer_norm_rms_epsilon")))
            .unwrap_or(1e-5);
        let vocab_size = gguf
            .tensors
            .get("token_embd.weight")
            .and_then(|t| t.dimensions.iter().max().copied())
            .unwrap_or(128_256) as usize;
        let eos_token_id = gguf.get_u32("tokenizer.ggml.eos_token_id");

        let rope_theta = gguf
            .get_f32(&format!("{arch}.rope.freq_base"))
            .unwrap_or(500_000.0);
        let key_len = gguf
            .get_u64(&format!("{arch}.attention.key_length"))
            .map(|v| v as usize);
        let key_len_swa = gguf
            .get_u64(&format!("{arch}.attention.key_length_swa"))
            .map(|v| v as usize);
        let head_dim_full = key_len;
        let rope_theta_swa = gguf
            .get_f32(&format!("{arch}.rope.freq_base_swa"))
            .map(f32::to_bits);
        let sliding_window = gguf
            .get_u64(&format!("{arch}.attention.sliding_window"))
            .map(|v| v as usize);
        let head_dim = key_len.or(key_len_swa).unwrap_or(head_dim);

        let is_gemma = arch.contains("gemma");
        let is_qwen = arch.contains("qwen");
        let is_lfm3 = arch == "lfm3" || arch == "lfm";
        let conv_l_cache = gguf
            .get_u32(&format!("{arch}.shortconv.l_cache"))
            .unwrap_or(7) as usize;
        let mut shortconv_layers_mask = 0u64;
        if is_lfm3 {
            if let Some(kv_counts) = gguf.get_u32_array(&format!("{arch}.attention.head_count_kv"))
            {
                for (i, &kv_cnt) in kv_counts.iter().enumerate().take(num_layers) {
                    if kv_cnt == 0 && i < 64 {
                        shortconv_layers_mask |= 1u64 << i;
                    }
                }
            } else {
                for i in 0..num_layers.min(64) {
                    if gguf
                        .tensors
                        .contains_key(&format!("blk.{i}.shortconv.conv.weight"))
                    {
                        shortconv_layers_mask |= 1u64 << i;
                    }
                }
            }
        }
        let final_logit_softcapping = gguf
            .get_f32(&format!("{arch}.final_logit_softcapping"))
            .map(f32::to_bits);

        let rope_scaling_factor = gguf
            .get_f32(&format!("{arch}.rope.scaling.factor"))
            .map(f32::to_bits);
        let rope_scaling_orig_ctx = gguf
            .get_u64(&format!("{arch}.rope.scaling.original_context_length"))
            .map(|v| v as usize);

        Self {
            hidden_dim,
            intermediate_dim,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            head_dim_full,
            vocab_size,
            max_seq_len,
            rms_norm_eps: eps.to_bits(),
            eos_token_id,
            rope_theta: rope_theta.to_bits(),
            rope_theta_swa,
            sliding_window,
            is_gemma,
            is_qwen,
            is_lfm3,
            shortconv_layers_mask,
            conv_l_cache,
            final_logit_softcapping,
            rope_scaling_factor,
            rope_scaling_orig_ctx,
        }
    }
}

impl ModelConfig for Llama3Config {
    fn model_name(&self) -> &'static str {
        "Meta-Llama-3.1-8B"
    }

    fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    fn num_layers(&self) -> usize {
        self.num_layers
    }

    fn num_heads(&self) -> usize {
        self.num_heads
    }

    fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    fn head_dim(&self) -> usize {
        self.head_dim
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }
}

/// Single-layer Key-Value Cache containing history tokens.
#[derive(Debug, Clone, Default)]
pub struct Llama3KvCacheLayer {
    pub k: Vec<f32>, // shape: [seq_len, num_kv_heads * head_dim]
    pub v: Vec<f32>, // shape: [seq_len, num_kv_heads * head_dim]
    pub current_len: usize,
    pub shortconv_state: Option<crate::shortconv::ShortConv1DState>,
}

impl Llama3KvCacheLayer {
    #[must_use]
    pub fn new(max_seq_len: usize, kv_dim: usize) -> Self {
        Self {
            k: Vec::with_capacity(max_seq_len * kv_dim),
            v: Vec::with_capacity(max_seq_len * kv_dim),
            current_len: 0,
            shortconv_state: None,
        }
    }

    pub fn append_kv(&mut self, k_token: &[f32], v_token: &[f32]) {
        self.k.extend_from_slice(k_token);
        self.v.extend_from_slice(v_token);
        self.current_len += 1;
    }

    pub fn clear(&mut self) {
        self.k.clear();
        self.v.clear();
        self.current_len = 0;
        if let Some(sc) = &mut self.shortconv_state {
            sc.reset();
        }
    }

    /// Transactionally rewinds speculative tokens without reallocating buffers.
    pub fn rewind(&mut self, target_len: usize, kv_dim: usize) {
        if self.current_len > target_len {
            self.current_len = target_len;
            self.k.truncate(target_len * kv_dim);
            self.v.truncate(target_len * kv_dim);
        }
    }
}

/// Quantized or dense weight matrix with direct SIMD kernel dispatch and zero-copy mmap slicing.
#[derive(Debug, Clone)]
#[allow(non_camel_case_types)]
pub enum QuantizedTensor {
    F32 {
        data: std::borrow::Cow<'static, [f32]>,
        m: usize,
        n: usize,
    },
    Q4_K {
        blocks: std::borrow::Cow<'static, [oxide_quant::BlockQ4_K]>,
        m: usize,
        n: usize,
    },
    Q6_K {
        blocks: std::borrow::Cow<'static, [oxide_quant::BlockQ6_K]>,
        m: usize,
        n: usize,
    },
    Q8_0 {
        blocks: std::borrow::Cow<'static, [oxide_quant::BlockQ8_0]>,
        m: usize,
        n: usize,
    },
    PTQ1_0 {
        blocks: std::borrow::Cow<'static, [oxide_quant::BlockPTQ1_0]>,
        m: usize,
        n: usize,
    },
    Q3_K {
        blocks: std::borrow::Cow<'static, [oxide_quant::BlockQ3_K]>,
        m: usize,
        n: usize,
    },
    Q2_K {
        blocks: std::borrow::Cow<'static, [oxide_quant::BlockQ2_K]>,
        m: usize,
        n: usize,
    },
    Q5_K {
        blocks: std::borrow::Cow<'static, [oxide_quant::BlockQ5_K]>,
        m: usize,
        n: usize,
    },
    Q4_0 {
        blocks: std::borrow::Cow<'static, [oxide_quant::BlockQ4_0]>,
        m: usize,
        n: usize,
    },
    Q5_0 {
        blocks: std::borrow::Cow<'static, [oxide_quant::BlockQ5_0]>,
        m: usize,
        n: usize,
    },
    TQ2_0 {
        blocks: std::borrow::Cow<'static, [oxide_quant::BlockTQ2_0]>,
        m: usize,
        n: usize,
    },
    Q4_1 {
        blocks: std::borrow::Cow<'static, [oxide_quant::BlockQ4_1]>,
        m: usize,
        n: usize,
    },
    Q5_1 {
        blocks: std::borrow::Cow<'static, [oxide_quant::BlockQ5_1]>,
        m: usize,
        n: usize,
    },
    IQ4_NL {
        blocks: std::borrow::Cow<'static, [oxide_quant::BlockIQ4_NL]>,
        m: usize,
        n: usize,
    },
}

impl QuantizedTensor {
    #[must_use]
    pub fn empty() -> Self {
        Self::F32 {
            data: std::borrow::Cow::Borrowed(&[]),
            m: 0,
            n: 0,
        }
    }

    #[must_use]
    pub fn from_f32(data: Vec<f32>, m: usize, n: usize) -> Self {
        Self::F32 {
            data: std::borrow::Cow::Owned(data),
            m,
            n,
        }
    }

    #[must_use]
    pub fn from_f32_slice(data: &'static [f32], m: usize, n: usize) -> Self {
        Self::F32 {
            data: std::borrow::Cow::Borrowed(data),
            m,
            n,
        }
    }

    #[must_use]
    pub fn from_q4_k_slice(blocks: &'static [oxide_quant::BlockQ4_K], m: usize, n: usize) -> Self {
        Self::Q4_K {
            blocks: std::borrow::Cow::Borrowed(blocks),
            m,
            n,
        }
    }

    #[must_use]
    pub fn from_q6_k_slice(blocks: &'static [oxide_quant::BlockQ6_K], m: usize, n: usize) -> Self {
        Self::Q6_K {
            blocks: std::borrow::Cow::Borrowed(blocks),
            m,
            n,
        }
    }

    #[must_use]
    pub fn from_q8_0_slice(blocks: &'static [oxide_quant::BlockQ8_0], m: usize, n: usize) -> Self {
        Self::Q8_0 {
            blocks: std::borrow::Cow::Borrowed(blocks),
            m,
            n,
        }
    }

    #[must_use]
    pub fn from_ptq1_0_slice(
        blocks: &'static [oxide_quant::BlockPTQ1_0],
        m: usize,
        n: usize,
    ) -> Self {
        Self::PTQ1_0 {
            blocks: std::borrow::Cow::Borrowed(blocks),
            m,
            n,
        }
    }

    #[must_use]
    pub fn from_q3_k_slice(blocks: &'static [oxide_quant::BlockQ3_K], m: usize, n: usize) -> Self {
        Self::Q3_K {
            blocks: std::borrow::Cow::Borrowed(blocks),
            m,
            n,
        }
    }

    #[must_use]
    pub fn from_q2_k_slice(blocks: &'static [oxide_quant::BlockQ2_K], m: usize, n: usize) -> Self {
        Self::Q2_K {
            blocks: std::borrow::Cow::Borrowed(blocks),
            m,
            n,
        }
    }

    #[must_use]
    pub fn from_q5_k_slice(blocks: &'static [oxide_quant::BlockQ5_K], m: usize, n: usize) -> Self {
        Self::Q5_K {
            blocks: std::borrow::Cow::Borrowed(blocks),
            m,
            n,
        }
    }

    #[must_use]
    pub fn from_q4_0_slice(blocks: &'static [oxide_quant::BlockQ4_0], m: usize, n: usize) -> Self {
        Self::Q4_0 {
            blocks: std::borrow::Cow::Borrowed(blocks),
            m,
            n,
        }
    }

    #[must_use]
    pub fn from_q5_0_slice(blocks: &'static [oxide_quant::BlockQ5_0], m: usize, n: usize) -> Self {
        Self::Q5_0 {
            blocks: std::borrow::Cow::Borrowed(blocks),
            m,
            n,
        }
    }

    #[must_use]
    pub fn from_tq2_0_slice(
        blocks: &'static [oxide_quant::BlockTQ2_0],
        m: usize,
        n: usize,
    ) -> Self {
        Self::TQ2_0 {
            blocks: std::borrow::Cow::Borrowed(blocks),
            m,
            n,
        }
    }

    #[must_use]
    pub fn from_q4_1_slice(blocks: &'static [oxide_quant::BlockQ4_1], m: usize, n: usize) -> Self {
        Self::Q4_1 {
            blocks: std::borrow::Cow::Borrowed(blocks),
            m,
            n,
        }
    }

    #[must_use]
    pub fn from_q5_1_slice(blocks: &'static [oxide_quant::BlockQ5_1], m: usize, n: usize) -> Self {
        Self::Q5_1 {
            blocks: std::borrow::Cow::Borrowed(blocks),
            m,
            n,
        }
    }

    #[must_use]
    pub fn from_iq4_nl_slice(
        blocks: &'static [oxide_quant::BlockIQ4_NL],
        m: usize,
        n: usize,
    ) -> Self {
        Self::IQ4_NL {
            blocks: std::borrow::Cow::Borrowed(blocks),
            m,
            n,
        }
    }

    #[must_use]
    pub fn rows(&self) -> usize {
        match self {
            Self::F32 { m, .. }
            | Self::Q4_K { m, .. }
            | Self::Q6_K { m, .. }
            | Self::Q8_0 { m, .. }
            | Self::PTQ1_0 { m, .. }
            | Self::Q3_K { m, .. }
            | Self::Q2_K { m, .. }
            | Self::Q5_K { m, .. }
            | Self::Q4_0 { m, .. }
            | Self::Q5_0 { m, .. }
            | Self::TQ2_0 { m, .. }
            | Self::Q4_1 { m, .. }
            | Self::Q5_1 { m, .. }
            | Self::IQ4_NL { m, .. } => *m,
        }
    }

    #[must_use]
    pub fn cols(&self) -> usize {
        match self {
            Self::F32 { n, .. }
            | Self::Q4_K { n, .. }
            | Self::Q6_K { n, .. }
            | Self::Q8_0 { n, .. }
            | Self::PTQ1_0 { n, .. }
            | Self::Q3_K { n, .. }
            | Self::Q2_K { n, .. }
            | Self::Q5_K { n, .. }
            | Self::Q4_0 { n, .. }
            | Self::Q5_0 { n, .. }
            | Self::TQ2_0 { n, .. }
            | Self::Q4_1 { n, .. }
            | Self::Q5_1 { n, .. }
            | Self::IQ4_NL { n, .. } => *n,
        }
    }

    /// Zero-copy row slicing of contiguous quantized or F32 weight blocks.
    #[must_use]
    pub fn slice_rows(&self, start_row: usize, num_rows: usize) -> Option<Self> {
        let n = self.cols();
        match self {
            Self::F32 { data, .. } => {
                let start = start_row * n;
                let end = start + num_rows * n;
                if end <= data.len() {
                    match data {
                        std::borrow::Cow::Borrowed(s) => Some(Self::F32 {
                            data: std::borrow::Cow::Borrowed(&s[start..end]),
                            m: num_rows,
                            n,
                        }),
                        std::borrow::Cow::Owned(v) => Some(Self::F32 {
                            data: std::borrow::Cow::Owned(v[start..end].to_vec()),
                            m: num_rows,
                            n,
                        }),
                    }
                } else {
                    None
                }
            }
            Self::Q4_K { blocks, .. } => {
                if !n.is_multiple_of(256) {
                    return None;
                }
                let bpr = n / 256;
                let start_b = start_row * bpr;
                let end_b = start_b + num_rows * bpr;
                if end_b <= blocks.len() {
                    match blocks {
                        std::borrow::Cow::Borrowed(s) => Some(Self::Q4_K {
                            blocks: std::borrow::Cow::Borrowed(&s[start_b..end_b]),
                            m: num_rows,
                            n,
                        }),
                        std::borrow::Cow::Owned(v) => Some(Self::Q4_K {
                            blocks: std::borrow::Cow::Owned(v[start_b..end_b].to_vec()),
                            m: num_rows,
                            n,
                        }),
                    }
                } else {
                    None
                }
            }
            Self::Q6_K { blocks, .. } => {
                if !n.is_multiple_of(256) {
                    return None;
                }
                let bpr = n / 256;
                let start_b = start_row * bpr;
                let end_b = start_b + num_rows * bpr;
                if end_b <= blocks.len() {
                    match blocks {
                        std::borrow::Cow::Borrowed(s) => Some(Self::Q6_K {
                            blocks: std::borrow::Cow::Borrowed(&s[start_b..end_b]),
                            m: num_rows,
                            n,
                        }),
                        std::borrow::Cow::Owned(v) => Some(Self::Q6_K {
                            blocks: std::borrow::Cow::Owned(v[start_b..end_b].to_vec()),
                            m: num_rows,
                            n,
                        }),
                    }
                } else {
                    None
                }
            }
            Self::Q8_0 { blocks, .. } => {
                if !n.is_multiple_of(32) {
                    return None;
                }
                let bpr = n / 32;
                let start_b = start_row * bpr;
                let end_b = start_b + num_rows * bpr;
                if end_b <= blocks.len() {
                    match blocks {
                        std::borrow::Cow::Borrowed(s) => Some(Self::Q8_0 {
                            blocks: std::borrow::Cow::Borrowed(&s[start_b..end_b]),
                            m: num_rows,
                            n,
                        }),
                        std::borrow::Cow::Owned(v) => Some(Self::Q8_0 {
                            blocks: std::borrow::Cow::Owned(v[start_b..end_b].to_vec()),
                            m: num_rows,
                            n,
                        }),
                    }
                } else {
                    None
                }
            }
            Self::PTQ1_0 { blocks, .. } => {
                if !n.is_multiple_of(128) {
                    return None;
                }
                let bpr = n / 128;
                let start_b = start_row * bpr;
                let end_b = start_b + num_rows * bpr;
                if end_b <= blocks.len() {
                    match blocks {
                        std::borrow::Cow::Borrowed(s) => Some(Self::PTQ1_0 {
                            blocks: std::borrow::Cow::Borrowed(&s[start_b..end_b]),
                            m: num_rows,
                            n,
                        }),
                        std::borrow::Cow::Owned(v) => Some(Self::PTQ1_0 {
                            blocks: std::borrow::Cow::Owned(v[start_b..end_b].to_vec()),
                            m: num_rows,
                            n,
                        }),
                    }
                } else {
                    None
                }
            }
            Self::Q3_K { blocks, .. } => {
                if !n.is_multiple_of(256) {
                    return None;
                }
                let bpr = n / 256;
                let start_b = start_row * bpr;
                let end_b = start_b + num_rows * bpr;
                if end_b <= blocks.len() {
                    match blocks {
                        std::borrow::Cow::Borrowed(s) => Some(Self::Q3_K {
                            blocks: std::borrow::Cow::Borrowed(&s[start_b..end_b]),
                            m: num_rows,
                            n,
                        }),
                        std::borrow::Cow::Owned(v) => Some(Self::Q3_K {
                            blocks: std::borrow::Cow::Owned(v[start_b..end_b].to_vec()),
                            m: num_rows,
                            n,
                        }),
                    }
                } else {
                    None
                }
            }
            Self::Q2_K { blocks, .. } => {
                if !n.is_multiple_of(256) {
                    return None;
                }
                let bpr = n / 256;
                let start_b = start_row * bpr;
                let end_b = start_b + num_rows * bpr;
                if end_b <= blocks.len() {
                    match blocks {
                        std::borrow::Cow::Borrowed(s) => Some(Self::Q2_K {
                            blocks: std::borrow::Cow::Borrowed(&s[start_b..end_b]),
                            m: num_rows,
                            n,
                        }),
                        std::borrow::Cow::Owned(v) => Some(Self::Q2_K {
                            blocks: std::borrow::Cow::Owned(v[start_b..end_b].to_vec()),
                            m: num_rows,
                            n,
                        }),
                    }
                } else {
                    None
                }
            }
            Self::Q5_K { blocks, .. } => {
                if !n.is_multiple_of(256) {
                    return None;
                }
                let bpr = n / 256;
                let start_b = start_row * bpr;
                let end_b = start_b + num_rows * bpr;
                if end_b <= blocks.len() {
                    match blocks {
                        std::borrow::Cow::Borrowed(s) => Some(Self::Q5_K {
                            blocks: std::borrow::Cow::Borrowed(&s[start_b..end_b]),
                            m: num_rows,
                            n,
                        }),
                        std::borrow::Cow::Owned(v) => Some(Self::Q5_K {
                            blocks: std::borrow::Cow::Owned(v[start_b..end_b].to_vec()),
                            m: num_rows,
                            n,
                        }),
                    }
                } else {
                    None
                }
            }
            Self::Q4_0 { blocks, .. } => {
                if !n.is_multiple_of(32) {
                    return None;
                }
                let bpr = n / 32;
                let start_b = start_row * bpr;
                let end_b = start_b + num_rows * bpr;
                if end_b <= blocks.len() {
                    match blocks {
                        std::borrow::Cow::Borrowed(s) => Some(Self::Q4_0 {
                            blocks: std::borrow::Cow::Borrowed(&s[start_b..end_b]),
                            m: num_rows,
                            n,
                        }),
                        std::borrow::Cow::Owned(v) => Some(Self::Q4_0 {
                            blocks: std::borrow::Cow::Owned(v[start_b..end_b].to_vec()),
                            m: num_rows,
                            n,
                        }),
                    }
                } else {
                    None
                }
            }
            Self::Q5_0 { blocks, .. } => {
                if !n.is_multiple_of(32) {
                    return None;
                }
                let bpr = n / 32;
                let start_b = start_row * bpr;
                let end_b = start_b + num_rows * bpr;
                if end_b <= blocks.len() {
                    match blocks {
                        std::borrow::Cow::Borrowed(s) => Some(Self::Q5_0 {
                            blocks: std::borrow::Cow::Borrowed(&s[start_b..end_b]),
                            m: num_rows,
                            n,
                        }),
                        std::borrow::Cow::Owned(v) => Some(Self::Q5_0 {
                            blocks: std::borrow::Cow::Owned(v[start_b..end_b].to_vec()),
                            m: num_rows,
                            n,
                        }),
                    }
                } else {
                    None
                }
            }
            Self::TQ2_0 { blocks, .. } => {
                if !n.is_multiple_of(256) {
                    return None;
                }
                let bpr = n / 256;
                let start_b = start_row * bpr;
                let end_b = start_b + num_rows * bpr;
                if end_b <= blocks.len() {
                    match blocks {
                        std::borrow::Cow::Borrowed(s) => Some(Self::TQ2_0 {
                            blocks: std::borrow::Cow::Borrowed(&s[start_b..end_b]),
                            m: num_rows,
                            n,
                        }),
                        std::borrow::Cow::Owned(v) => Some(Self::TQ2_0 {
                            blocks: std::borrow::Cow::Owned(v[start_b..end_b].to_vec()),
                            m: num_rows,
                            n,
                        }),
                    }
                } else {
                    None
                }
            }
            Self::Q4_1 { blocks, .. } => {
                if !n.is_multiple_of(32) {
                    return None;
                }
                let bpr = n / 32;
                let start_b = start_row * bpr;
                let end_b = start_b + num_rows * bpr;
                if end_b <= blocks.len() {
                    match blocks {
                        std::borrow::Cow::Borrowed(s) => Some(Self::Q4_1 {
                            blocks: std::borrow::Cow::Borrowed(&s[start_b..end_b]),
                            m: num_rows,
                            n,
                        }),
                        std::borrow::Cow::Owned(v) => Some(Self::Q4_1 {
                            blocks: std::borrow::Cow::Owned(v[start_b..end_b].to_vec()),
                            m: num_rows,
                            n,
                        }),
                    }
                } else {
                    None
                }
            }
            Self::Q5_1 { blocks, .. } => {
                if !n.is_multiple_of(32) {
                    return None;
                }
                let bpr = n / 32;
                let start_b = start_row * bpr;
                let end_b = start_b + num_rows * bpr;
                if end_b <= blocks.len() {
                    match blocks {
                        std::borrow::Cow::Borrowed(s) => Some(Self::Q5_1 {
                            blocks: std::borrow::Cow::Borrowed(&s[start_b..end_b]),
                            m: num_rows,
                            n,
                        }),
                        std::borrow::Cow::Owned(v) => Some(Self::Q5_1 {
                            blocks: std::borrow::Cow::Owned(v[start_b..end_b].to_vec()),
                            m: num_rows,
                            n,
                        }),
                    }
                } else {
                    None
                }
            }
            Self::IQ4_NL { blocks, .. } => {
                if !n.is_multiple_of(32) {
                    return None;
                }
                let bpr = n / 32;
                let start_b = start_row * bpr;
                let end_b = start_b + num_rows * bpr;
                if end_b <= blocks.len() {
                    match blocks {
                        std::borrow::Cow::Borrowed(s) => Some(Self::IQ4_NL {
                            blocks: std::borrow::Cow::Borrowed(&s[start_b..end_b]),
                            m: num_rows,
                            n,
                        }),
                        std::borrow::Cow::Owned(v) => Some(Self::IQ4_NL {
                            blocks: std::borrow::Cow::Owned(v[start_b..end_b].to_vec()),
                            m: num_rows,
                            n,
                        }),
                    }
                } else {
                    None
                }
            }
        }
    }

    /// Extracts a single dequantized embedding row on-the-fly with zero intermediate heap allocations.
    pub fn extract_row(&self, row_idx: usize, out: &mut [f32]) {
        match self {
            Self::F32 { data, n, .. } => {
                let start = row_idx * (*n);
                if start + (*n) <= data.len() && out.len() >= *n {
                    out[..*n].copy_from_slice(&data[start..start + *n]);
                }
            }
            Self::Q8_0 { blocks, n, .. } => {
                let blocks_per_row = *n / 32;
                let start_block = row_idx * blocks_per_row;
                if start_block + blocks_per_row <= blocks.len() && out.len() >= *n {
                    for b in 0..blocks_per_row {
                        let blk = &blocks[start_block + b];
                        let d = blk.scale.to_f32();
                        for i in 0..32 {
                            out[b * 32 + i] = f32::from(blk.qs[i]) * d;
                        }
                    }
                }
            }
            Self::Q4_K { blocks, n, .. } => {
                let blocks_per_row = *n / 256;
                let start_block = row_idx * blocks_per_row;
                if start_block + blocks_per_row <= blocks.len() && out.len() >= *n {
                    let mut chunk = [0.0f32; 256];
                    for b in 0..blocks_per_row {
                        blocks[start_block + b].dequantize(&mut chunk);
                        out[b * 256..(b + 1) * 256].copy_from_slice(&chunk);
                    }
                }
            }
            Self::Q6_K { blocks, n, .. } => {
                let blocks_per_row = *n / 256;
                let start_block = row_idx * blocks_per_row;
                if start_block + blocks_per_row <= blocks.len() && out.len() >= *n {
                    let mut chunk = [0.0f32; 256];
                    for b in 0..blocks_per_row {
                        blocks[start_block + b].dequantize(&mut chunk);
                        out[b * 256..(b + 1) * 256].copy_from_slice(&chunk);
                    }
                }
            }
            Self::PTQ1_0 { blocks, n, .. } => {
                let blocks_per_row = *n / 128;
                let start_block = row_idx * blocks_per_row;
                if start_block + blocks_per_row <= blocks.len() && out.len() >= *n {
                    let mut chunk = [0.0f32; 128];
                    for b in 0..blocks_per_row {
                        blocks[start_block + b].dequantize(&mut chunk);
                        out[b * 128..(b + 1) * 128].copy_from_slice(&chunk);
                    }
                }
            }
            Self::Q3_K { blocks, n, .. } => {
                let blocks_per_row = *n / 256;
                let start_block = row_idx * blocks_per_row;
                if start_block + blocks_per_row <= blocks.len() && out.len() >= *n {
                    let mut chunk = [0.0f32; 256];
                    for b in 0..blocks_per_row {
                        blocks[start_block + b].dequantize(&mut chunk);
                        out[b * 256..(b + 1) * 256].copy_from_slice(&chunk);
                    }
                }
            }
            Self::Q2_K { blocks, n, .. } => {
                let blocks_per_row = *n / 256;
                let start_block = row_idx * blocks_per_row;
                if start_block + blocks_per_row <= blocks.len() && out.len() >= *n {
                    let mut chunk = [0.0f32; 256];
                    for b in 0..blocks_per_row {
                        blocks[start_block + b].dequantize(&mut chunk);
                        out[b * 256..(b + 1) * 256].copy_from_slice(&chunk);
                    }
                }
            }
            Self::Q5_K { blocks, n, .. } => {
                let blocks_per_row = *n / 256;
                let start_block = row_idx * blocks_per_row;
                if start_block + blocks_per_row <= blocks.len() && out.len() >= *n {
                    let mut chunk = [0.0f32; 256];
                    for b in 0..blocks_per_row {
                        blocks[start_block + b].dequantize(&mut chunk);
                        out[b * 256..(b + 1) * 256].copy_from_slice(&chunk);
                    }
                }
            }
            Self::Q4_0 { blocks, n, .. } => {
                let blocks_per_row = *n / 32;
                let start_block = row_idx * blocks_per_row;
                if start_block + blocks_per_row <= blocks.len() && out.len() >= *n {
                    let mut chunk = [0.0f32; 32];
                    for b in 0..blocks_per_row {
                        blocks[start_block + b].dequantize(&mut chunk);
                        out[b * 32..(b + 1) * 32].copy_from_slice(&chunk);
                    }
                }
            }
            Self::Q5_0 { blocks, n, .. } => {
                let blocks_per_row = *n / 32;
                let start_block = row_idx * blocks_per_row;
                if start_block + blocks_per_row <= blocks.len() && out.len() >= *n {
                    let mut chunk = [0.0f32; 32];
                    for b in 0..blocks_per_row {
                        blocks[start_block + b].dequantize(&mut chunk);
                        out[b * 32..(b + 1) * 32].copy_from_slice(&chunk);
                    }
                }
            }
            Self::TQ2_0 { blocks, n, .. } => {
                let blocks_per_row = *n / 256;
                let start_block = row_idx * blocks_per_row;
                if start_block + blocks_per_row <= blocks.len() && out.len() >= *n {
                    let mut chunk = [0.0f32; 256];
                    for b in 0..blocks_per_row {
                        blocks[start_block + b].dequantize(&mut chunk);
                        out[b * 256..(b + 1) * 256].copy_from_slice(&chunk);
                    }
                }
            }
            Self::Q4_1 { blocks, n, .. } => {
                let blocks_per_row = *n / 32;
                let start_block = row_idx * blocks_per_row;
                if start_block + blocks_per_row <= blocks.len() && out.len() >= *n {
                    let mut chunk = [0.0f32; 32];
                    for b in 0..blocks_per_row {
                        blocks[start_block + b].dequantize(&mut chunk);
                        out[b * 32..(b + 1) * 32].copy_from_slice(&chunk);
                    }
                }
            }
            Self::Q5_1 { blocks, n, .. } => {
                let blocks_per_row = *n / 32;
                let start_block = row_idx * blocks_per_row;
                if start_block + blocks_per_row <= blocks.len() && out.len() >= *n {
                    let mut chunk = [0.0f32; 32];
                    for b in 0..blocks_per_row {
                        blocks[start_block + b].dequantize(&mut chunk);
                        out[b * 32..(b + 1) * 32].copy_from_slice(&chunk);
                    }
                }
            }
            Self::IQ4_NL { blocks, n, .. } => {
                let blocks_per_row = *n / 32;
                let start_block = row_idx * blocks_per_row;
                if start_block + blocks_per_row <= blocks.len() && out.len() >= *n {
                    let mut chunk = [0.0f32; 32];
                    for b in 0..blocks_per_row {
                        blocks[start_block + b].dequantize(&mut chunk);
                        out[b * 32..(b + 1) * 32].copy_from_slice(&chunk);
                    }
                }
            }
        }
    }

    /// High-performance SIMD GEMV vector-matrix multiply dispatching directly to native quantized kernels.
    #[inline(always)]
    pub fn gemv(&self, vector: &[f32], output: &mut [f32]) {
        match self {
            Self::F32 { data, m, n } => {
                oxide_quant::simd::gemv_blocked_f32(data.as_ref(), vector, *m, *n, output);
            }
            Self::Q4_K { blocks, m, n } => {
                oxide_quant::simd::gemv_q4_k(blocks.as_ref(), vector, *m, *n, output);
            }
            Self::Q6_K { blocks, m, n } => {
                oxide_quant::simd::gemv_q6_k(blocks.as_ref(), vector, *m, *n, output);
            }
            Self::Q8_0 { blocks, m, n } => {
                assert!(
                    vector.len() >= *n,
                    "Q8_0 gemv: vector.len() ({}) < n ({}) for m={}",
                    vector.len(),
                    *n,
                    *m
                );
                assert!(
                    output.len() >= *m,
                    "Q8_0 gemv: output.len() ({}) < m ({}) for n={}",
                    output.len(),
                    *m,
                    *n
                );
                oxide_quant::simd::gemv_q8_0(blocks.as_ref(), vector, *m, *n, output);
            }
            Self::PTQ1_0 { blocks, m, n } => {
                assert!(
                    vector.len() >= *n,
                    "PTQ1_0 gemv: vector.len() ({}) < n ({}) for m={}",
                    vector.len(),
                    *n,
                    *m
                );
                assert!(
                    output.len() >= *m,
                    "PTQ1_0 gemv: output.len() ({}) < m ({}) for n={}",
                    output.len(),
                    *m,
                    *n
                );
                oxide_quant::simd::gemv_ptq1_0(blocks.as_ref(), vector, *m, *n, output);
            }
            Self::Q3_K { blocks, m, n } => {
                let mut chunk = [0.0f32; 256];
                let bpr = *n / 256;
                for r in 0..*m {
                    let mut sum = 0.0f32;
                    for b in 0..bpr {
                        blocks[r * bpr + b].dequantize(&mut chunk);
                        for i in 0..256 {
                            sum += chunk[i] * vector[b * 256 + i];
                        }
                    }
                    output[r] = sum;
                }
            }
            Self::Q2_K { blocks, m, n } => {
                let mut chunk = [0.0f32; 256];
                let bpr = *n / 256;
                for r in 0..*m {
                    let mut sum = 0.0f32;
                    for b in 0..bpr {
                        blocks[r * bpr + b].dequantize(&mut chunk);
                        for i in 0..256 {
                            sum += chunk[i] * vector[b * 256 + i];
                        }
                    }
                    output[r] = sum;
                }
            }
            Self::Q5_K { blocks, m, n } => {
                let mut chunk = [0.0f32; 256];
                let bpr = *n / 256;
                for r in 0..*m {
                    let mut sum = 0.0f32;
                    for b in 0..bpr {
                        blocks[r * bpr + b].dequantize(&mut chunk);
                        for i in 0..256 {
                            sum += chunk[i] * vector[b * 256 + i];
                        }
                    }
                    output[r] = sum;
                }
            }
            Self::Q4_0 { blocks, m, n } => {
                oxide_quant::simd::gemv_q4_0(blocks.as_ref(), vector, *m, *n, output);
            }
            Self::Q5_0 { blocks, m, n } => {
                oxide_quant::simd::gemv_q5_0(blocks.as_ref(), vector, *m, *n, output);
            }
            Self::TQ2_0 { blocks, m, n } => {
                let mut chunk = [0.0f32; 256];
                let bpr = *n / 256;
                for r in 0..*m {
                    let mut sum = 0.0f32;
                    for b in 0..bpr {
                        blocks[r * bpr + b].dequantize(&mut chunk);
                        for i in 0..256 {
                            sum += chunk[i] * vector[b * 256 + i];
                        }
                    }
                    output[r] = sum;
                }
            }
            Self::Q4_1 { blocks, m, n } => {
                let mut chunk = [0.0f32; 32];
                let bpr = *n / 32;
                for r in 0..*m {
                    let mut sum = 0.0f32;
                    for b in 0..bpr {
                        blocks[r * bpr + b].dequantize(&mut chunk);
                        for i in 0..32 {
                            sum += chunk[i] * vector[b * 32 + i];
                        }
                    }
                    output[r] = sum;
                }
            }
            Self::Q5_1 { blocks, m, n } => {
                let mut chunk = [0.0f32; 32];
                let bpr = *n / 32;
                for r in 0..*m {
                    let mut sum = 0.0f32;
                    for b in 0..bpr {
                        blocks[r * bpr + b].dequantize(&mut chunk);
                        for i in 0..32 {
                            sum += chunk[i] * vector[b * 32 + i];
                        }
                    }
                    output[r] = sum;
                }
            }
            Self::IQ4_NL { blocks, m, n } => {
                let mut chunk = [0.0f32; 32];
                let bpr = *n / 32;
                for r in 0..*m {
                    let mut sum = 0.0f32;
                    for b in 0..bpr {
                        blocks[r * bpr + b].dequantize(&mut chunk);
                        for i in 0..32 {
                            sum += chunk[i] * vector[b * 32 + i];
                        }
                    }
                    output[r] = sum;
                }
            }
        }
    }

    /// High-performance SIMD GEMV utilizing pre-quantized BlockQ8_K activations to avoid redundant quantization.
    #[inline(always)]
    pub fn gemv_with_q8_k_act(
        &self,
        q8_k_act: &[oxide_quant::int_quant::BlockQ8_K],
        vector: &[f32],
        output: &mut [f32],
    ) {
        match self {
            Self::Q4_K { blocks, m, n } => {
                oxide_quant::simd::gemv_q4_k_prequantized(
                    blocks.as_ref(),
                    q8_k_act,
                    *m,
                    *n,
                    output,
                );
            }
            Self::Q6_K { blocks, m, n } => {
                oxide_quant::simd::gemv_q6_k_prequantized(
                    blocks.as_ref(),
                    q8_k_act,
                    *m,
                    *n,
                    output,
                );
            }
            _ => {
                self.gemv(vector, output);
            }
        }
    }

    /// High-performance multithreaded GEMM over a batch of pre-quantized activations for Prefill.
    /// Streams model weights from RAM once per layer across all B tokens in the prompt.
    pub fn gemm_batch(
        &self,
        batch_q8: &[Vec<oxide_quant::int_quant::BlockQ8_K>],
        batch_f32: &[&[f32]],
        output: &mut [f32],
    ) {
        let b = batch_q8.len();
        if b == 0 {
            return;
        }
        let m = self.rows();
        match self {
            Self::Q4_K { blocks, n, .. } => {
                for (t, q8) in batch_q8.iter().enumerate() {
                    let out_slice = &mut output[t * m..(t + 1) * m];
                    oxide_quant::simd::gemv_q4_k_prequantized(
                        blocks.as_ref(),
                        q8,
                        m,
                        *n,
                        out_slice,
                    );
                }
            }
            Self::Q6_K { blocks, n, .. } => {
                for (t, q8) in batch_q8.iter().enumerate() {
                    let out_slice = &mut output[t * m..(t + 1) * m];
                    oxide_quant::simd::gemv_q6_k_prequantized(
                        blocks.as_ref(),
                        q8,
                        m,
                        *n,
                        out_slice,
                    );
                }
            }
            _ => {
                for (t, vec) in batch_f32.iter().enumerate() {
                    let out_slice = &mut output[t * m..(t + 1) * m];
                    self.gemv(vec, out_slice);
                }
            }
        }
    }

    /// Fused 3-way projection (e.g. Q, K, V) over the same normalized input vector.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_gemv_3way(
        t1: &Self,
        out1: &mut [f32],
        t2: &Self,
        out2: &mut [f32],
        t3: &Self,
        out3: &mut [f32],
        vector: &[f32],
        q8_k_act: &mut Vec<oxide_quant::int_quant::BlockQ8_K>,
    ) {
        oxide_quant::simd::quantize_row_q8_k(vector, q8_k_act);
        if let (
            Self::Q4_K {
                blocks: b1,
                m: m1,
                n: n1,
            },
            Self::Q4_K {
                blocks: b2, m: m2, ..
            },
            Self::Q4_K {
                blocks: b3, m: m3, ..
            },
        ) = (t1, t2, t3)
        {
            oxide_quant::simd::gemv_qkv_q4_k_prequantized(
                b1.as_ref(),
                *m1,
                b2.as_ref(),
                *m2,
                b3.as_ref(),
                *m3,
                *n1,
                q8_k_act,
                out1,
                out2,
                out3,
            );
            return;
        }
        if let (
            Self::Q4_K {
                blocks: b1,
                m: m1,
                n: n1,
            },
            Self::Q4_K {
                blocks: b2, m: m2, ..
            },
            Self::Q6_K {
                blocks: b3, m: m3, ..
            },
        ) = (t1, t2, t3)
        {
            oxide_quant::simd::gemv_qkv_q4_k_q6_k_prequantized(
                b1.as_ref(),
                *m1,
                b2.as_ref(),
                *m2,
                b3.as_ref(),
                *m3,
                *n1,
                q8_k_act,
                out1,
                out2,
                out3,
            );
            return;
        }
        t1.gemv_with_q8_k_act(q8_k_act, vector, out1);
        t2.gemv_with_q8_k_act(q8_k_act, vector, out2);
        t3.gemv_with_q8_k_act(q8_k_act, vector, out3);
    }

    /// Fused 2-way projection (e.g. Gate and Up) over the same normalized input vector,
    /// optionally computing SwiGLU / GeLU activation in the same ThreadTeam dispatch pass.
    pub fn fused_gemv_2way(
        t1: &Self,
        out1: &mut [f32],
        t2: &Self,
        out2: &mut [f32],
        vector: &[f32],
        q8_k_act: &mut Vec<oxide_quant::int_quant::BlockQ8_K>,
        mut activated: Option<(&mut [f32], bool)>,
    ) -> bool {
        oxide_quant::simd::quantize_row_q8_k(vector, q8_k_act);
        if let (
            Self::Q4_K {
                blocks: b1,
                m: m1,
                n: n1,
            },
            Self::Q4_K {
                blocks: b2, m: m2, ..
            },
            Some((act, is_gemma)),
        ) = (t1, t2, activated.as_mut())
            && *m1 == *m2
        {
            oxide_quant::simd::gemv_gate_up_swiglu_q4_k_prequantized(
                b1.as_ref(),
                b2.as_ref(),
                *m1,
                *n1,
                q8_k_act,
                out1,
                out2,
                act,
                *is_gemma,
            );
            return true;
        }
        t1.gemv_with_q8_k_act(q8_k_act, vector, out1);
        t2.gemv_with_q8_k_act(q8_k_act, vector, out2);
        false
    }

    #[must_use]
    pub fn as_raw_bytes(&self) -> &[u8] {
        match self {
            Self::F32 { data, .. } => {
                // SAFETY: f32 slice trivially reinterprets as u8 slice without alignment fault.
                unsafe {
                    std::slice::from_raw_parts(
                        data.as_ptr().cast::<u8>(),
                        data.len() * std::mem::size_of::<f32>(),
                    )
                }
            }
            Self::Q4_K { blocks, .. } => {
                // SAFETY: BlockQ4_K slice trivially reinterprets as u8 slice without alignment fault.
                unsafe {
                    std::slice::from_raw_parts(
                        blocks.as_ptr().cast::<u8>(),
                        blocks.len() * std::mem::size_of::<oxide_quant::BlockQ4_K>(),
                    )
                }
            }
            Self::Q6_K { blocks, .. } => {
                // SAFETY: BlockQ6_K slice trivially reinterprets as u8 slice without alignment fault.
                unsafe {
                    std::slice::from_raw_parts(
                        blocks.as_ptr().cast::<u8>(),
                        blocks.len() * std::mem::size_of::<oxide_quant::BlockQ6_K>(),
                    )
                }
            }
            Self::Q8_0 { blocks, .. } => {
                // SAFETY: BlockQ8_0 slice trivially reinterprets as u8 slice without alignment fault.
                unsafe {
                    std::slice::from_raw_parts(
                        blocks.as_ptr().cast::<u8>(),
                        blocks.len() * std::mem::size_of::<oxide_quant::BlockQ8_0>(),
                    )
                }
            }
            Self::PTQ1_0 { blocks, .. } => {
                // SAFETY: BlockPTQ1_0 slice trivially reinterprets as u8 slice without alignment fault.
                unsafe {
                    std::slice::from_raw_parts(
                        blocks.as_ptr().cast::<u8>(),
                        blocks.len() * std::mem::size_of::<oxide_quant::BlockPTQ1_0>(),
                    )
                }
            }
            Self::Q3_K { blocks, .. } => {
                // SAFETY: BlockQ3_K slice trivially reinterprets as u8 slice without alignment fault.
                unsafe {
                    std::slice::from_raw_parts(
                        blocks.as_ptr().cast::<u8>(),
                        blocks.len() * std::mem::size_of::<oxide_quant::BlockQ3_K>(),
                    )
                }
            }
            Self::Q2_K { blocks, .. } => {
                // SAFETY: BlockQ2_K slice trivially reinterprets as u8 slice without alignment fault.
                unsafe {
                    std::slice::from_raw_parts(
                        blocks.as_ptr().cast::<u8>(),
                        blocks.len() * std::mem::size_of::<oxide_quant::BlockQ2_K>(),
                    )
                }
            }
            Self::Q5_K { blocks, .. } => {
                // SAFETY: BlockQ5_K slice trivially reinterprets as u8 slice without alignment fault.
                unsafe {
                    std::slice::from_raw_parts(
                        blocks.as_ptr().cast::<u8>(),
                        blocks.len() * std::mem::size_of::<oxide_quant::BlockQ5_K>(),
                    )
                }
            }
            Self::Q4_0 { blocks, .. } => {
                // SAFETY: BlockQ4_0 slice can be safely reinterpreted as byte slice for GPU DMA
                unsafe {
                    std::slice::from_raw_parts(
                        blocks.as_ptr().cast::<u8>(),
                        blocks.len() * std::mem::size_of::<oxide_quant::BlockQ4_0>(),
                    )
                }
            }
            Self::Q5_0 { blocks, .. } => {
                // SAFETY: BlockQ5_0 slice can be safely reinterpreted as byte slice for GPU DMA
                unsafe {
                    std::slice::from_raw_parts(
                        blocks.as_ptr().cast::<u8>(),
                        blocks.len() * std::mem::size_of::<oxide_quant::BlockQ5_0>(),
                    )
                }
            }
            Self::TQ2_0 { blocks, .. } => {
                // SAFETY: BlockTQ2_0 slice can be safely reinterpreted as byte slice for GPU DMA
                unsafe {
                    std::slice::from_raw_parts(
                        blocks.as_ptr().cast::<u8>(),
                        blocks.len() * std::mem::size_of::<oxide_quant::BlockTQ2_0>(),
                    )
                }
            }
            Self::Q4_1 { blocks, .. } => {
                // SAFETY: BlockQ4_1 slice can be safely reinterpreted as byte slice for GPU DMA
                unsafe {
                    std::slice::from_raw_parts(
                        blocks.as_ptr().cast::<u8>(),
                        blocks.len() * std::mem::size_of::<oxide_quant::BlockQ4_1>(),
                    )
                }
            }
            Self::Q5_1 { blocks, .. } => {
                // SAFETY: BlockQ5_1 slice can be safely reinterpreted as byte slice for GPU DMA
                unsafe {
                    std::slice::from_raw_parts(
                        blocks.as_ptr().cast::<u8>(),
                        blocks.len() * std::mem::size_of::<oxide_quant::BlockQ5_1>(),
                    )
                }
            }
            Self::IQ4_NL { blocks, .. } => {
                // SAFETY: BlockIQ4_NL slice can be safely reinterpreted as byte slice for GPU DMA
                unsafe {
                    std::slice::from_raw_parts(
                        blocks.as_ptr().cast::<u8>(),
                        blocks.len() * std::mem::size_of::<oxide_quant::BlockIQ4_NL>(),
                    )
                }
            }
        }
    }

    #[must_use]
    pub fn quant_type(&self) -> u32 {
        match self {
            Self::F32 { .. } => 0,
            Self::Q4_K { .. } => 1,
            Self::Q6_K { .. } => 2,
            Self::Q8_0 { .. } => 3,
            Self::PTQ1_0 { .. } => 4,
            Self::Q3_K { .. } => 5,
            Self::Q2_K { .. } => 6,
            Self::Q5_K { .. } => 7,
            Self::Q4_0 { .. } => 8,
            Self::Q5_0 { .. } => 9,
            Self::TQ2_0 { .. } => 10,
            Self::Q4_1 { .. } => 11,
            Self::Q5_1 { .. } => 12,
            Self::IQ4_NL { .. } => 13,
        }
    }
}

/// Single Transformer Decoder Layer Weights.
#[derive(Debug, Clone)]
pub struct Llama3LayerWeights {
    pub q_proj: QuantizedTensor,         // [num_heads * head_dim, hidden_dim]
    pub k_proj: QuantizedTensor,         // [num_kv_heads * head_dim, hidden_dim]
    pub v_proj: QuantizedTensor,         // [num_kv_heads * head_dim, hidden_dim]
    pub o_proj: QuantizedTensor,         // [hidden_dim, num_heads * head_dim]
    pub gate_proj: QuantizedTensor,      // [intermediate_dim, hidden_dim]
    pub up_proj: QuantizedTensor,        // [intermediate_dim, hidden_dim]
    pub down_proj: QuantizedTensor,      // [hidden_dim, intermediate_dim]
    pub attn_norm: Vec<f32>,             // [hidden_dim]
    pub ffn_norm: Vec<f32>,              // [hidden_dim]
    pub attn_q_norm: Vec<f32>,           // [head_dim] (QK-Norm)
    pub attn_k_norm: Vec<f32>,           // [head_dim] (QK-Norm)
    pub post_attn_norm: Vec<f32>,        // [hidden_dim] (Gemma 2 / Gemma 4 / Nemotron)
    pub post_ffn_norm: Vec<f32>,         // [hidden_dim] (Gemma 2 / Gemma 4 / Nemotron)
    pub q_bias: Vec<f32>, // [num_heads * head_dim] (Qwen2 / Qwen2.5 Attention Q-bias)
    pub k_bias: Vec<f32>, // [num_kv_heads * head_dim] (Qwen2 / Qwen2.5 Attention K-bias)
    pub v_bias: Vec<f32>, // [num_kv_heads * head_dim] (Qwen2 / Qwen2.5 Attention V-bias)
    pub layer_output_scale: Option<f32>, // (Gemma 4 / Nemotron layer scalar multiplier)
    pub inp_gate: Option<QuantizedTensor>, // [256, hidden_dim] (Gemma 4 PLE input gate)
    pub proj: Option<QuantizedTensor>, // [hidden_dim, 256] (Gemma 4 PLE projection)
    pub post_norm: Vec<f32>, // [hidden_dim] (Gemma 4 layer end norm)
    pub shortconv: Option<crate::shortconv::Lfm3ShortConvLayer>,
    pub attn_gate: Option<QuantizedTensor>, // [num_heads, hidden_dim] (LFM3 attention per-head gate)
}

impl Llama3LayerWeights {
    #[must_use]
    pub fn empty() -> Self {
        Self {
            q_proj: QuantizedTensor::empty(),
            k_proj: QuantizedTensor::empty(),
            v_proj: QuantizedTensor::empty(),
            o_proj: QuantizedTensor::empty(),
            gate_proj: QuantizedTensor::empty(),
            up_proj: QuantizedTensor::empty(),
            down_proj: QuantizedTensor::empty(),
            attn_norm: Vec::new(),
            ffn_norm: Vec::new(),
            attn_q_norm: Vec::new(),
            attn_k_norm: Vec::new(),
            post_attn_norm: Vec::new(),
            post_ffn_norm: Vec::new(),
            q_bias: Vec::new(),
            k_bias: Vec::new(),
            v_bias: Vec::new(),
            layer_output_scale: None,
            inp_gate: None,
            proj: None,
            post_norm: Vec::new(),
            shortconv: None,
            attn_gate: None,
        }
    }

    #[must_use]
    pub fn new_synthetic(config: &Llama3Config, layer_idx: usize) -> Self {
        let h = config.hidden_dim;
        let q_dim = config.num_heads * config.head_dim;
        let kv_dim = config.num_kv_heads * config.head_dim;
        let inter = config.intermediate_dim;

        let fill_weight = |size: usize, scale: f32, seed: f32| -> Vec<f32> {
            (0..size)
                .map(|i| ((i as f32 * 0.017 + seed).sin()) * scale)
                .collect()
        };

        let seed = layer_idx as f32 * 0.31;
        Self {
            q_proj: QuantizedTensor::from_f32(
                fill_weight(q_dim * h, 1.0 / (h as f32).sqrt(), seed + 0.1),
                q_dim,
                h,
            ),
            k_proj: QuantizedTensor::from_f32(
                fill_weight(kv_dim * h, 1.0 / (h as f32).sqrt(), seed + 0.2),
                kv_dim,
                h,
            ),
            v_proj: QuantizedTensor::from_f32(
                fill_weight(kv_dim * h, 1.0 / (h as f32).sqrt(), seed + 0.3),
                kv_dim,
                h,
            ),
            o_proj: QuantizedTensor::from_f32(
                fill_weight(h * q_dim, 1.0 / (q_dim as f32).sqrt(), seed + 0.4),
                h,
                q_dim,
            ),
            gate_proj: QuantizedTensor::from_f32(
                fill_weight(inter * h, 1.0 / (h as f32).sqrt(), seed + 0.5),
                inter,
                h,
            ),
            up_proj: QuantizedTensor::from_f32(
                fill_weight(inter * h, 1.0 / (h as f32).sqrt(), seed + 0.6),
                inter,
                h,
            ),
            down_proj: QuantizedTensor::from_f32(
                fill_weight(h * inter, 1.0 / (inter as f32).sqrt(), seed + 0.7),
                h,
                inter,
            ),
            attn_norm: vec![1.0; h],
            ffn_norm: vec![1.0; h],
            attn_q_norm: Vec::new(),
            attn_k_norm: Vec::new(),
            post_attn_norm: Vec::new(),
            post_ffn_norm: Vec::new(),
            q_bias: Vec::new(),
            k_bias: Vec::new(),
            v_bias: Vec::new(),
            layer_output_scale: None,
            inp_gate: None,
            proj: None,
            post_norm: Vec::new(),
            shortconv: None,
            attn_gate: None,
        }
    }
}

/// Fully Executable LLaMA 3.1 Model with GQA, RoPE, SwiGLU, and FlashAttention.
#[derive(Debug, Clone)]
pub struct Llama3Model {
    pub config: Llama3Config,
    pub rope: RopeScalingEngine,
    pub rope_swa: Option<RopeScalingEngine>,
    pub flash_attn: FlashAttentionEngine,
    pub token_embedding: Vec<f32>, // [vocab_size, hidden_dim]
    pub token_embd_tensor: Option<QuantizedTensor>,
    pub per_layer_token_embd: Option<QuantizedTensor>, // [35 * 256, vocab_size] (Gemma 4 PLE)
    pub layers: Vec<Llama3LayerWeights>,
    pub output_norm: Vec<f32>,    // [hidden_dim]
    pub lm_head: QuantizedTensor, // [vocab_size, hidden_dim]
    pub mmap_handle: Option<std::sync::Arc<memmap2::Mmap>>,
}

impl Llama3Model {
    #[must_use]
    pub fn new(config: Llama3Config) -> Self {
        let scaling = if config.is_gemma || config.is_qwen {
            RopeScalingType::Default
        } else {
            RopeScalingType::Llama3 {
                factor: 8.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position: 8192,
            }
        };
        let rope_dim = config.head_dim_full.unwrap_or(config.head_dim);
        let rope_config = RopeConfig {
            head_dim: rope_dim,
            base_theta: config.rope_theta_f32(),
            scaling,
            max_position_embeddings: config.max_seq_len,
        };
        let rope = RopeScalingEngine::new(rope_config);
        let rope_swa = if let Some(swa_theta_bits) = config.rope_theta_swa {
            let swa_theta = f32::from_bits(swa_theta_bits);
            let rope_swa_cfg = RopeConfig {
                head_dim: config.head_dim,
                base_theta: swa_theta,
                scaling: RopeScalingType::Default,
                max_position_embeddings: config.max_seq_len,
            };
            Some(RopeScalingEngine::new(rope_swa_cfg))
        } else {
            None
        };
        let flash_attn_cfg =
            FlashAttentionConfig::new(config.num_heads, config.num_kv_heads, config.head_dim, true);
        let flash_attn = FlashAttentionEngine::new(flash_attn_cfg);

        let h = config.hidden_dim;
        let v = config.vocab_size;

        let token_embedding: Vec<f32> = (0..v * h)
            .map(|i| ((i as f32 * 0.013).cos()) * (1.0 / (h as f32).sqrt()))
            .collect();
        let output_norm = vec![1.0; h];
        let lm_head_data: Vec<f32> = (0..v * h)
            .map(|i| ((i as f32 * 0.019).sin()) * (1.0 / (h as f32).sqrt()))
            .collect();
        let lm_head = QuantizedTensor::from_f32(lm_head_data, v, h);

        let layers = (0..config.num_layers)
            .map(|l| Llama3LayerWeights::new_synthetic(&config, l))
            .collect();

        Self {
            config,
            rope,
            rope_swa,
            flash_attn,
            token_embedding,
            token_embd_tensor: None,
            per_layer_token_embd: None,
            layers,
            output_norm,
            lm_head,
            mmap_handle: None,
        }
    }

    /// Construct an unpopulated model with pre-allocated layer slots without synthetic tensor allocation.
    #[must_use]
    pub fn new_empty(config: Llama3Config) -> Self {
        let scaling = if config.is_gemma || config.is_qwen {
            RopeScalingType::Default
        } else {
            RopeScalingType::Llama3 {
                factor: 8.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position: 8192,
            }
        };
        let rope_dim = config.head_dim_full.unwrap_or(config.head_dim);
        let rope_config = RopeConfig {
            head_dim: rope_dim,
            base_theta: config.rope_theta_f32(),
            scaling,
            max_position_embeddings: config.max_seq_len,
        };
        let rope = RopeScalingEngine::new(rope_config);
        let rope_swa = if let Some(swa_theta_bits) = config.rope_theta_swa {
            let swa_theta = f32::from_bits(swa_theta_bits);
            let rope_swa_cfg = RopeConfig {
                head_dim: config.head_dim,
                base_theta: swa_theta,
                scaling: RopeScalingType::Default,
                max_position_embeddings: config.max_seq_len,
            };
            Some(RopeScalingEngine::new(rope_swa_cfg))
        } else {
            None
        };
        let flash_attn_cfg =
            FlashAttentionConfig::new(config.num_heads, config.num_kv_heads, config.head_dim, true);
        let flash_attn = FlashAttentionEngine::new(flash_attn_cfg);

        let layers = (0..config.num_layers)
            .map(|_| Llama3LayerWeights::empty())
            .collect();

        Self {
            config,
            rope,
            rope_swa,
            flash_attn,
            token_embedding: Vec::new(),
            token_embd_tensor: None,
            per_layer_token_embd: None,
            layers,
            output_norm: Vec::new(),
            lm_head: QuantizedTensor::empty(),
            mmap_handle: None,
        }
    }

    /// Loads tensor weights from SafeTensors binary slice.
    pub fn load_from_safetensors(
        &mut self,
        header: &SafeTensorsHeader,
        data_slice: &[u8],
    ) -> Result<()> {
        if let Some(info) = header.tensors.get("model.embed_tokens.weight") {
            let start = info.data_offsets.0 as usize;
            let end = info.data_offsets.1 as usize;
            if end <= data_slice.len() {
                let byte_slice = &data_slice[start..end];
                if byte_slice.len().is_multiple_of(4) {
                    let floats: &[f32] = bytemuck::cast_slice(byte_slice);
                    let count = floats.len().min(self.token_embedding.len());
                    self.token_embedding[..count].copy_from_slice(&floats[..count]);
                }
            }
        }
        Ok(())
    }

    /// Helper to extract and dequantize a tensor from GGUF binary slice into a target f32 buffer.
    pub fn extract_gguf_tensor_to_buffer(
        gguf: &GgufFile,
        tensor_name: &str,
        data_slice: &[u8],
        target: &mut [f32],
    ) {
        if let Some(info) = gguf.tensors.get(tensor_name) {
            let offset = gguf.tensor_data_offset + info.offset as usize;
            if offset >= data_slice.len() {
                return;
            }
            let avail = &data_slice[offset..];
            match info.quant_type {
                crate::formats::GgufQuantType::F32 => {
                    let expected_bytes = target.len() * 4;
                    if avail.len() >= expected_bytes {
                        let floats: &[f32] = bytemuck::cast_slice(&avail[..expected_bytes]);
                        target.copy_from_slice(floats);
                    }
                }
                crate::formats::GgufQuantType::F16 => {
                    use rayon::prelude::*;
                    let count = target.len().min(avail.len() / 2);
                    target[..count].par_chunks_mut(1024).enumerate().for_each(
                        |(chunk_idx, chunk)| {
                            let base_idx = chunk_idx * 1024;
                            for (j, val) in chunk.iter_mut().enumerate() {
                                let i = base_idx + j;
                                let raw = u16::from_le_bytes([avail[i * 2], avail[i * 2 + 1]]);
                                *val = oxide_quant::f16(raw).to_f32();
                            }
                        },
                    );
                }
                crate::formats::GgufQuantType::Q8_0 => {
                    use rayon::prelude::*;
                    let block_size = 34; // 2 bytes f16 scale + 32 bytes int8
                    let num_blocks = (target.len() / 32).min(avail.len() / block_size);
                    target[..num_blocks * 32]
                        .par_chunks_mut(32 * 64)
                        .enumerate()
                        .for_each(|(c_idx, c_slice)| {
                            let base_b = c_idx * 64;
                            let n_b = c_slice.len() / 32;
                            for b in 0..n_b {
                                let b_idx = base_b + b;
                                let block_raw =
                                    &avail[b_idx * block_size..(b_idx + 1) * block_size];
                                let scale_raw = u16::from_le_bytes([block_raw[0], block_raw[1]]);
                                let scale = oxide_quant::f16(scale_raw).to_f32();
                                let start = b * 32;
                                for i in 0..32 {
                                    let q = block_raw[2 + i] as i8;
                                    c_slice[start + i] = (q as f32) * scale;
                                }
                            }
                        });
                }
                crate::formats::GgufQuantType::Q4_0 => {
                    use rayon::prelude::*;
                    let block_size = 18; // 2 bytes f16 scale + 16 bytes nibbles
                    let num_blocks = (target.len() / 32).min(avail.len() / block_size);
                    target[..num_blocks * 32]
                        .par_chunks_mut(32 * 64)
                        .enumerate()
                        .for_each(|(c_idx, c_slice)| {
                            let base_b = c_idx * 64;
                            let n_b = c_slice.len() / 32;
                            for b in 0..n_b {
                                let b_idx = base_b + b;
                                let block_raw =
                                    &avail[b_idx * block_size..(b_idx + 1) * block_size];
                                let scale_raw = u16::from_le_bytes([block_raw[0], block_raw[1]]);
                                let scale = oxide_quant::f16(scale_raw).to_f32();
                                let start = b * 32;
                                for i in 0..16 {
                                    let byte = block_raw[2 + i];
                                    let q0 = (byte & 0x0F) as i8 - 8;
                                    let q1 = ((byte >> 4) & 0x0F) as i8 - 8;
                                    c_slice[start + i] = (q0 as f32) * scale;
                                    c_slice[start + i + 16] = (q1 as f32) * scale;
                                }
                            }
                        });
                }
                crate::formats::GgufQuantType::Q4_K_M => {
                    use rayon::prelude::*;
                    let block_size = 144; // 2+2+12+128 = 144 bytes per 256 weights
                    let num_blocks = (target.len() / 256).min(avail.len() / block_size);
                    target[..num_blocks * 256]
                        .par_chunks_mut(256 * 16)
                        .enumerate()
                        .for_each(|(c_idx, c_slice)| {
                            let base_b = c_idx * 16;
                            let n_b = c_slice.len() / 256;
                            for b in 0..n_b {
                                let b_idx = base_b + b;
                                let block_raw =
                                    &avail[b_idx * block_size..(b_idx + 1) * block_size];
                                let d_raw = u16::from_le_bytes([block_raw[0], block_raw[1]]);
                                let dmin_raw = u16::from_le_bytes([block_raw[2], block_raw[3]]);
                                let mut scales = [0u8; 12];
                                scales.copy_from_slice(&block_raw[4..16]);
                                let mut qs = [0u8; 128];
                                qs.copy_from_slice(&block_raw[16..144]);
                                let blk = oxide_quant::BlockQ4_K {
                                    d: oxide_quant::f16(d_raw),
                                    dmin: oxide_quant::f16(dmin_raw),
                                    scales,
                                    qs,
                                };
                                let start = b * 256;
                                let mut out_arr = [0.0f32; 256];
                                blk.dequantize(&mut out_arr);
                                c_slice[start..start + 256].copy_from_slice(&out_arr);
                            }
                        });
                }
                crate::formats::GgufQuantType::Q6_K => {
                    use rayon::prelude::*;
                    let block_size = 210;
                    let num_blocks = (target.len() / 256).min(avail.len() / block_size);
                    target[..num_blocks * 256]
                        .par_chunks_mut(256 * 16)
                        .enumerate()
                        .for_each(|(c_idx, c_slice)| {
                            let base_b = c_idx * 16;
                            let n_b = c_slice.len() / 256;
                            for b in 0..n_b {
                                let b_idx = base_b + b;
                                let block_raw =
                                    &avail[b_idx * block_size..(b_idx + 1) * block_size];
                                let mut ql = [0u8; 128];
                                ql.copy_from_slice(&block_raw[0..128]);
                                let mut qh = [0u8; 64];
                                qh.copy_from_slice(&block_raw[128..192]);
                                let mut scales = [0i8; 16];
                                for i in 0..16 {
                                    scales[i] = block_raw[192 + i] as i8;
                                }
                                let d_raw = u16::from_le_bytes([block_raw[208], block_raw[209]]);
                                let blk = oxide_quant::BlockQ6_K {
                                    ql,
                                    qh,
                                    scales,
                                    d: oxide_quant::f16(d_raw),
                                };
                                let start = b * 256;
                                let mut out_arr = [0.0f32; 256];
                                blk.dequantize(&mut out_arr);
                                c_slice[start..start + 256].copy_from_slice(&out_arr);
                            }
                        });
                }
                crate::formats::GgufQuantType::Q5_0 => {
                    use rayon::prelude::*;
                    let block_size = 22; // 2 bytes f16 scale + 4 bytes qh + 16 bytes qs
                    let num_blocks = (target.len() / 32).min(avail.len() / block_size);
                    target[..num_blocks * 32]
                        .par_chunks_mut(32 * 64)
                        .enumerate()
                        .for_each(|(c_idx, c_slice)| {
                            let base_b = c_idx * 64;
                            let n_b = c_slice.len() / 32;
                            for b in 0..n_b {
                                let b_idx = base_b + b;
                                let block_raw =
                                    &avail[b_idx * block_size..(b_idx + 1) * block_size];
                                let d_raw = u16::from_le_bytes([block_raw[0], block_raw[1]]);
                                let d = oxide_quant::f16(d_raw).to_f32();
                                let qh = u32::from_le_bytes([
                                    block_raw[2],
                                    block_raw[3],
                                    block_raw[4],
                                    block_raw[5],
                                ]);
                                let start = b * 32;
                                for i in 0..16 {
                                    let byte = block_raw[6 + i];
                                    let h0 = ((qh >> i) & 1) as i8;
                                    let h1 = ((qh >> (i + 16)) & 1) as i8;
                                    let q0 = (((byte & 0x0F) as i8) | (h0 << 4)) - 16;
                                    let q1 = ((((byte >> 4) & 0x0F) as i8) | (h1 << 4)) - 16;
                                    c_slice[start + i] = (q0 as f32) * d;
                                    c_slice[start + i + 16] = (q1 as f32) * d;
                                }
                            }
                        });
                }
                crate::formats::GgufQuantType::Q5_K_M => {
                    use rayon::prelude::*;
                    let block_size = 176; // BlockQ5_K: 2 + 2 + 12 + 32 + 128 = 176 bytes per 256 weights
                    let num_blocks = (target.len() / 256).min(avail.len() / block_size);
                    target[..num_blocks * 256]
                        .par_chunks_mut(256 * 16)
                        .enumerate()
                        .for_each(|(c_idx, c_slice)| {
                            let base_b = c_idx * 16;
                            let n_b = c_slice.len() / 256;
                            for b in 0..n_b {
                                let b_idx = base_b + b;
                                let block_raw =
                                    &avail[b_idx * block_size..(b_idx + 1) * block_size];
                                let d_raw = u16::from_le_bytes([block_raw[0], block_raw[1]]);
                                let dmin_raw = u16::from_le_bytes([block_raw[2], block_raw[3]]);
                                let mut scales = [0u8; 12];
                                scales.copy_from_slice(&block_raw[4..16]);
                                let mut qh = [0u8; 32];
                                qh.copy_from_slice(&block_raw[16..48]);
                                let mut qs = [0u8; 128];
                                qs.copy_from_slice(&block_raw[48..176]);
                                let blk = oxide_quant::BlockQ5_K {
                                    d: oxide_quant::f16(d_raw),
                                    dmin: oxide_quant::f16(dmin_raw),
                                    scales,
                                    qh,
                                    qs,
                                };
                                let start = b * 256;
                                let mut out_arr = [0.0f32; 256];
                                blk.dequantize(&mut out_arr);
                                c_slice[start..start + 256].copy_from_slice(&out_arr);
                            }
                        });
                }
                crate::formats::GgufQuantType::Q4_1 => {
                    use rayon::prelude::*;
                    let block_size = 20; // 2 scale + 2 min + 16 qs
                    let num_blocks = (target.len() / 32).min(avail.len() / block_size);
                    target[..num_blocks * 32]
                        .par_chunks_mut(32 * 64)
                        .enumerate()
                        .for_each(|(c_idx, c_slice)| {
                            let base_b = c_idx * 64;
                            let n_b = c_slice.len() / 32;
                            for b in 0..n_b {
                                let b_idx = base_b + b;
                                let block_raw =
                                    &avail[b_idx * block_size..(b_idx + 1) * block_size];
                                let d = oxide_quant::f16(u16::from_le_bytes([
                                    block_raw[0],
                                    block_raw[1],
                                ]))
                                .to_f32();
                                let m = oxide_quant::f16(u16::from_le_bytes([
                                    block_raw[2],
                                    block_raw[3],
                                ]))
                                .to_f32();
                                let start = b * 32;
                                for i in 0..16 {
                                    let byte = block_raw[4 + i];
                                    let q0 = byte & 0x0F;
                                    let q1 = (byte >> 4) & 0x0F;
                                    c_slice[start + i] = (q0 as f32) * d + m;
                                    c_slice[start + i + 16] = (q1 as f32) * d + m;
                                }
                            }
                        });
                }
                crate::formats::GgufQuantType::Q5_1 => {
                    use rayon::prelude::*;
                    let block_size = 24; // 2 scale + 2 min + 4 qh + 16 qs
                    let num_blocks = (target.len() / 32).min(avail.len() / block_size);
                    target[..num_blocks * 32]
                        .par_chunks_mut(32 * 64)
                        .enumerate()
                        .for_each(|(c_idx, c_slice)| {
                            let base_b = c_idx * 64;
                            let n_b = c_slice.len() / 32;
                            for b in 0..n_b {
                                let b_idx = base_b + b;
                                let block_raw =
                                    &avail[b_idx * block_size..(b_idx + 1) * block_size];
                                let d = oxide_quant::f16(u16::from_le_bytes([
                                    block_raw[0],
                                    block_raw[1],
                                ]))
                                .to_f32();
                                let m = oxide_quant::f16(u16::from_le_bytes([
                                    block_raw[2],
                                    block_raw[3],
                                ]))
                                .to_f32();
                                let qh = &block_raw[4..8];
                                let qs = &block_raw[8..24];
                                let start = b * 32;
                                for i in 0..16 {
                                    let byte = qs[i];
                                    let h0 = (qh[i / 8] >> (i % 8)) & 1;
                                    let h1 = (qh[(i + 16) / 8] >> ((i + 16) % 8)) & 1;
                                    let q0 = (byte & 0x0F) | (h0 << 4);
                                    let q1 = ((byte >> 4) & 0x0F) | (h1 << 4);
                                    c_slice[start + i] = (q0 as f32) * d + m;
                                    c_slice[start + i + 16] = (q1 as f32) * d + m;
                                }
                            }
                        });
                }
                crate::formats::GgufQuantType::IQ4_NL => {
                    use rayon::prelude::*;
                    let block_size = 18; // 2 scale + 16 qs
                    let num_blocks = (target.len() / 32).min(avail.len() / block_size);
                    target[..num_blocks * 32]
                        .par_chunks_mut(32 * 64)
                        .enumerate()
                        .for_each(|(c_idx, c_slice)| {
                            let base_b = c_idx * 64;
                            let n_b = c_slice.len() / 32;
                            for b in 0..n_b {
                                let b_idx = base_b + b;
                                let block_raw =
                                    &avail[b_idx * block_size..(b_idx + 1) * block_size];
                                let d = oxide_quant::f16(u16::from_le_bytes([
                                    block_raw[0],
                                    block_raw[1],
                                ]))
                                .to_f32();
                                let start = b * 32;
                                for i in 0..16 {
                                    let byte = block_raw[2 + i];
                                    let q0 = (byte & 0x0F) as usize;
                                    let q1 = ((byte >> 4) & 0x0F) as usize;
                                    c_slice[start + i] = d * oxide_quant::KVALUES_IQ4NL[q0];
                                    c_slice[start + i + 16] = d * oxide_quant::KVALUES_IQ4NL[q1];
                                }
                            }
                        });
                }
                _ => {}
            }
        }
    }

    /// Helper to extract a tensor directly into a `QuantizedTensor` with zero-copy mmap slicing.
    pub fn extract_gguf_tensor(
        gguf: &GgufFile,
        tensor_name: &str,
        data_slice: &'static [u8],
        default_m: usize,
        default_n: usize,
    ) -> Option<QuantizedTensor> {
        let info = gguf.tensors.get(tensor_name)?;
        let offset = gguf.tensor_data_offset + info.offset as usize;
        if offset >= data_slice.len() {
            return None;
        }
        let avail = &data_slice[offset..];

        // Read real tensor dimensions from GGUF metadata table
        let (m, n) = if info.dimensions.len() >= 2 {
            // In GGML/GGUF dimension layout: dimensions[0] is columns (n), dimensions[1] is rows (m)
            (info.dimensions[1] as usize, info.dimensions[0] as usize)
        } else if info.dimensions.len() == 1 {
            (info.dimensions[0] as usize, 1)
        } else {
            (default_m, default_n)
        };

        match info.quant_type {
            crate::formats::GgufQuantType::Q4_K_M => {
                let block_size = 144; // 2+2+12+128 = 144 bytes per 256 weights
                let num_blocks = (m * n) / 256;
                let needed_bytes = num_blocks * block_size;
                if avail.len() >= needed_bytes {
                    let ptr = avail.as_ptr();
                    if (ptr as usize).is_multiple_of(std::mem::align_of::<oxide_quant::BlockQ4_K>())
                    {
                        // SAFETY: Valid pointer with verified alignment, length, and block size
                        let blocks = unsafe {
                            std::slice::from_raw_parts(
                                ptr.cast::<oxide_quant::BlockQ4_K>(),
                                num_blocks,
                            )
                        };
                        Some(QuantizedTensor::from_q4_k_slice(blocks, m, n))
                    } else {
                        let mut blocks = Vec::with_capacity(num_blocks);
                        for b_idx in 0..num_blocks {
                            let block_raw = &avail[b_idx * block_size..(b_idx + 1) * block_size];
                            let d_raw = u16::from_le_bytes([block_raw[0], block_raw[1]]);
                            let dmin_raw = u16::from_le_bytes([block_raw[2], block_raw[3]]);
                            let mut scales = [0u8; 12];
                            scales.copy_from_slice(&block_raw[4..16]);
                            let mut qs = [0u8; 128];
                            qs.copy_from_slice(&block_raw[16..144]);
                            blocks.push(oxide_quant::BlockQ4_K {
                                d: oxide_quant::f16(d_raw),
                                dmin: oxide_quant::f16(dmin_raw),
                                scales,
                                qs,
                            });
                        }
                        Some(QuantizedTensor::Q4_K {
                            blocks: std::borrow::Cow::Owned(blocks),
                            m,
                            n,
                        })
                    }
                } else {
                    None
                }
            }
            crate::formats::GgufQuantType::Q6_K => {
                let block_size = 210; // 128 + 64 + 16 + 2
                let num_blocks = (m * n) / 256;
                let needed_bytes = num_blocks * block_size;
                if avail.len() >= needed_bytes {
                    let ptr = avail.as_ptr();
                    if (ptr as usize).is_multiple_of(std::mem::align_of::<oxide_quant::BlockQ6_K>())
                    {
                        // SAFETY: Valid pointer with verified alignment, length, and block size
                        let blocks = unsafe {
                            std::slice::from_raw_parts(
                                ptr.cast::<oxide_quant::BlockQ6_K>(),
                                num_blocks,
                            )
                        };
                        Some(QuantizedTensor::from_q6_k_slice(blocks, m, n))
                    } else {
                        let mut blocks = Vec::with_capacity(num_blocks);
                        for b_idx in 0..num_blocks {
                            let block_raw = &avail[b_idx * block_size..(b_idx + 1) * block_size];
                            let mut ql = [0u8; 128];
                            ql.copy_from_slice(&block_raw[0..128]);
                            let mut qh = [0u8; 64];
                            qh.copy_from_slice(&block_raw[128..192]);
                            let mut scales = [0i8; 16];
                            for i in 0..16 {
                                scales[i] = block_raw[192 + i] as i8;
                            }
                            let d_raw = u16::from_le_bytes([block_raw[208], block_raw[209]]);
                            blocks.push(oxide_quant::BlockQ6_K {
                                ql,
                                qh,
                                scales,
                                d: oxide_quant::f16(d_raw),
                            });
                        }
                        Some(QuantizedTensor::Q6_K {
                            blocks: std::borrow::Cow::Owned(blocks),
                            m,
                            n,
                        })
                    }
                } else {
                    None
                }
            }
            crate::formats::GgufQuantType::Q8_0 => {
                let block_size = 34; // 2 + 32
                let num_blocks = (m * n) / 32;
                let needed_bytes = num_blocks * block_size;
                if avail.len() >= needed_bytes {
                    let ptr = avail.as_ptr();
                    if (ptr as usize).is_multiple_of(std::mem::align_of::<oxide_quant::BlockQ8_0>())
                    {
                        // SAFETY: Valid pointer with verified alignment, length, and block size
                        let blocks = unsafe {
                            std::slice::from_raw_parts(
                                ptr.cast::<oxide_quant::BlockQ8_0>(),
                                num_blocks,
                            )
                        };
                        Some(QuantizedTensor::from_q8_0_slice(blocks, m, n))
                    } else {
                        let mut blocks = Vec::with_capacity(num_blocks);
                        for b_idx in 0..num_blocks {
                            let block_raw = &avail[b_idx * block_size..(b_idx + 1) * block_size];
                            let scale_raw = u16::from_le_bytes([block_raw[0], block_raw[1]]);
                            let mut qs = [0i8; 32];
                            for i in 0..32 {
                                qs[i] = block_raw[2 + i] as i8;
                            }
                            blocks.push(oxide_quant::BlockQ8_0 {
                                scale: oxide_quant::f16(scale_raw),
                                qs,
                            });
                        }
                        Some(QuantizedTensor::Q8_0 {
                            blocks: std::borrow::Cow::Owned(blocks),
                            m,
                            n,
                        })
                    }
                } else {
                    None
                }
            }
            crate::formats::GgufQuantType::PTQ1_0 => {
                let block_size = 28; // 24 (qs) + 2 (qh) + 2 (d) = 28 bytes per 128 weights
                let num_blocks = (m * n) / 128;
                let needed_bytes = num_blocks * block_size;
                if avail.len() >= needed_bytes {
                    let ptr = avail.as_ptr();
                    if (ptr as usize)
                        .is_multiple_of(std::mem::align_of::<oxide_quant::BlockPTQ1_0>())
                    {
                        // SAFETY: Valid pointer with verified alignment, length, and block size
                        let blocks = unsafe {
                            std::slice::from_raw_parts(
                                ptr.cast::<oxide_quant::BlockPTQ1_0>(),
                                num_blocks,
                            )
                        };
                        Some(QuantizedTensor::from_ptq1_0_slice(blocks, m, n))
                    } else {
                        let mut blocks = Vec::with_capacity(num_blocks);
                        for b_idx in 0..num_blocks {
                            let block_raw = &avail[b_idx * block_size..(b_idx + 1) * block_size];
                            let mut qs = [0u8; 24];
                            qs.copy_from_slice(&block_raw[0..24]);
                            let mut qh = [0u8; 2];
                            qh.copy_from_slice(&block_raw[24..26]);
                            let d_raw = u16::from_le_bytes([block_raw[26], block_raw[27]]);
                            blocks.push(oxide_quant::BlockPTQ1_0 {
                                qs,
                                qh,
                                d: oxide_quant::f16(d_raw),
                            });
                        }
                        Some(QuantizedTensor::PTQ1_0 {
                            blocks: std::borrow::Cow::Owned(blocks),
                            m,
                            n,
                        })
                    }
                } else {
                    None
                }
            }
            crate::formats::GgufQuantType::Q3_K => {
                let block_size = 110; // 32 (hmask) + 64 (qs) + 12 (scales) + 2 (d) = 110 bytes
                let num_blocks = (m * n) / 256;
                let needed_bytes = num_blocks * block_size;
                if avail.len() >= needed_bytes {
                    let ptr = avail.as_ptr();
                    if (ptr as usize).is_multiple_of(std::mem::align_of::<oxide_quant::BlockQ3_K>())
                    {
                        // SAFETY: Valid pointer with verified alignment, length, and block size
                        let blocks = unsafe {
                            std::slice::from_raw_parts(
                                ptr.cast::<oxide_quant::BlockQ3_K>(),
                                num_blocks,
                            )
                        };
                        Some(QuantizedTensor::from_q3_k_slice(blocks, m, n))
                    } else {
                        let mut blocks = Vec::with_capacity(num_blocks);
                        for b_idx in 0..num_blocks {
                            let block_raw = &avail[b_idx * block_size..(b_idx + 1) * block_size];
                            let mut hmask = [0u8; 32];
                            hmask.copy_from_slice(&block_raw[0..32]);
                            let mut qs = [0u8; 64];
                            qs.copy_from_slice(&block_raw[32..96]);
                            let mut scales = [0u8; 12];
                            scales.copy_from_slice(&block_raw[96..108]);
                            let d_raw = u16::from_le_bytes([block_raw[108], block_raw[109]]);
                            blocks.push(oxide_quant::BlockQ3_K {
                                hmask,
                                qs,
                                scales,
                                d: oxide_quant::f16(d_raw),
                            });
                        }
                        Some(QuantizedTensor::Q3_K {
                            blocks: std::borrow::Cow::Owned(blocks),
                            m,
                            n,
                        })
                    }
                } else {
                    None
                }
            }
            crate::formats::GgufQuantType::Q2_K => {
                let block_size = 84; // 16 (scales) + 64 (qs) + 2 (d) + 2 (dmin) = 84 bytes
                let num_blocks = (m * n) / 256;
                let needed_bytes = num_blocks * block_size;
                if avail.len() >= needed_bytes {
                    let ptr = avail.as_ptr();
                    if (ptr as usize).is_multiple_of(std::mem::align_of::<oxide_quant::BlockQ2_K>())
                    {
                        // SAFETY: Valid pointer with verified alignment, length, and block size
                        let blocks = unsafe {
                            std::slice::from_raw_parts(
                                ptr.cast::<oxide_quant::BlockQ2_K>(),
                                num_blocks,
                            )
                        };
                        Some(QuantizedTensor::from_q2_k_slice(blocks, m, n))
                    } else {
                        let mut blocks = Vec::with_capacity(num_blocks);
                        for b_idx in 0..num_blocks {
                            let block_raw = &avail[b_idx * block_size..(b_idx + 1) * block_size];
                            let mut scales = [0u8; 16];
                            scales.copy_from_slice(&block_raw[0..16]);
                            let mut qs = [0u8; 64];
                            qs.copy_from_slice(&block_raw[16..80]);
                            let d_raw = u16::from_le_bytes([block_raw[80], block_raw[81]]);
                            let dmin_raw = u16::from_le_bytes([block_raw[82], block_raw[83]]);
                            blocks.push(oxide_quant::BlockQ2_K {
                                scales,
                                qs,
                                d: oxide_quant::f16(d_raw),
                                dmin: oxide_quant::f16(dmin_raw),
                            });
                        }
                        Some(QuantizedTensor::Q2_K {
                            blocks: std::borrow::Cow::Owned(blocks),
                            m,
                            n,
                        })
                    }
                } else {
                    None
                }
            }
            crate::formats::GgufQuantType::Q5_K_M => {
                let block_size = 176; // 2 (d) + 2 (dmin) + 12 (scales) + 32 (qh) + 128 (qs) = 176 bytes
                let num_blocks = (m * n) / 256;
                let needed_bytes = num_blocks * block_size;
                if avail.len() >= needed_bytes {
                    let ptr = avail.as_ptr();
                    if (ptr as usize).is_multiple_of(std::mem::align_of::<oxide_quant::BlockQ5_K>())
                    {
                        // SAFETY: Valid pointer with verified alignment, length, and block size
                        let blocks = unsafe {
                            std::slice::from_raw_parts(
                                ptr.cast::<oxide_quant::BlockQ5_K>(),
                                num_blocks,
                            )
                        };
                        Some(QuantizedTensor::from_q5_k_slice(blocks, m, n))
                    } else {
                        let mut blocks = Vec::with_capacity(num_blocks);
                        for b_idx in 0..num_blocks {
                            let block_raw = &avail[b_idx * block_size..(b_idx + 1) * block_size];
                            let d_raw = u16::from_le_bytes([block_raw[0], block_raw[1]]);
                            let dmin_raw = u16::from_le_bytes([block_raw[2], block_raw[3]]);
                            let mut scales = [0u8; 12];
                            scales.copy_from_slice(&block_raw[4..16]);
                            let mut qh = [0u8; 32];
                            qh.copy_from_slice(&block_raw[16..48]);
                            let mut qs = [0u8; 128];
                            qs.copy_from_slice(&block_raw[48..176]);
                            blocks.push(oxide_quant::BlockQ5_K {
                                d: oxide_quant::f16(d_raw),
                                dmin: oxide_quant::f16(dmin_raw),
                                scales,
                                qh,
                                qs,
                            });
                        }
                        Some(QuantizedTensor::Q5_K {
                            blocks: std::borrow::Cow::Owned(blocks),
                            m,
                            n,
                        })
                    }
                } else {
                    None
                }
            }
            crate::formats::GgufQuantType::Q4_0 => {
                let block_size = 18; // 2 (scale) + 16 (qs) = 18 bytes per 32 weights
                let num_blocks = (m * n) / 32;
                let needed_bytes = num_blocks * block_size;
                if avail.len() >= needed_bytes {
                    let ptr = avail.as_ptr();
                    if (ptr as usize).is_multiple_of(std::mem::align_of::<oxide_quant::BlockQ4_0>())
                    {
                        // SAFETY: Valid pointer with verified alignment, length, and block size
                        let blocks = unsafe {
                            std::slice::from_raw_parts(
                                ptr.cast::<oxide_quant::BlockQ4_0>(),
                                num_blocks,
                            )
                        };
                        Some(QuantizedTensor::from_q4_0_slice(blocks, m, n))
                    } else {
                        let mut blocks = Vec::with_capacity(num_blocks);
                        for b_idx in 0..num_blocks {
                            let block_raw = &avail[b_idx * block_size..(b_idx + 1) * block_size];
                            let scale_raw = u16::from_le_bytes([block_raw[0], block_raw[1]]);
                            let mut qs = [0u8; 16];
                            qs.copy_from_slice(&block_raw[2..18]);
                            blocks.push(oxide_quant::BlockQ4_0 {
                                scale: oxide_quant::f16(scale_raw),
                                qs,
                            });
                        }
                        Some(QuantizedTensor::Q4_0 {
                            blocks: std::borrow::Cow::Owned(blocks),
                            m,
                            n,
                        })
                    }
                } else {
                    None
                }
            }
            crate::formats::GgufQuantType::Q5_0 => {
                let block_size = 22; // 2 (scale) + 4 (qh) + 16 (qs) = 22 bytes per 32 weights
                let num_blocks = (m * n) / 32;
                let needed_bytes = num_blocks * block_size;
                if avail.len() >= needed_bytes {
                    let ptr = avail.as_ptr();
                    if (ptr as usize).is_multiple_of(std::mem::align_of::<oxide_quant::BlockQ5_0>())
                    {
                        // SAFETY: Valid pointer with verified alignment, length, and block size
                        let blocks = unsafe {
                            std::slice::from_raw_parts(
                                ptr.cast::<oxide_quant::BlockQ5_0>(),
                                num_blocks,
                            )
                        };
                        Some(QuantizedTensor::from_q5_0_slice(blocks, m, n))
                    } else {
                        let mut blocks = Vec::with_capacity(num_blocks);
                        for b_idx in 0..num_blocks {
                            let block_raw = &avail[b_idx * block_size..(b_idx + 1) * block_size];
                            let scale_raw = u16::from_le_bytes([block_raw[0], block_raw[1]]);
                            let mut qh = [0u8; 4];
                            qh.copy_from_slice(&block_raw[2..6]);
                            let mut qs = [0u8; 16];
                            qs.copy_from_slice(&block_raw[6..22]);
                            blocks.push(oxide_quant::BlockQ5_0 {
                                scale: oxide_quant::f16(scale_raw),
                                qh,
                                qs,
                            });
                        }
                        Some(QuantizedTensor::Q5_0 {
                            blocks: std::borrow::Cow::Owned(blocks),
                            m,
                            n,
                        })
                    }
                } else {
                    None
                }
            }
            crate::formats::GgufQuantType::TQ2_0 => {
                let block_size = 66; // 2 (d) + 64 (qs) = 66 bytes per 256 weights
                let num_blocks = (m * n) / 256;
                let needed_bytes = num_blocks * block_size;
                if avail.len() >= needed_bytes {
                    let ptr = avail.as_ptr();
                    if (ptr as usize)
                        .is_multiple_of(std::mem::align_of::<oxide_quant::BlockTQ2_0>())
                    {
                        // SAFETY: Valid pointer with verified alignment, length, and block size
                        let blocks = unsafe {
                            std::slice::from_raw_parts(
                                ptr.cast::<oxide_quant::BlockTQ2_0>(),
                                num_blocks,
                            )
                        };
                        Some(QuantizedTensor::from_tq2_0_slice(blocks, m, n))
                    } else {
                        let mut blocks = Vec::with_capacity(num_blocks);
                        for b_idx in 0..num_blocks {
                            let block_raw = &avail[b_idx * block_size..(b_idx + 1) * block_size];
                            let d_raw = u16::from_le_bytes([block_raw[0], block_raw[1]]);
                            let mut qs = [0u8; 64];
                            qs.copy_from_slice(&block_raw[2..66]);
                            blocks.push(oxide_quant::BlockTQ2_0 {
                                d: oxide_quant::f16(d_raw),
                                qs,
                            });
                        }
                        Some(QuantizedTensor::TQ2_0 {
                            blocks: std::borrow::Cow::Owned(blocks),
                            m,
                            n,
                        })
                    }
                } else {
                    None
                }
            }
            crate::formats::GgufQuantType::Q4_1 => {
                let block_size = 20; // 2 scale + 2 min + 16 qs = 20 bytes per 32 weights
                let num_blocks = (m * n) / 32;
                let needed_bytes = num_blocks * block_size;
                if avail.len() >= needed_bytes {
                    let ptr = avail.as_ptr();
                    if (ptr as usize).is_multiple_of(std::mem::align_of::<oxide_quant::BlockQ4_1>())
                    {
                        // SAFETY: Valid pointer with verified alignment, length, and block size
                        let blocks = unsafe {
                            std::slice::from_raw_parts(
                                ptr.cast::<oxide_quant::BlockQ4_1>(),
                                num_blocks,
                            )
                        };
                        Some(QuantizedTensor::from_q4_1_slice(blocks, m, n))
                    } else {
                        let mut blocks = Vec::with_capacity(num_blocks);
                        for b_idx in 0..num_blocks {
                            let block_raw = &avail[b_idx * block_size..(b_idx + 1) * block_size];
                            let scale_raw = u16::from_le_bytes([block_raw[0], block_raw[1]]);
                            let min_raw = u16::from_le_bytes([block_raw[2], block_raw[3]]);
                            let mut qs = [0u8; 16];
                            qs.copy_from_slice(&block_raw[4..20]);
                            blocks.push(oxide_quant::BlockQ4_1 {
                                scale: oxide_quant::f16(scale_raw),
                                min: oxide_quant::f16(min_raw),
                                qs,
                            });
                        }
                        Some(QuantizedTensor::Q4_1 {
                            blocks: std::borrow::Cow::Owned(blocks),
                            m,
                            n,
                        })
                    }
                } else {
                    None
                }
            }
            crate::formats::GgufQuantType::Q5_1 => {
                let block_size = 24; // 2 scale + 2 min + 4 qh + 16 qs = 24 bytes per 32 weights
                let num_blocks = (m * n) / 32;
                let needed_bytes = num_blocks * block_size;
                if avail.len() >= needed_bytes {
                    let ptr = avail.as_ptr();
                    if (ptr as usize).is_multiple_of(std::mem::align_of::<oxide_quant::BlockQ5_1>())
                    {
                        // SAFETY: Valid pointer with verified alignment, length, and block size
                        let blocks = unsafe {
                            std::slice::from_raw_parts(
                                ptr.cast::<oxide_quant::BlockQ5_1>(),
                                num_blocks,
                            )
                        };
                        Some(QuantizedTensor::from_q5_1_slice(blocks, m, n))
                    } else {
                        let mut blocks = Vec::with_capacity(num_blocks);
                        for b_idx in 0..num_blocks {
                            let block_raw = &avail[b_idx * block_size..(b_idx + 1) * block_size];
                            let scale_raw = u16::from_le_bytes([block_raw[0], block_raw[1]]);
                            let min_raw = u16::from_le_bytes([block_raw[2], block_raw[3]]);
                            let mut qh = [0u8; 4];
                            qh.copy_from_slice(&block_raw[4..8]);
                            let mut qs = [0u8; 16];
                            qs.copy_from_slice(&block_raw[8..24]);
                            blocks.push(oxide_quant::BlockQ5_1 {
                                scale: oxide_quant::f16(scale_raw),
                                min: oxide_quant::f16(min_raw),
                                qh,
                                qs,
                            });
                        }
                        Some(QuantizedTensor::Q5_1 {
                            blocks: std::borrow::Cow::Owned(blocks),
                            m,
                            n,
                        })
                    }
                } else {
                    None
                }
            }
            crate::formats::GgufQuantType::IQ4_NL => {
                let block_size = 18; // 2 scale + 16 qs = 18 bytes per 32 weights
                let num_blocks = (m * n) / 32;
                let needed_bytes = num_blocks * block_size;
                if avail.len() >= needed_bytes {
                    let ptr = avail.as_ptr();
                    if (ptr as usize)
                        .is_multiple_of(std::mem::align_of::<oxide_quant::BlockIQ4_NL>())
                    {
                        // SAFETY: Valid pointer with verified alignment, length, and block size
                        let blocks = unsafe {
                            std::slice::from_raw_parts(
                                ptr.cast::<oxide_quant::BlockIQ4_NL>(),
                                num_blocks,
                            )
                        };
                        Some(QuantizedTensor::from_iq4_nl_slice(blocks, m, n))
                    } else {
                        let mut blocks = Vec::with_capacity(num_blocks);
                        for b_idx in 0..num_blocks {
                            let block_raw = &avail[b_idx * block_size..(b_idx + 1) * block_size];
                            let d_raw = u16::from_le_bytes([block_raw[0], block_raw[1]]);
                            let mut qs = [0u8; 16];
                            qs.copy_from_slice(&block_raw[2..18]);
                            blocks.push(oxide_quant::BlockIQ4_NL {
                                d: oxide_quant::f16(d_raw),
                                qs,
                            });
                        }
                        Some(QuantizedTensor::IQ4_NL {
                            blocks: std::borrow::Cow::Owned(blocks),
                            m,
                            n,
                        })
                    }
                } else {
                    None
                }
            }
            _ => {
                // Fallback to F32 decompression if format is uncompressed or unsupported directly
                let mut data = vec![0.0f32; m * n];
                Self::extract_gguf_tensor_to_buffer(gguf, tensor_name, data_slice, &mut data);
                Some(QuantizedTensor::from_f32(data, m, n))
            }
        }
    }

    /// Loads tensor weights from GGUF binary container with zero-copy slicing.
    pub fn load_from_gguf(&mut self, gguf: &GgufFile, data_slice: &'static [u8]) -> Result<()> {
        use rayon::prelude::*;

        // 1. Output norm
        self.output_norm.resize(self.config.hidden_dim, 1.0);
        Self::extract_gguf_tensor_to_buffer(
            gguf,
            "output_norm.weight",
            data_slice,
            &mut self.output_norm,
        );

        // 1b. Embeddings: Zero-copy slicing if large, or inflate if small
        let h = self.config.hidden_dim;
        let v = self.config.vocab_size;
        if v * h <= 32_000_000 {
            self.token_embedding.resize(v * h, 0.0);
            Self::extract_gguf_tensor_to_buffer(
                gguf,
                "token_embd.weight",
                data_slice,
                &mut self.token_embedding,
            );
            self.token_embd_tensor = None;
        } else {
            self.token_embedding.clear();
            self.token_embd_tensor =
                Self::extract_gguf_tensor(gguf, "token_embd.weight", data_slice, v, h);
        }

        let h = self.config.hidden_dim;
        let v = self.config.vocab_size;

        // 3. LM Head (if distinct from embeddings)
        if let Some(t) = Self::extract_gguf_tensor(gguf, "output.weight", data_slice, v, h) {
            self.lm_head = t;
        } else if let Some(t) =
            Self::extract_gguf_tensor(gguf, "token_embd.weight", data_slice, v, h)
        {
            // Tied weights: token_embd.weight serves as lm_head
            self.lm_head = t;
        } else {
            self.lm_head = QuantizedTensor::from_f32(self.token_embedding.clone(), v, h);
        }
        let q_dim = self.config.num_heads * self.config.head_dim;
        let kv_dim = self.config.num_kv_heads * self.config.head_dim;
        let inter = self.config.intermediate_dim;

        for k in gguf.tensors.keys() {
            if k.starts_with("blk.5.") {
                tracing::info!("GGUF tensor: {}", k);
            }
        }

        // 4. Transformer Decoder Layers loaded in parallel across all CPU cores
        self.layers
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, layer)| {
                let q_name = format!("blk.{i}.attn_q.weight");
                let k_name = format!("blk.{i}.attn_k.weight");
                let v_name = format!("blk.{i}.attn_v.weight");
                let o_name = format!("blk.{i}.attn_output.weight");
                let gate_name = format!("blk.{i}.ffn_gate.weight");
                let up_name = format!("blk.{i}.ffn_up.weight");
                let down_name = format!("blk.{i}.ffn_down.weight");
                let attn_norm_name = format!("blk.{i}.attn_norm.weight");
                let ffn_norm_name = format!("blk.{i}.ffn_norm.weight");

                if let Some(t) = Self::extract_gguf_tensor(gguf, &q_name, data_slice, q_dim, h) {
                    layer.q_proj = t;
                }
                if let Some(t) = Self::extract_gguf_tensor(gguf, &k_name, data_slice, kv_dim, h) {
                    layer.k_proj = t;
                }
                if let Some(t) = Self::extract_gguf_tensor(gguf, &v_name, data_slice, kv_dim, h) {
                    layer.v_proj = t;
                }
                // Handle fused QKV for models where Q, K, V are combined in blk.{i}.attn_qkv.weight
                if layer.q_proj.rows() == 0 {
                    let qkv_name = format!("blk.{i}.attn_qkv.weight");
                    if let Some(qkv) = Self::extract_gguf_tensor(
                        gguf,
                        &qkv_name,
                        data_slice,
                        q_dim + 2 * kv_dim,
                        h,
                    ) && qkv.rows() == q_dim + 2 * kv_dim
                    {
                        if let Some(q) = qkv.slice_rows(0, q_dim) {
                            layer.q_proj = q;
                        }
                        if let Some(k) = qkv.slice_rows(q_dim, kv_dim) {
                            layer.k_proj = k;
                        }
                        if let Some(v) = qkv.slice_rows(q_dim + kv_dim, kv_dim) {
                            layer.v_proj = v;
                        }
                    }
                }
                if let Some(t) = Self::extract_gguf_tensor(gguf, &o_name, data_slice, h, q_dim) {
                    layer.o_proj = t;
                }
                if let Some(t) = Self::extract_gguf_tensor(gguf, &gate_name, data_slice, inter, h) {
                    layer.gate_proj = t;
                }
                if let Some(t) = Self::extract_gguf_tensor(gguf, &up_name, data_slice, inter, h) {
                    layer.up_proj = t;
                }
                if let Some(t) = Self::extract_gguf_tensor(gguf, &down_name, data_slice, h, inter) {
                    layer.down_proj = t;
                }

                layer.attn_norm.resize(h, 1.0);
                Self::extract_gguf_tensor_to_buffer(
                    gguf,
                    &attn_norm_name,
                    data_slice,
                    &mut layer.attn_norm,
                );
                layer.ffn_norm.resize(h, 1.0);
                Self::extract_gguf_tensor_to_buffer(
                    gguf,
                    &ffn_norm_name,
                    data_slice,
                    &mut layer.ffn_norm,
                );

                let q_norm_name = format!("blk.{i}.attn_q_norm.weight");
                let k_norm_name = format!("blk.{i}.attn_k_norm.weight");
                let post_attn_norm_name = format!("blk.{i}.post_attention_norm.weight");
                let post_ffw_norm_name = format!("blk.{i}.post_ffw_norm.weight");

                let q_bias_name = format!("blk.{i}.attn_q.bias");
                let k_bias_name = format!("blk.{i}.attn_k.bias");
                let v_bias_name = format!("blk.{i}.attn_v.bias");

                if let Some(t) = gguf.tensors.get(&q_bias_name) {
                    let len = t.dimensions[0] as usize;
                    layer.q_bias.resize(len, 0.0);
                    Self::extract_gguf_tensor_to_buffer(
                        gguf,
                        &q_bias_name,
                        data_slice,
                        &mut layer.q_bias,
                    );
                }
                if let Some(t) = gguf.tensors.get(&k_bias_name) {
                    let len = t.dimensions[0] as usize;
                    layer.k_bias.resize(len, 0.0);
                    Self::extract_gguf_tensor_to_buffer(
                        gguf,
                        &k_bias_name,
                        data_slice,
                        &mut layer.k_bias,
                    );
                }
                if let Some(t) = gguf.tensors.get(&v_bias_name) {
                    let len = t.dimensions[0] as usize;
                    layer.v_bias.resize(len, 0.0);
                    Self::extract_gguf_tensor_to_buffer(
                        gguf,
                        &v_bias_name,
                        data_slice,
                        &mut layer.v_bias,
                    );
                }

                if let Some(t) = gguf.tensors.get(&q_norm_name) {
                    let len = t.dimensions[0] as usize;
                    layer.attn_q_norm.resize(len, 1.0);
                    Self::extract_gguf_tensor_to_buffer(
                        gguf,
                        &q_norm_name,
                        data_slice,
                        &mut layer.attn_q_norm,
                    );
                }
                if let Some(t) = gguf.tensors.get(&k_norm_name) {
                    let len = t.dimensions[0] as usize;
                    layer.attn_k_norm.resize(len, 1.0);
                    Self::extract_gguf_tensor_to_buffer(
                        gguf,
                        &k_norm_name,
                        data_slice,
                        &mut layer.attn_k_norm,
                    );
                }
                if let Some(t) = gguf.tensors.get(&post_attn_norm_name) {
                    let len = t.dimensions[0] as usize;
                    layer.post_attn_norm.resize(len, 1.0);
                    Self::extract_gguf_tensor_to_buffer(
                        gguf,
                        &post_attn_norm_name,
                        data_slice,
                        &mut layer.post_attn_norm,
                    );
                }
                if let Some(t) = gguf.tensors.get(&post_ffw_norm_name) {
                    let len = t.dimensions[0] as usize;
                    layer.post_ffn_norm.resize(len, 1.0);
                    Self::extract_gguf_tensor_to_buffer(
                        gguf,
                        &post_ffw_norm_name,
                        data_slice,
                        &mut layer.post_ffn_norm,
                    );
                }

                let out_scale_name = format!("blk.{i}.layer_output_scale.weight");
                if gguf.tensors.contains_key(&out_scale_name) {
                    let mut buf = vec![1.0f32; 1];
                    Self::extract_gguf_tensor_to_buffer(
                        gguf,
                        &out_scale_name,
                        data_slice,
                        &mut buf,
                    );
                    layer.layer_output_scale = Some(buf[0]);
                }

                let inp_gate_name = format!("blk.{i}.inp_gate.weight");
                let proj_name = format!("blk.{i}.proj.weight");
                let post_norm_name = format!("blk.{i}.post_norm.weight");

                if let Some(t) = Self::extract_gguf_tensor(gguf, &inp_gate_name, data_slice, 256, h)
                {
                    layer.inp_gate = Some(t);
                }
                if let Some(t) = Self::extract_gguf_tensor(gguf, &proj_name, data_slice, h, 256) {
                    layer.proj = Some(t);
                }
                if let Some(t) = gguf.tensors.get(&post_norm_name) {
                    let len = t.dimensions[0] as usize;
                    layer.post_norm.resize(len, 1.0);
                    Self::extract_gguf_tensor_to_buffer(
                        gguf,
                        &post_norm_name,
                        data_slice,
                        &mut layer.post_norm,
                    );
                }

                let conv_w_name = format!("blk.{i}.shortconv.conv.weight");
                let conv_in_name = format!("blk.{i}.shortconv.in_proj.weight");
                let conv_out_name = format!("blk.{i}.shortconv.out_proj.weight");

                if gguf.tensors.contains_key(&conv_w_name)
                    && let (Some(in_proj), Some(out_proj)) = (
                        Self::extract_gguf_tensor(gguf, &conv_in_name, data_slice, 3 * h, h),
                        Self::extract_gguf_tensor(gguf, &conv_out_name, data_slice, h, h),
                    )
                {
                    let k_size = 7;
                    let mut conv_weights = vec![0.0f32; h * k_size];
                    Self::extract_gguf_tensor_to_buffer(
                        gguf,
                        &conv_w_name,
                        data_slice,
                        &mut conv_weights,
                    );
                    layer.shortconv = Some(crate::shortconv::Lfm3ShortConvLayer {
                        in_proj,
                        conv_weights,
                        conv_bias: None,
                        out_proj,
                        kernel_size: k_size,
                        channels: h,
                    });
                }

                let attn_gate_name = format!("blk.{i}.attn_gate.weight");
                if let Some(t) = Self::extract_gguf_tensor(
                    gguf,
                    &attn_gate_name,
                    data_slice,
                    self.config.num_heads,
                    h,
                ) {
                    layer.attn_gate = Some(t);
                }
            });

        if let Some(t) = gguf.tensors.get("per_layer_token_embd.weight") {
            let ple_cols = t.dimensions[0] as usize;
            self.per_layer_token_embd = Self::extract_gguf_tensor(
                gguf,
                "per_layer_token_embd.weight",
                data_slice,
                v,
                ple_cols,
            );
        }

        Ok(())
    }

    /// Construct model directly from a ModelSpecification.
    #[must_use]
    pub fn from_spec(spec: &crate::registry::ModelSpecification) -> Self {
        Self::new(Llama3Config::from_spec(spec))
    }

    /// Load any model from disk (GGUF or SafeTensors) with automatic architecture discovery.
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let p = path.as_ref();
        let file = std::fs::File::open(p).map_err(|e| {
            oxide_core::error::EngineError::BackendError(format!(
                "Failed to open model file {}: {e}",
                p.display()
            ))
        })?;

        // SAFETY: The underlying model file is mapped read-only and is immutable during process runtime.
        let mmap = unsafe {
            memmap2::Mmap::map(&file).map_err(|e| {
                oxide_core::error::EngineError::BackendError(format!(
                    "Failed to memory-map model file {}: {e}",
                    p.display()
                ))
            })?
        };

        let mmap = std::sync::Arc::new(mmap);
        // SAFETY: mmap is kept alive by `model.mmap_handle` for the lifetime of the returned model.
        let data_slice: &'static [u8] =
            unsafe { std::slice::from_raw_parts(mmap.as_ptr(), mmap.len()) };

        let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
        if ext.eq_ignore_ascii_case("gguf")
            || (data_slice.len() >= 4 && &data_slice[0..4] == crate::formats::GGUF_MAGIC)
        {
            let gguf = GgufFile::parse(data_slice)?;
            let cfg = Llama3Config::from_gguf(&gguf);
            let mut model = Self::new_empty(cfg);
            model.mmap_handle = Some(mmap);
            model.load_from_gguf(&gguf, data_slice)?;
            Ok(model)
        } else if ext.eq_ignore_ascii_case("safetensors") {
            let (header, _) = SafeTensorsHeader::parse_from_bytes(data_slice)?;
            let filename = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            let cfg = if let Some(spec) = crate::registry::ModelSpecification::lookup(filename) {
                Llama3Config::from_spec(&spec)
            } else {
                Llama3Config::default()
            };
            let mut model = Self::new_empty(cfg);
            model.mmap_handle = Some(mmap);
            model.load_from_safetensors(&header, data_slice)?;
            Ok(model)
        } else {
            Err(oxide_core::error::EngineError::BackendError(format!(
                "Unsupported model format for file: {}",
                p.display()
            )))
        }
    }

    /// Universal loader: resolves from model file path on disk or catalog lookup by name.
    pub fn from_model_name_or_path(query_or_path: &str) -> Result<Self> {
        let path = std::path::Path::new(query_or_path);
        if path.exists() {
            return Self::from_file(path);
        }
        if let Some(spec) = crate::registry::ModelSpecification::lookup(query_or_path) {
            return Ok(Self::from_spec(&spec));
        }
        Ok(Self::new(Llama3Config::default()))
    }

    /// Pre-allocated scratch buffers to guarantee zero dynamic allocations in the token generation loop.
    pub fn create_scratch(&self) -> Llama3ScratchBuffers {
        let mut scratch = Llama3ScratchBuffers::new(&self.config);
        for layer in &self.layers {
            let q_dim = layer.q_proj.rows().max(layer.o_proj.cols());
            if q_dim > scratch.q.len() {
                scratch.q.resize(q_dim, 0.0);
                scratch.attn_out.resize(q_dim, 0.0);
            }
            let k_dim = layer.k_proj.rows();
            if k_dim > scratch.k.len() {
                scratch.k.resize(k_dim, 0.0);
                scratch.v.resize(k_dim, 0.0);
            }
            let inter = layer
                .gate_proj
                .rows()
                .max(layer.up_proj.rows())
                .max(layer.down_proj.cols());
            if inter > scratch.gate.len() {
                scratch.gate.resize(inter, 0.0);
                scratch.up.resize(inter, 0.0);
                scratch.activated.resize(inter, 0.0);
            }
        }
        scratch
    }

    /// Create a single KV cache layer with initialized ShortConv state if applicable.
    pub fn create_kv_cache_layer(&self, layer_idx: usize) -> Llama3KvCacheLayer {
        let mut layer = Llama3KvCacheLayer::default();
        if self.config.is_layer_shortconv(layer_idx) {
            let k_size = if self.config.conv_l_cache > 0 {
                self.config.conv_l_cache
            } else {
                7
            };
            layer.shortconv_state = Some(crate::shortconv::ShortConv1DState::new(
                self.config.hidden_dim,
                k_size,
            ));
        }
        layer
    }

    /// Pre-allocate KV cache layers for all transformer blocks in this model.
    pub fn create_kv_cache(&self) -> Vec<Llama3KvCacheLayer> {
        (0..self.config.num_layers)
            .map(|i| self.create_kv_cache_layer(i))
            .collect()
    }

    /// Computes a single autoregressive forward step reusing pre-allocated scratch buffers.
    #[allow(clippy::many_single_char_names)]
    pub fn forward_step_with_scratch(
        &self,
        token_id: u32,
        position: usize,
        kv_cache: &mut [Llama3KvCacheLayer],
        scratch: &mut Llama3ScratchBuffers,
    ) -> Result<()> {
        self.forward_step_with_scratch_flags(token_id, position, kv_cache, scratch, true)
    }

    /// Computes a single autoregressive forward step with optional logits evaluation.
    #[allow(clippy::many_single_char_names)]
    pub fn forward_step_with_scratch_flags(
        &self,
        token_id: u32,
        position: usize,
        kv_cache: &mut [Llama3KvCacheLayer],
        scratch: &mut Llama3ScratchBuffers,
        compute_logits: bool,
    ) -> Result<()> {
        let h = self.config.hidden_dim;
        let tok_idx = (token_id as usize) % self.config.vocab_size;

        // 1. Embedding lookup
        if let Some(ref emb_tensor) = self.token_embd_tensor {
            emb_tensor.extract_row(tok_idx, &mut scratch.hidden[..h]);
        } else {
            let emb_offset = tok_idx * h;
            if emb_offset + h <= self.token_embedding.len() {
                scratch
                    .hidden
                    .copy_from_slice(&self.token_embedding[emb_offset..emb_offset + h]);
            } else {
                scratch.hidden.fill(0.0);
            }
        }

        // Gemma embedding scaling by sqrt(hidden_dim)
        if self.config.is_gemma {
            let scale = (h as f32).sqrt();
            for x in &mut scratch.hidden[..h] {
                *x *= scale;
            }
        }

        let q_dim = self.config.num_heads * self.config.head_dim;
        let kv_dim = self.config.num_kv_heads * self.config.head_dim;
        let eps = self.config.rms_norm_eps_f32();

        // 2. Transformer Decoder Layers
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            self.forward_layer(
                layer_idx, layer, position, kv_cache, scratch, eps, h, q_dim, kv_dim,
            );
        }

        if !compute_logits {
            return Ok(());
        }

        // 3. Final RMSNorm
        Self::rms_norm(
            &scratch.hidden[..h],
            &self.output_norm,
            &mut scratch.final_norm[..h],
            eps,
            self.config.is_gemma,
        );

        if compute_logits && std::env::var("OXIDE_DEBUG_LAYER").is_ok() {
            eprintln!("[CPU LAST] final_norm: {:?}", &scratch.final_norm[..4]);
        }

        // 4. LM Head projection to vocabulary logits
        oxide_quant::simd::quantize_row_q8_k(&scratch.final_norm[..h], &mut scratch.q8_k_act);
        self.lm_head.gemv_with_q8_k_act(
            &scratch.q8_k_act,
            &scratch.final_norm[..h],
            &mut scratch.logits,
        );

        if let Some(cap) = self.config.final_logit_softcapping_f32()
            && cap > 0.0
        {
            for l in &mut scratch.logits {
                *l = cap * (*l / cap).tanh();
            }
        }

        Ok(())
    }

    /// Forward pass through a single transformer decoder layer.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer(
        &self,
        layer_idx: usize,
        layer: &Llama3LayerWeights,
        position: usize,
        kv_cache: &mut [Llama3KvCacheLayer],
        scratch: &mut Llama3ScratchBuffers,
        eps: f32,
        h: usize,
        _q_dim: usize,
        _kv_dim: usize,
    ) {
        if let Some(ref shortconv) = layer.shortconv {
            Self::rms_norm(
                &scratch.hidden[..h],
                &layer.attn_norm,
                &mut scratch.norm_hidden[..h],
                eps,
                self.config.is_gemma,
            );

            if let Some(layer_cache) = kv_cache.get_mut(layer_idx) {
                let k_size = if self.config.conv_l_cache > 0 {
                    self.config.conv_l_cache
                } else {
                    7
                };
                let conv_state = layer_cache
                    .shortconv_state
                    .get_or_insert_with(|| crate::shortconv::ShortConv1DState::new(h, k_size));

                shortconv.forward_decode(
                    &scratch.norm_hidden[..h],
                    conv_state,
                    &mut scratch.shortconv_bcx,
                    &mut scratch.shortconv_u,
                    &mut scratch.shortconv_y,
                    &mut scratch.o_proj_out[..h],
                );
            }

            // Post-attention norm (Gemma 2 / Gemma 4 / Nemotron / LFM3)
            if !layer.post_attn_norm.is_empty() && layer.post_attn_norm.len() >= h {
                let mut tmp = [0.0f32; 4096];
                if h <= tmp.len() {
                    tmp[..h].copy_from_slice(&scratch.o_proj_out[..h]);
                    Self::rms_norm(
                        &tmp[..h],
                        &layer.post_attn_norm[..h],
                        &mut scratch.o_proj_out[..h],
                        eps,
                        self.config.is_gemma,
                    );
                }
            }

            // Residual 1
            for i in 0..h {
                scratch.hidden[i] += scratch.o_proj_out[i];
            }
        } else {
            let cur_q_dim = layer.q_proj.rows();
            let cur_k_dim = layer.k_proj.rows();
            let cur_v_dim = layer.v_proj.rows();

            if cur_q_dim > 0 && cur_k_dim > 0 && cur_v_dim > 0 {
                let cur_heads = self.config.num_heads;
                let cur_kv_heads = self.config.num_kv_heads;
                let cur_head_dim = cur_q_dim
                    .checked_div(cur_heads)
                    .unwrap_or(self.config.head_dim);

                let is_swa =
                    cur_head_dim <= self.config.head_dim && self.config.sliding_window.is_some();
                let sliding_window = if is_swa {
                    self.config.sliding_window
                } else {
                    None
                };
                let rope_engine = if cur_head_dim <= self.config.head_dim {
                    self.rope_swa.as_ref().unwrap_or(&self.rope)
                } else {
                    &self.rope
                };

                Self::rms_norm(
                    &scratch.hidden[..h],
                    &layer.attn_norm,
                    &mut scratch.norm_hidden[..h],
                    eps,
                    self.config.is_gemma,
                );
                if (layer_idx == 0 || layer_idx == 2) && std::env::var("OXIDE_DEBUG_LAYER").is_ok()
                {
                    eprintln!(
                        "[CPU L{}] attn_norm: {:?}",
                        layer_idx,
                        &scratch.norm_hidden[..4]
                    );
                }

                // Fused Q, K, V Projections via SIMD GEMV
                QuantizedTensor::fused_gemv_3way(
                    &layer.q_proj,
                    &mut scratch.q,
                    &layer.k_proj,
                    &mut scratch.k,
                    &layer.v_proj,
                    &mut scratch.v,
                    &scratch.norm_hidden[..h],
                    &mut scratch.q8_k_act,
                );

                // Add Q, K, V biases if present (e.g. Qwen2 / Qwen2.5)
                if !layer.q_bias.is_empty() {
                    for (q_val, &b_val) in scratch.q[..cur_q_dim].iter_mut().zip(&layer.q_bias) {
                        *q_val += b_val;
                    }
                }
                if !layer.k_bias.is_empty() {
                    for (k_val, &b_val) in scratch.k[..cur_k_dim].iter_mut().zip(&layer.k_bias) {
                        *k_val += b_val;
                    }
                }
                if !layer.v_bias.is_empty() {
                    for (v_val, &b_val) in scratch.v[..cur_v_dim].iter_mut().zip(&layer.v_bias) {
                        *v_val += b_val;
                    }
                }
                if (layer_idx == 0 || layer_idx == 2)
                    && std::env::var("OXIDE_DEBUG_LAYER").is_ok()
                    && position == 0
                {
                    eprintln!("[CPU L{}] q_after_bias: {:?}", layer_idx, &scratch.q[..4]);
                    eprintln!("[CPU L{}] k_after_bias: {:?}", layer_idx, &scratch.k[..4]);
                    eprintln!("[CPU L{}] v_after_bias: {:?}", layer_idx, &scratch.v[..4]);
                }

                // QK-Norm (applied per-head before RoPE)
                let hd = cur_head_dim;
                if !layer.attn_q_norm.is_empty() && layer.attn_q_norm.len() >= hd {
                    let mut tmp = [0.0f32; 512];
                    if hd <= tmp.len() {
                        for head_idx in 0..cur_heads {
                            let start = head_idx * hd;
                            let end = start + hd;
                            if end <= scratch.q.len() {
                                tmp[..hd].copy_from_slice(&scratch.q[start..end]);
                                Self::rms_norm(
                                    &tmp[..hd],
                                    &layer.attn_q_norm[..hd],
                                    &mut scratch.q[start..end],
                                    eps,
                                    false,
                                );
                            }
                        }
                    }
                }
                if !layer.attn_k_norm.is_empty() && layer.attn_k_norm.len() >= hd {
                    let mut tmp = [0.0f32; 512];
                    if hd <= tmp.len() {
                        for kv_head_idx in 0..cur_kv_heads {
                            let start = kv_head_idx * hd;
                            let end = start + hd;
                            if end <= scratch.k.len() {
                                tmp[..hd].copy_from_slice(&scratch.k[start..end]);
                                Self::rms_norm(
                                    &tmp[..hd],
                                    &layer.attn_k_norm[..hd],
                                    &mut scratch.k[start..end],
                                    eps,
                                    false,
                                );
                            }
                        }
                    }
                }

                // RoPE Rotary Embedding
                for head_idx in 0..cur_heads {
                    let start = head_idx * cur_head_dim;
                    let end = start + cur_head_dim;
                    if end <= scratch.q.len() {
                        rope_engine.apply_rotary_in_place(&mut scratch.q[start..end], position);
                    }
                }
                for kv_head_idx in 0..cur_kv_heads {
                    let start = kv_head_idx * cur_head_dim;
                    let end = start + cur_head_dim;
                    if end <= scratch.k.len() {
                        rope_engine.apply_rotary_in_place(&mut scratch.k[start..end], position);
                    }
                }

                // KV Cache append
                if let Some(layer_cache) = kv_cache.get_mut(layer_idx) {
                    layer_cache.append_kv(&scratch.k[..cur_k_dim], &scratch.v[..cur_v_dim]);
                }

                let context_len = position + 1;
                let (k_buf, v_buf) = if let Some(layer_cache) = kv_cache.get(layer_idx) {
                    (&layer_cache.k[..], &layer_cache.v[..])
                } else {
                    (&scratch.k[..cur_k_dim], &scratch.v[..cur_v_dim])
                };

                // Attention Output Projection with GQA over full historical KV context
                for head in 0..cur_heads {
                    let q_start = head * cur_head_dim;
                    let q_slice = &scratch.q[q_start..q_start + cur_head_dim];
                    let out_slice = &mut scratch.attn_out[q_start..q_start + cur_head_dim];

                    let kv_head = head / (cur_heads / cur_kv_heads.max(1)).max(1);

                    self.flash_attn.forward_decode_gqa_dyn(
                        q_slice,
                        k_buf,
                        v_buf,
                        kv_head,
                        cur_kv_heads,
                        cur_head_dim,
                        context_len,
                        sliding_window,
                        out_slice,
                    );
                }

                // LFM3 per-head sigmoid attention gate if present
                if let Some(ref attn_gate) = layer.attn_gate {
                    let mut gate_buf = [0.0f32; 128];
                    if cur_heads <= gate_buf.len() {
                        attn_gate.gemv(&scratch.norm_hidden[..h], &mut gate_buf[..cur_heads]);
                        for head in 0..cur_heads {
                            let g = 1.0 / (1.0 + (-gate_buf[head]).exp());
                            let start = head * cur_head_dim;
                            for val in &mut scratch.attn_out[start..start + cur_head_dim] {
                                *val *= g;
                            }
                        }
                    }
                }

                let o_in_dim = layer.o_proj.cols();
                oxide_quant::simd::quantize_row_q8_k(
                    &scratch.attn_out[..o_in_dim],
                    &mut scratch.q8_k_act,
                );
                layer.o_proj.gemv_with_q8_k_act(
                    &scratch.q8_k_act,
                    &scratch.attn_out[..o_in_dim],
                    &mut scratch.o_proj_out[..h],
                );

                // Post-attention norm (Gemma 2 / Gemma 4 / Nemotron)
                if !layer.post_attn_norm.is_empty() && layer.post_attn_norm.len() >= h {
                    let mut tmp = [0.0f32; 4096];
                    if h <= tmp.len() {
                        tmp[..h].copy_from_slice(&scratch.o_proj_out[..h]);
                        Self::rms_norm(
                            &tmp[..h],
                            &layer.post_attn_norm[..h],
                            &mut scratch.o_proj_out[..h],
                            eps,
                            self.config.is_gemma,
                        );
                    }
                }

                // Residual 1
                for i in 0..h {
                    scratch.hidden[i] += scratch.o_proj_out[i];
                }

                if (layer_idx == 0 || layer_idx == 2)
                    && std::env::var("OXIDE_DEBUG_LAYER").is_ok()
                    && position == 0
                {
                    eprintln!(
                        "[CPU L{}] attn_out: {:?}",
                        layer_idx,
                        &scratch.attn_out[..4]
                    );
                    eprintln!(
                        "[CPU L{}] o_proj_out: {:?}",
                        layer_idx,
                        &scratch.o_proj_out[..4]
                    );
                    eprintln!(
                        "[CPU L{}] hid_after_attn: {:?}",
                        layer_idx,
                        &scratch.hidden[..4]
                    );
                }
            }
        }

        // FFN RMSNorm & MLP
        let cur_inter = layer.gate_proj.rows();
        if cur_inter > 0 && layer.up_proj.rows() > 0 && layer.down_proj.rows() > 0 {
            Self::rms_norm(
                &scratch.hidden[..h],
                &layer.ffn_norm,
                &mut scratch.ffn_norm_hidden[..h],
                eps,
                self.config.is_gemma,
            );

            let swiglu_fused = QuantizedTensor::fused_gemv_2way(
                &layer.gate_proj,
                &mut scratch.gate[..cur_inter],
                &layer.up_proj,
                &mut scratch.up[..cur_inter],
                &scratch.ffn_norm_hidden[..h],
                &mut scratch.q8_k_ffn_act,
                Some((&mut scratch.activated[..cur_inter], self.config.is_gemma)),
            );

            if !swiglu_fused {
                if self.config.is_gemma {
                    // Gemma GeLU activation (tanh approximation): 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
                    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
                    for i in 0..cur_inter {
                        let g = scratch.gate[i];
                        let inner = SQRT_2_OVER_PI * (g + 0.044_715 * g * g * g);
                        let gelu_g = 0.5 * g * (1.0 + inner.tanh());
                        scratch.activated[i] = gelu_g * scratch.up[i];
                    }
                } else {
                    // SwiGLU: silu(gate) * up
                    oxide_quant::simd::swiglu_f32(
                        &scratch.gate[..cur_inter],
                        &scratch.up[..cur_inter],
                        &mut scratch.activated[..cur_inter],
                    );
                }
            }

            let d_cols = layer.down_proj.cols().min(cur_inter);
            oxide_quant::simd::quantize_row_q8_k(
                &scratch.activated[..d_cols],
                &mut scratch.q8_k_ffn_act,
            );
            layer.down_proj.gemv_with_q8_k_act(
                &scratch.q8_k_ffn_act,
                &scratch.activated[..d_cols],
                &mut scratch.mlp_out[..h],
            );

            // Post-FFN norm (Gemma 2 / Gemma 4 / Nemotron)
            if !layer.post_ffn_norm.is_empty() && layer.post_ffn_norm.len() >= h {
                let mut tmp = [0.0f32; 4096];
                if h <= tmp.len() {
                    tmp[..h].copy_from_slice(&scratch.mlp_out[..h]);
                    Self::rms_norm(
                        &tmp[..h],
                        &layer.post_ffn_norm[..h],
                        &mut scratch.mlp_out[..h],
                        eps,
                        self.config.is_gemma,
                    );
                }
            }

            // Residual 2
            for i in 0..h {
                scratch.hidden[i] += scratch.mlp_out[i];
            }

            if (layer_idx == 0 || layer_idx == 2)
                && std::env::var("OXIDE_DEBUG_LAYER").is_ok()
                && position == 0
            {
                eprintln!("[CPU L{}] mlp_out: {:?}", layer_idx, &scratch.mlp_out[..4]);
                eprintln!(
                    "[CPU L{}] hid_after_mlp: {:?}",
                    layer_idx,
                    &scratch.hidden[..4]
                );
            }
        }

        // Layer scalar output scale (Gemma 4 / Nemotron)
        if let Some(scale) = layer.layer_output_scale {
            for x in &mut scratch.hidden[..h] {
                *x *= scale;
            }
        }

        if position == 0 && std::env::var("OXIDE_DEBUG_LAYER").is_ok() {
            eprintln!(
                "[CPU L{}] hid_after_mlp: {:?}",
                layer_idx,
                &scratch.hidden[..4]
            );
        }
    }

    /// Forward pass through a single transformer decoder layer using Paged KV-Cache Arena.
    /// Performs ZERO heap allocations during decode step.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer_paged(
        &self,
        layer_idx: usize,
        layer: &Llama3LayerWeights,
        position: usize,
        paged_arena: &mut oxide_alloc::PagedKvArena,
        block_table: &[u32],
        token_offset_in_current_block: usize,
        current_block_id: u32,
        scratch: &mut Llama3ScratchBuffers,
        eps: f32,
        h: usize,
        _q_dim: usize,
        _kv_dim: usize,
    ) {
        Self::rms_norm(
            &scratch.hidden,
            &layer.attn_norm,
            &mut scratch.norm_hidden,
            eps,
            self.config.is_gemma,
        );

        // Fused Q, K, V Projections via SIMD GEMV
        QuantizedTensor::fused_gemv_3way(
            &layer.q_proj,
            &mut scratch.q,
            &layer.k_proj,
            &mut scratch.k,
            &layer.v_proj,
            &mut scratch.v,
            &scratch.norm_hidden,
            &mut scratch.q8_k_act,
        );

        // RoPE Rotary Embedding
        for head_idx in 0..self.config.num_heads {
            let start = head_idx * self.config.head_dim;
            let end = start + self.config.head_dim;
            self.rope
                .apply_rotary_in_place(&mut scratch.q[start..end], position);
        }
        for kv_head_idx in 0..self.config.num_kv_heads {
            let start = kv_head_idx * self.config.head_dim;
            let end = start + self.config.head_dim;
            self.rope
                .apply_rotary_in_place(&mut scratch.k[start..end], position);
        }

        // Write token into physical page block (ZERO dynamic allocations)
        paged_arena.write_token_kv(
            layer_idx,
            current_block_id,
            token_offset_in_current_block,
            &scratch.k,
            &scratch.v,
        );

        let context_len = position + 1;

        // Attention Output Projection with GQA over Paged KV Cache
        for head in 0..self.config.num_heads {
            let q_start = head * self.config.head_dim;
            let q_slice = &scratch.q[q_start..q_start + self.config.head_dim];
            let out_slice = &mut scratch.attn_out[q_start..q_start + self.config.head_dim];

            let kv_head = head / (self.config.num_heads / self.config.num_kv_heads);

            self.flash_attn.forward_decode_paged_gqa(
                q_slice,
                paged_arena,
                layer_idx,
                block_table,
                kv_head,
                self.config.num_kv_heads,
                context_len,
                out_slice,
            );
        }

        oxide_quant::simd::quantize_row_q8_k(&scratch.attn_out, &mut scratch.q8_k_act);
        layer.o_proj.gemv_with_q8_k_act(
            &scratch.q8_k_act,
            &scratch.attn_out,
            &mut scratch.o_proj_out,
        );

        // Residual 1
        for i in 0..h {
            scratch.hidden[i] += scratch.o_proj_out[i];
        }

        // FFN RMSNorm & SwiGLU MLP
        Self::rms_norm(
            &scratch.hidden,
            &layer.ffn_norm,
            &mut scratch.ffn_norm_hidden,
            eps,
            self.config.is_gemma,
        );

        let inter_dim = self.config.intermediate_dim;
        let swiglu_fused = QuantizedTensor::fused_gemv_2way(
            &layer.gate_proj,
            &mut scratch.gate,
            &layer.up_proj,
            &mut scratch.up,
            &scratch.ffn_norm_hidden,
            &mut scratch.q8_k_ffn_act,
            Some((&mut scratch.activated, self.config.is_gemma)),
        );

        if !swiglu_fused {
            oxide_quant::simd::swiglu_f32(
                &scratch.gate[..inter_dim],
                &scratch.up[..inter_dim],
                &mut scratch.activated[..inter_dim],
            );
        }

        oxide_quant::simd::quantize_row_q8_k(&scratch.activated, &mut scratch.q8_k_ffn_act);
        layer.down_proj.gemv_with_q8_k_act(
            &scratch.q8_k_ffn_act,
            &scratch.activated,
            &mut scratch.mlp_out,
        );

        // Residual 2
        for i in 0..h {
            scratch.hidden[i] += scratch.mlp_out[i];
        }

        // Layer scalar output scale (Gemma 4 / Nemotron)
        if let Some(scale) = layer.layer_output_scale {
            for x in &mut scratch.hidden[..h] {
                *x *= scale;
            }
        }

        if position == 0 && std::env::var("OXIDE_DEBUG_LAYER").is_ok() {
            eprintln!(
                "[CPU L{}] hid_after_mlp: {:?}",
                layer_idx,
                &scratch.hidden[..4]
            );
        }
    }

    /// Autoregressive forward step utilizing zero-allocation Paged KV-Cache Arena.
    pub fn forward_step_paged(
        &self,
        token_id: u32,
        position: usize,
        paged_arena: &mut oxide_alloc::PagedKvArena,
        block_table: &mut oxide_alloc::SequenceBlockTable,
        scratch: &mut Llama3ScratchBuffers,
    ) -> Result<()> {
        let (current_block_id, token_offset_in_block) = block_table
            .advance_token(paged_arena)
            .map_err(|e| oxide_core::error::EngineError::BackendError(e.to_string()))?;

        let h = self.config.hidden_dim;
        let tok_idx = (token_id as usize) % self.config.vocab_size;

        // Embedding lookup
        let emb_offset = tok_idx * h;
        if emb_offset + h <= self.token_embedding.len() {
            scratch
                .hidden
                .copy_from_slice(&self.token_embedding[emb_offset..emb_offset + h]);
        } else {
            scratch.hidden.fill(0.0);
        }

        let q_dim = self.config.num_heads * self.config.head_dim;
        let kv_dim = self.config.num_kv_heads * self.config.head_dim;
        let eps = self.config.rms_norm_eps_f32();

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            self.forward_layer_paged(
                layer_idx,
                layer,
                position,
                paged_arena,
                &block_table.block_ids,
                token_offset_in_block,
                current_block_id,
                scratch,
                eps,
                h,
                q_dim,
                kv_dim,
            );
        }

        Self::rms_norm(
            &scratch.hidden,
            &self.output_norm,
            &mut scratch.final_norm,
            eps,
            self.config.is_gemma,
        );

        // 4. LM Head projection to vocabulary logits
        oxide_quant::simd::quantize_row_q8_k(&scratch.final_norm, &mut scratch.q8_k_act);
        self.lm_head.gemv_with_q8_k_act(
            &scratch.q8_k_act,
            &scratch.final_norm,
            &mut scratch.logits,
        );

        Ok(())
    }

    /// Forward pass through a range of transformer decoder layers [start_layer..end_layer].
    pub fn forward_layers(
        &self,
        start_layer: usize,
        end_layer: usize,
        position: usize,
        kv_cache: &mut [Llama3KvCacheLayer],
        scratch: &mut Llama3ScratchBuffers,
    ) {
        let h = self.config.hidden_dim;
        let q_dim = self.config.num_heads * self.config.head_dim;
        let kv_dim = self.config.num_kv_heads * self.config.head_dim;
        let eps = self.config.rms_norm_eps_f32();

        let end = end_layer.min(self.layers.len());
        for layer_idx in start_layer..end {
            if let Some(layer) = self.layers.get(layer_idx) {
                self.forward_layer(
                    layer_idx, layer, position, kv_cache, scratch, eps, h, q_dim, kv_dim,
                );
            }
        }
    }

    /// Computes a single autoregressive forward step for an input token.
    /// Returns unnormalized output logits of shape `[vocab_size]`.
    pub fn forward_step(
        &self,
        token_id: u32,
        position: usize,
        kv_cache: &mut [Llama3KvCacheLayer],
    ) -> Result<Vec<f32>> {
        let mut scratch = self.create_scratch();
        self.forward_step_with_scratch(token_id, position, kv_cache, &mut scratch)?;
        Ok(scratch.logits)
    }

    /// Computes batched forward pass (prefill mode) for a sequence of prompt tokens.
    /// Executes layer-by-layer across all B prompt tokens, streaming model weights from RAM
    /// exactly ONCE across the entire prompt instead of B separate full-model iterations.
    pub fn forward_batch(
        &self,
        tokens: &[u32],
        start_position: usize,
        kv_cache: &mut [Llama3KvCacheLayer],
    ) -> Result<Vec<f32>> {
        let b = tokens.len();
        if b == 0 {
            return Err(oxide_core::error::EngineError::BackendError(
                "Cannot perform forward_batch on empty token slice".to_string(),
            ));
        }

        if b == 1 {
            let mut scratch = self.create_scratch();
            self.forward_step_with_scratch(tokens[0], start_position, kv_cache, &mut scratch)?;
            return Ok(scratch.logits);
        }

        let h = self.config.hidden_dim;
        let q_dim = self.config.num_heads * self.config.head_dim;
        let kv_dim = self.config.num_kv_heads * self.config.head_dim;
        let eps = self.config.rms_norm_eps_f32();

        // 1. Ingest embeddings for all B tokens
        let mut batch_hidden = vec![0.0f32; b * h];
        for (idx, &token_id) in tokens.iter().enumerate() {
            let tok_idx = (token_id as usize) % self.config.vocab_size;
            let hid = &mut batch_hidden[idx * h..(idx + 1) * h];
            if let Some(ref emb_tensor) = self.token_embd_tensor {
                emb_tensor.extract_row(tok_idx, hid);
            } else {
                let emb_offset = tok_idx * h;
                if emb_offset + h <= self.token_embedding.len() {
                    hid.copy_from_slice(&self.token_embedding[emb_offset..emb_offset + h]);
                } else {
                    hid.fill(0.0);
                }
            }

            if self.config.is_gemma {
                let scale = (h as f32).sqrt();
                for x in hid.iter_mut() {
                    *x *= scale;
                }
            }
        }

        // Pre-allocate batch working scratch buffers once
        let mut batch_norm = vec![0.0f32; b * h];
        let mut batch_q8 = vec![Vec::with_capacity(h / 256); b];
        for q8 in &mut batch_q8 {
            q8.resize(h / 256, oxide_quant::int_quant::BlockQ8_K::default());
        }

        let max_q_dim = self
            .layers
            .iter()
            .map(|l| l.q_proj.rows())
            .max()
            .unwrap_or(q_dim)
            .max(q_dim);
        let max_k_dim = self
            .layers
            .iter()
            .map(|l| l.k_proj.rows())
            .max()
            .unwrap_or(kv_dim)
            .max(kv_dim);
        let max_v_dim = self
            .layers
            .iter()
            .map(|l| l.v_proj.rows())
            .max()
            .unwrap_or(kv_dim)
            .max(kv_dim);
        let max_attn_out = self
            .layers
            .iter()
            .map(|l| l.o_proj.cols())
            .max()
            .unwrap_or(max_q_dim)
            .max(max_q_dim);

        let mut batch_q = vec![0.0f32; b * max_q_dim];
        let mut batch_k = vec![0.0f32; b * max_k_dim];
        let mut batch_v = vec![0.0f32; b * max_v_dim];
        let mut batch_attn_out = vec![0.0f32; b * max_attn_out];
        let mut batch_attn_q8 = vec![Vec::with_capacity(max_attn_out / 256 + 1); b];
        for q8 in &mut batch_attn_q8 {
            q8.resize(
                max_attn_out / 256 + 1,
                oxide_quant::int_quant::BlockQ8_K::default(),
            );
        }
        let mut batch_o_out = vec![0.0f32; b * h];

        let mut batch_ffn_norm = vec![0.0f32; b * h];
        let max_inter = self
            .layers
            .iter()
            .map(|l| l.gate_proj.rows())
            .max()
            .unwrap_or(self.config.intermediate_dim);
        let mut batch_gate = vec![0.0f32; b * max_inter];
        let mut batch_up = vec![0.0f32; b * max_inter];
        let mut batch_act = vec![0.0f32; b * max_inter];
        let mut batch_act_q8 = vec![Vec::with_capacity(max_inter / 256); b];
        for q8 in &mut batch_act_q8 {
            q8.resize(
                max_inter / 256,
                oxide_quant::int_quant::BlockQ8_K::default(),
            );
        }
        let mut batch_mlp_out = vec![0.0f32; b * h];

        // 2. Transformer Decoder Layers: Outer Loop = Layer, Inner Loop = Tokens
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if let Some(ref shortconv) = layer.shortconv {
                // RMSNorm for all B tokens
                for t in 0..b {
                    let hid_t = &batch_hidden[t * h..(t + 1) * h];
                    let norm_t = &mut batch_norm[t * h..(t + 1) * h];
                    Self::rms_norm(hid_t, &layer.attn_norm, norm_t, eps, self.config.is_gemma);
                }

                let mut batch_bcx = vec![0.0f32; b * 3 * h];
                let mut batch_u = vec![0.0f32; b * h];
                let mut batch_y = vec![0.0f32; b * h];

                if let Some(layer_cache) = kv_cache.get_mut(layer_idx) {
                    let k_size = if self.config.conv_l_cache > 0 {
                        self.config.conv_l_cache
                    } else {
                        7
                    };
                    let conv_state = layer_cache
                        .shortconv_state
                        .get_or_insert_with(|| crate::shortconv::ShortConv1DState::new(h, k_size));

                    shortconv.forward_prefill(
                        &batch_norm[..b * h],
                        b,
                        conv_state,
                        &mut batch_bcx,
                        &mut batch_u,
                        &mut batch_y,
                        &mut batch_o_out[..b * h],
                    );
                }

                // Post-attention norm (Gemma 2 / Nemotron / LFM3)
                if !layer.post_attn_norm.is_empty() && layer.post_attn_norm.len() >= h {
                    let mut tmp = [0.0f32; 4096];
                    if h <= tmp.len() {
                        for t in 0..b {
                            let o_t = &mut batch_o_out[t * h..(t + 1) * h];
                            tmp[..h].copy_from_slice(o_t);
                            Self::rms_norm(
                                &tmp[..h],
                                &layer.post_attn_norm[..h],
                                o_t,
                                eps,
                                self.config.is_gemma,
                            );
                        }
                    }
                }

                // Residual 1
                for t in 0..b {
                    let hid_t = &mut batch_hidden[t * h..(t + 1) * h];
                    let o_t = &batch_o_out[t * h..(t + 1) * h];
                    for i in 0..h {
                        hid_t[i] += o_t[i];
                    }
                }
            } else {
                let cur_q_dim = layer.q_proj.rows();
                let cur_k_dim = layer.k_proj.rows();
                let cur_v_dim = layer.v_proj.rows();

                if cur_q_dim > 0 && cur_k_dim > 0 && cur_v_dim > 0 {
                    let cur_heads = self.config.num_heads;
                    let cur_kv_heads = self.config.num_kv_heads;
                    let cur_head_dim = cur_q_dim
                        .checked_div(cur_heads)
                        .unwrap_or(self.config.head_dim);

                    let is_swa = cur_head_dim <= self.config.head_dim
                        && self.config.sliding_window.is_some();
                    let sliding_window = if is_swa {
                        self.config.sliding_window
                    } else {
                        None
                    };
                    let rope_engine = if cur_head_dim <= self.config.head_dim {
                        self.rope_swa.as_ref().unwrap_or(&self.rope)
                    } else {
                        &self.rope
                    };

                    // A. Attention RMSNorm & Q8 quantization for all B tokens
                    for t in 0..b {
                        let hid_t = &batch_hidden[t * h..(t + 1) * h];
                        let norm_t = &mut batch_norm[t * h..(t + 1) * h];
                        Self::rms_norm(hid_t, &layer.attn_norm, norm_t, eps, self.config.is_gemma);
                        oxide_quant::simd::quantize_row_q8_k(norm_t, &mut batch_q8[t]);
                    }

                    // B. Q, K, V Projections
                    for t in 0..b {
                        let norm_t = &batch_norm[t * h..(t + 1) * h];
                        let q_offset = t * max_q_dim;
                        let k_offset = t * max_k_dim;
                        let v_offset = t * max_v_dim;
                        let q_t = &mut batch_q[q_offset..q_offset + cur_q_dim];
                        let k_t = &mut batch_k[k_offset..k_offset + cur_k_dim];
                        let v_t = &mut batch_v[v_offset..v_offset + cur_v_dim];
                        QuantizedTensor::fused_gemv_3way(
                            &layer.q_proj,
                            q_t,
                            &layer.k_proj,
                            k_t,
                            &layer.v_proj,
                            v_t,
                            norm_t,
                            &mut batch_q8[t],
                        );
                    }

                    // Biases if present (Qwen2 / Qwen3)
                    if !layer.q_bias.is_empty() {
                        for t in 0..b {
                            let q_offset = t * max_q_dim;
                            let q_t = &mut batch_q[q_offset..q_offset + cur_q_dim];
                            for (q_val, &b_val) in q_t.iter_mut().zip(&layer.q_bias) {
                                *q_val += b_val;
                            }
                        }
                    }
                    if !layer.k_bias.is_empty() {
                        for t in 0..b {
                            let k_offset = t * max_k_dim;
                            let k_t = &mut batch_k[k_offset..k_offset + cur_k_dim];
                            for (k_val, &b_val) in k_t.iter_mut().zip(&layer.k_bias) {
                                *k_val += b_val;
                            }
                        }
                    }
                    if !layer.v_bias.is_empty() {
                        for t in 0..b {
                            let v_offset = t * max_v_dim;
                            let v_t = &mut batch_v[v_offset..v_offset + cur_v_dim];
                            for (v_val, &b_val) in v_t.iter_mut().zip(&layer.v_bias) {
                                *v_val += b_val;
                            }
                        }
                    }

                    if layer_idx == 0 && std::env::var("OXIDE_DEBUG_LAYER").is_ok() {
                        let t0 = 0;
                        let q_off = t0 * max_q_dim;
                        let k_off = t0 * max_k_dim;
                        let v_off = t0 * max_v_dim;
                        eprintln!(
                            "[CPU L0 PREFILL t0] cur_head_dim: {}, cur_heads: {}, cur_kv_heads: {}, rope_head_dim: {}",
                            cur_head_dim, cur_heads, cur_kv_heads, rope_engine.config.head_dim
                        );
                        eprintln!(
                            "[CPU L0 PREFILL t0] q_after_bias: {:?}",
                            &batch_q[q_off..q_off + 4]
                        );
                        eprintln!(
                            "[CPU L0 PREFILL t0] k_after_bias: {:?}",
                            &batch_k[k_off..k_off + 4]
                        );
                        eprintln!(
                            "[CPU L0 PREFILL t0] v_after_bias: {:?}",
                            &batch_v[v_off..v_off + 4]
                        );
                    }

                    // Attn Q/K norm if present
                    let hd = cur_head_dim;
                    if !layer.attn_q_norm.is_empty() && layer.attn_q_norm.len() >= hd {
                        let mut tmp = [0.0f32; 512];
                        if hd <= tmp.len() {
                            for t in 0..b {
                                let q_offset = t * max_q_dim;
                                let q_t = &mut batch_q[q_offset..q_offset + cur_q_dim];
                                for head in 0..cur_heads {
                                    let start = head * hd;
                                    let end = start + hd;
                                    if end <= q_t.len() {
                                        tmp[..hd].copy_from_slice(&q_t[start..end]);
                                        Self::rms_norm(
                                            &tmp[..hd],
                                            &layer.attn_q_norm[..hd],
                                            &mut q_t[start..end],
                                            eps,
                                            false,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    if !layer.attn_k_norm.is_empty() && layer.attn_k_norm.len() >= hd {
                        let mut tmp = [0.0f32; 512];
                        if hd <= tmp.len() {
                            for t in 0..b {
                                let k_offset = t * max_k_dim;
                                let k_t = &mut batch_k[k_offset..k_offset + cur_k_dim];
                                for kv_head in 0..cur_kv_heads {
                                    let start = kv_head * hd;
                                    let end = start + hd;
                                    if end <= k_t.len() {
                                        tmp[..hd].copy_from_slice(&k_t[start..end]);
                                        Self::rms_norm(
                                            &tmp[..hd],
                                            &layer.attn_k_norm[..hd],
                                            &mut k_t[start..end],
                                            eps,
                                            false,
                                        );
                                    }
                                }
                            }
                        }
                    }

                    // C. RoPE, KV-Cache append & Attention calculation sequentially per token
                    for t in 0..b {
                        let pos = start_position + t;
                        let q_offset = t * max_q_dim;
                        let k_offset = t * max_k_dim;
                        let v_offset = t * max_v_dim;
                        let attn_offset = t * max_attn_out;
                        let q_t = &mut batch_q[q_offset..q_offset + cur_q_dim];
                        let k_t = &mut batch_k[k_offset..k_offset + cur_k_dim];
                        let v_t = &batch_v[v_offset..v_offset + cur_v_dim];

                        for head_idx in 0..cur_heads {
                            let start = head_idx * cur_head_dim;
                            let end = start + cur_head_dim;
                            if end <= q_t.len() {
                                rope_engine.apply_rotary_in_place(&mut q_t[start..end], pos);
                            }
                        }
                        for kv_head_idx in 0..cur_kv_heads {
                            let start = kv_head_idx * cur_head_dim;
                            let end = start + cur_head_dim;
                            if end <= k_t.len() {
                                rope_engine.apply_rotary_in_place(&mut k_t[start..end], pos);
                            }
                        }

                        if let Some(layer_cache) = kv_cache.get_mut(layer_idx) {
                            layer_cache.append_kv(&k_t[..cur_k_dim], &v_t[..cur_v_dim]);
                        }

                        let context_len = pos + 1;
                        let (k_buf, v_buf) = if let Some(layer_cache) = kv_cache.get(layer_idx) {
                            (&layer_cache.k[..], &layer_cache.v[..])
                        } else {
                            (&k_t[..cur_k_dim], &v_t[..cur_v_dim])
                        };

                        let attn_out_t = &mut batch_attn_out[attn_offset..attn_offset + cur_q_dim];
                        for head in 0..cur_heads {
                            let q_start = head * cur_head_dim;
                            let q_slice = &q_t[q_start..q_start + cur_head_dim];
                            let out_slice = &mut attn_out_t[q_start..q_start + cur_head_dim];

                            let kv_head = head / (cur_heads / cur_kv_heads.max(1)).max(1);

                            self.flash_attn.forward_decode_gqa_dyn(
                                q_slice,
                                k_buf,
                                v_buf,
                                kv_head,
                                cur_kv_heads,
                                cur_head_dim,
                                context_len,
                                sliding_window,
                                out_slice,
                            );
                        }

                        // LFM3 per-head sigmoid attention gate if present
                        if let Some(ref attn_gate) = layer.attn_gate {
                            let mut gate_buf = [0.0f32; 128];
                            if cur_heads <= gate_buf.len() {
                                let norm_t = &batch_norm[t * h..(t + 1) * h];
                                attn_gate.gemv(norm_t, &mut gate_buf[..cur_heads]);
                                for head in 0..cur_heads {
                                    let g = 1.0 / (1.0 + (-gate_buf[head]).exp());
                                    let start = head * cur_head_dim;
                                    for val in &mut attn_out_t[start..start + cur_head_dim] {
                                        *val *= g;
                                    }
                                }
                            }
                        }
                    }

                    // D. Output Projection O_proj
                    let o_in_dim = layer.o_proj.cols().min(cur_q_dim);
                    for t in 0..b {
                        let attn_offset = t * max_attn_out;
                        let attn_t = &batch_attn_out[attn_offset..attn_offset + o_in_dim];
                        oxide_quant::simd::quantize_row_q8_k(attn_t, &mut batch_attn_q8[t]);
                        let o_t = &mut batch_o_out[t * h..(t + 1) * h];
                        layer
                            .o_proj
                            .gemv_with_q8_k_act(&batch_attn_q8[t], attn_t, o_t);
                    }

                    if layer_idx == 0 && std::env::var("OXIDE_DEBUG_LAYER").is_ok() {
                        let last_t = b - 1;
                        let a_off = last_t * max_attn_out;
                        eprintln!(
                            "[CPU L0 PREFILL] attn_out: {:?}",
                            &batch_attn_out[a_off..a_off + 4]
                        );
                    }

                    // Post-attention norm (Gemma 2 / Nemotron)
                    if !layer.post_attn_norm.is_empty() && layer.post_attn_norm.len() >= h {
                        let mut tmp = [0.0f32; 4096];
                        if h <= tmp.len() {
                            for t in 0..b {
                                let o_t = &mut batch_o_out[t * h..(t + 1) * h];
                                tmp[..h].copy_from_slice(o_t);
                                Self::rms_norm(
                                    &tmp[..h],
                                    &layer.post_attn_norm[..h],
                                    o_t,
                                    eps,
                                    self.config.is_gemma,
                                );
                            }
                        }
                    }

                    // Residual 1
                    for t in 0..b {
                        let hid_t = &mut batch_hidden[t * h..(t + 1) * h];
                        let o_t = &batch_o_out[t * h..(t + 1) * h];
                        for i in 0..h {
                            hid_t[i] += o_t[i];
                        }
                    }

                    if layer_idx == 0 && std::env::var("OXIDE_DEBUG_LAYER").is_ok() {
                        let last_t = b - 1;
                        eprintln!(
                            "[CPU L0 PREFILL] hid_after_attn: {:?}",
                            &batch_hidden[last_t * h..last_t * h + 4]
                        );
                    }
                }
            }

            // E. FFN Projections
            let cur_inter = layer.gate_proj.rows();
            if cur_inter > 0 && layer.up_proj.rows() > 0 && layer.down_proj.rows() > 0 {
                let d_cols = layer.down_proj.cols().min(cur_inter);
                for t in 0..b {
                    let hid_t = &batch_hidden[t * h..(t + 1) * h];
                    let ffn_norm_t = &mut batch_ffn_norm[t * h..(t + 1) * h];
                    Self::rms_norm(
                        hid_t,
                        &layer.ffn_norm,
                        ffn_norm_t,
                        eps,
                        self.config.is_gemma,
                    );

                    let gate_t = &mut batch_gate[t * cur_inter..(t + 1) * cur_inter];
                    let up_t = &mut batch_up[t * cur_inter..(t + 1) * cur_inter];
                    let act_t = &mut batch_act[t * cur_inter..(t + 1) * cur_inter];

                    let swiglu_fused = QuantizedTensor::fused_gemv_2way(
                        &layer.gate_proj,
                        gate_t,
                        &layer.up_proj,
                        up_t,
                        ffn_norm_t,
                        &mut batch_q8[t],
                        Some((act_t, self.config.is_gemma)),
                    );

                    if !swiglu_fused {
                        if self.config.is_gemma {
                            const SQRT_2_OVER_PI: f32 = 0.797_884_6;
                            for i in 0..cur_inter {
                                let g = gate_t[i];
                                let inner = SQRT_2_OVER_PI * (g + 0.044_715 * g * g * g);
                                let gelu_g = 0.5 * g * (1.0 + inner.tanh());
                                act_t[i] = gelu_g * up_t[i];
                            }
                        } else {
                            oxide_quant::simd::swiglu_f32(gate_t, up_t, act_t);
                        }
                    }

                    oxide_quant::simd::quantize_row_q8_k(&act_t[..d_cols], &mut batch_act_q8[t]);
                    let mlp_t = &mut batch_mlp_out[t * h..(t + 1) * h];
                    layer
                        .down_proj
                        .gemv_with_q8_k_act(&batch_act_q8[t], &act_t[..d_cols], mlp_t);
                }

                // Post-FFN norm (Gemma 2 / Nemotron)
                if !layer.post_ffn_norm.is_empty() && layer.post_ffn_norm.len() >= h {
                    let mut tmp = [0.0f32; 4096];
                    if h <= tmp.len() {
                        for t in 0..b {
                            let mlp_t = &mut batch_mlp_out[t * h..(t + 1) * h];
                            tmp[..h].copy_from_slice(mlp_t);
                            Self::rms_norm(
                                &tmp[..h],
                                &layer.post_ffn_norm[..h],
                                mlp_t,
                                eps,
                                self.config.is_gemma,
                            );
                        }
                    }
                }

                // Residual 2
                for t in 0..b {
                    let hid_t = &mut batch_hidden[t * h..(t + 1) * h];
                    let mlp_t = &batch_mlp_out[t * h..(t + 1) * h];
                    for i in 0..h {
                        hid_t[i] += mlp_t[i];
                    }
                }
            }

            // Layer scalar output scale (Gemma 4 / Nemotron)
            if let Some(scale) = layer.layer_output_scale {
                for t in 0..b {
                    let hid_t = &mut batch_hidden[t * h..(t + 1) * h];
                    for x in hid_t.iter_mut() {
                        *x *= scale;
                    }
                }
            }
        }

        // 3. Final RMSNorm and LM Head Evaluation on ONLY the last token
        let last_hidden = &batch_hidden[(b - 1) * h..b * h];
        let mut final_norm = vec![0.0f32; h];
        Self::rms_norm(
            last_hidden,
            &self.output_norm,
            &mut final_norm,
            eps,
            self.config.is_gemma,
        );

        let mut logits = vec![0.0f32; self.config.vocab_size];
        self.lm_head.gemv(&final_norm, &mut logits);

        if let Some(softcap) = self.config.final_logit_softcapping_f32() {
            for logit in &mut logits {
                *logit = softcap * (*logit / softcap).tanh();
            }
        }

        Ok(logits)
    }

    #[inline(always)]
    fn rms_norm(input: &[f32], weight: &[f32], output: &mut [f32], eps: f32, is_gemma: bool) {
        if is_gemma {
            oxide_quant::simd::rmsnorm_f32_offset(input, weight, output, eps);
        } else {
            oxide_quant::simd::rmsnorm_f32(input, weight, output, eps);
        }
    }
}

/// Pre-allocated reusable execution buffers across transformer layers.
#[derive(Debug, Clone)]
pub struct Llama3ScratchBuffers {
    pub hidden: Vec<f32>,
    pub norm_hidden: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub o_proj_out: Vec<f32>,
    pub ffn_norm_hidden: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub activated: Vec<f32>,
    pub mlp_out: Vec<f32>,
    pub final_norm: Vec<f32>,
    pub logits: Vec<f32>,
    pub q8_k_act: Vec<oxide_quant::int_quant::BlockQ8_K>,
    pub q8_k_ffn_act: Vec<oxide_quant::int_quant::BlockQ8_K>,
    pub shortconv_bcx: Vec<f32>,
    pub shortconv_u: Vec<f32>,
    pub shortconv_y: Vec<f32>,
}

impl Llama3ScratchBuffers {
    #[must_use]
    pub fn new(config: &Llama3Config) -> Self {
        let h = config.hidden_dim;
        let max_hd = config.max_head_dim();
        let q_dim = config.num_heads * max_hd;
        let kv_dim = config.num_kv_heads * max_hd;
        let inter = config.intermediate_dim;
        let v = config.vocab_size;

        Self {
            hidden: vec![0.0; h],
            norm_hidden: vec![0.0; h],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn_out: vec![0.0; q_dim],
            o_proj_out: vec![0.0; h],
            ffn_norm_hidden: vec![0.0; h],
            gate: vec![0.0; inter],
            up: vec![0.0; inter],
            activated: vec![0.0; inter],
            mlp_out: vec![0.0; h],
            final_norm: vec![0.0; h],
            logits: vec![0.0; v],
            q8_k_act: Vec::with_capacity(h.div_ceil(256)),
            q8_k_ffn_act: Vec::with_capacity(inter.max(h).div_ceil(256)),
            shortconv_bcx: vec![0.0; if config.is_lfm3 { 3 * h } else { 0 }],
            shortconv_u: vec![0.0; if config.is_lfm3 { h } else { 0 }],
            shortconv_y: vec![0.0; if config.is_lfm3 { h } else { 0 }],
        }
    }
}

#[cfg(test)]
mod tests_size {
    use super::*;

    #[test]
    fn test_print_sizes() {
        println!(
            "BlockQ4_K size: {}",
            std::mem::size_of::<oxide_quant::BlockQ4_K>()
        );
        println!(
            "BlockQ6_K size: {}",
            std::mem::size_of::<oxide_quant::BlockQ6_K>()
        );
        println!(
            "QuantizedTensor size: {}",
            std::mem::size_of::<QuantizedTensor>()
        );
    }
}
