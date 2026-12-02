//! Zero-allocation GGUF and Byte-Level BPE Tokenizer Engine.
//!
//! Provides bidirectional token encoding (text -> tokens) and decoding (tokens -> text)
//! directly from GGUF container metadata (`tokenizer.ggml.tokens`, `tokenizer.ggml.merges`,
//! `tokenizer.ggml.scores`, and `tokenizer.ggml.token_type`), with zero unnecessary allocations
//! and fallback to byte UTF-8 representation.

use crate::formats::{GgufFile, GgufValue};
use std::collections::HashMap;

/// High-performance GGUF Vocabulary and Tokenizer.
#[derive(Debug, Clone)]
pub struct GgufTokenizer {
    /// Token ID to token string mapping.
    pub id_to_token: Vec<String>,
    /// Token string to Token ID fast lookup map.
    pub token_to_id: HashMap<String, u32>,
    /// BPE merge ranks for pairs of token strings: (left, right) -> rank.
    pub merges: HashMap<(String, String), usize>,
    /// Special tokens IDs (BOS, EOS, UNK, PAD, etc.).
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
    pub unk_id: Option<u32>,
    pub pad_id: Option<u32>,
    pub add_bos_token: bool,
    pub special_tokens: Vec<String>,
}

impl Default for GgufTokenizer {
    fn default() -> Self {
        Self::new_ascii_fallback()
    }
}

impl GgufTokenizer {
    /// Creates a fallback ASCII / Byte Tokenizer where token IDs match byte values.
    #[must_use]
    pub fn new_ascii_fallback() -> Self {
        let mut id_to_token = Vec::with_capacity(256);
        let mut token_to_id = HashMap::with_capacity(256);

        for b in 0..=255u8 {
            let s = if b.is_ascii_graphic() || b == b' ' {
                (b as char).to_string()
            } else {
                format!("<0x{b:02X}>")
            };
            token_to_id.insert(s.clone(), u32::from(b));
            id_to_token.push(s);
        }

        Self {
            id_to_token,
            token_to_id,
            merges: HashMap::new(),
            bos_id: Some(1),
            eos_id: Some(2),
            unk_id: Some(0),
            pad_id: None,
            add_bos_token: true,
            special_tokens: Vec::new(),
        }
    }

    /// Construct tokenizer directly from a parsed GgufFile metadata.
    #[must_use]
    pub fn from_gguf(gguf: &GgufFile) -> Self {
        let mut id_to_token = Vec::new();
        let mut token_to_id = HashMap::new();

        // 1. Extract vocabulary tokens from tokenizer.ggml.tokens
        if let Some(GgufValue::Array(tokens_arr)) = gguf.metadata.get("tokenizer.ggml.tokens") {
            id_to_token.reserve(tokens_arr.len());
            token_to_id.reserve(tokens_arr.len());

            for (idx, val) in tokens_arr.iter().enumerate() {
                if let GgufValue::String(s) = val {
                    id_to_token.push(s.clone());
                    token_to_id.insert(s.clone(), idx as u32);
                }
            }
        }

        // If no tokens found in GGUF, fallback to ASCII table
        if id_to_token.is_empty() {
            return Self::new_ascii_fallback();
        }

        // 2. Extract BPE merges from tokenizer.ggml.merges
        let mut merges = HashMap::new();
        if let Some(GgufValue::Array(merges_arr)) = gguf.metadata.get("tokenizer.ggml.merges") {
            for (rank, val) in merges_arr.iter().enumerate() {
                if let GgufValue::String(s) = val
                    && let Some((left, right)) = s.split_once(' ')
                {
                    merges.insert((left.to_string(), right.to_string()), rank);
                }
            }
        }

        // 3. Extract special tokens
        let bos_id = gguf.get_u32("tokenizer.ggml.bos_token_id");
        let eos_id = gguf.get_u32("tokenizer.ggml.eos_token_id");
        let unk_id = gguf.get_u32("tokenizer.ggml.unknown_token_id");
        let pad_id = gguf.get_u32("tokenizer.ggml.padding_token_id");
        let add_bos_token = gguf
            .get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or_else(|| {
                // If the model is ChatML / Qwen, default add_bos_token is false
                !token_to_id.contains_key("<|im_start|>")
            });

        let mut special_tokens: Vec<String> = Vec::new();
        if let Some(GgufValue::Array(types_arr)) = gguf.metadata.get("tokenizer.ggml.token_type") {
            for (idx, val) in types_arr.iter().enumerate() {
                let is_special = match val {
                    GgufValue::Int32(t) => *t == 3 || *t == 4,
                    GgufValue::Uint32(t) => *t == 3 || *t == 4,
                    _ => false,
                };
                if is_special
                    && let Some(s) = id_to_token.get(idx)
                    && !s.starts_with("<0x")
                    && s.len() > 1
                {
                    special_tokens.push(s.clone());
                }
            }
        }

        // Guarantee all <|...|>, <tool_...>, <s>, </s>, etc. are registered
        for s in &id_to_token {
            if ((s.starts_with("<|") && s.ends_with("|>"))
                || (s.starts_with("<tool_") && s.ends_with('>'))
                || s == "<s>"
                || s == "</s>"
                || s == "<unk>"
                || s == "<pad>")
                && !special_tokens.contains(s)
            {
                special_tokens.push(s.clone());
            }
        }

        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.len()));

        Self {
            id_to_token,
            token_to_id,
            merges,
            bos_id,
            eos_id,
            unk_id,
            pad_id,
            add_bos_token,
            special_tokens,
        }
    }

    /// Decode a sequence of token IDs back into human-readable text.
    #[must_use]
    pub fn is_stop_token(&self, token_id: u32) -> bool {
        if Some(token_id) == self.eos_id {
            return true;
        }
        if let Some(tok_str) = self.id_to_token.get(token_id as usize) {
            let s = tok_str.as_str();
            if s == "<|endoftext|>"
                || s == "<|im_end|>"
                || s == "<|eot_id|>"
                || s == "<end_of_turn>"
                || s == "<eos>"
                || s == "</s>"
            {
                return true;
            }
        }
        token_id == 2
            || token_id == 128_001
            || token_id == 128_008
            || token_id == 128_009
            || token_id == 151_643
            || token_id == 151_645
    }

    /// Decode a sequence of token IDs back into human-readable text.
    #[must_use]
    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut text = String::new();
        for &tok in tokens {
            let tok_idx = tok as usize;
            if let Some(tok_str) = self.id_to_token.get(tok_idx) {
                // Handle SentencePiece (' ', U+2581) and GPT-2 / Qwen byte BPE ('Ġ' -> ' ', 'Ċ' -> '\n')
                let cleaned = tok_str
                    .replace(['\u{2581}', '\u{0120}'], " ")
                    .replace('\u{010A}', "\n")
                    .replace('\u{0109}', "\t")
                    .replace('\u{010D}', "\r");

                // Handle hex byte tokens <0xHH>
                if cleaned.starts_with("<0x")
                    && cleaned.ends_with('>')
                    && cleaned.len() == 6
                    && let Ok(byte_val) = u8::from_str_radix(&cleaned[3..5], 16)
                {
                    text.push(byte_val as char);
                    continue;
                }
                text.push_str(&cleaned);
            } else if tok < 256 {
                text.push((tok as u8) as char);
            }
        }
        text
    }

    /// Decode a single token ID into a string slice or owned representation.
    #[must_use]
    pub fn decode_token(&self, token_id: u32) -> String {
        if let Some(tok_str) = self.id_to_token.get(token_id as usize) {
            let cleaned = tok_str
                .replace(['\u{2581}', '\u{0120}'], " ")
                .replace('\u{010A}', "\n")
                .replace('\u{0109}', "\t")
                .replace('\u{010D}', "\r");
            if cleaned.starts_with("<0x")
                && cleaned.ends_with('>')
                && cleaned.len() == 6
                && let Ok(byte_val) = u8::from_str_radix(&cleaned[3..5], 16)
            {
                return (byte_val as char).to_string();
            }
            cleaned
        } else if token_id < 256 {
            ((token_id as u8) as char).to_string()
        } else {
            format!("<tok_{token_id}>")
        }
    }

    /// Encode normal text without special tokens.
    fn encode_normal(&self, text: &str, tokens: &mut Vec<u32>, is_gpt2: bool) {
        if text.is_empty() {
            return;
        }
        if !self.merges.is_empty() {
            let normalized = if !is_gpt2 {
                let s = text.replace(' ', "\u{2581}");
                if !s.starts_with('\u{2581}') && !text.starts_with('\n') {
                    format!("\u{2581}{s}")
                } else {
                    s
                }
            } else {
                text.replace(' ', "\u{0120}")
                    .replace('\n', "\u{010A}")
                    .replace('\t', "\u{0109}")
                    .replace('\r', "\u{010D}")
            };

            let mut pieces: Vec<String> = normalized.chars().map(|c| c.to_string()).collect();
            loop {
                if pieces.len() < 2 {
                    break;
                }
                let mut best_rank = usize::MAX;
                let mut best_idx = None;
                for idx in 0..(pieces.len() - 1) {
                    if let Some(&rank) = self
                        .merges
                        .get(&(pieces[idx].clone(), pieces[idx + 1].clone()))
                        && rank < best_rank
                    {
                        best_rank = rank;
                        best_idx = Some(idx);
                    }
                }
                if let Some(idx) = best_idx {
                    let merged = format!("{}{}", pieces[idx], pieces[idx + 1]);
                    pieces[idx] = merged;
                    pieces.remove(idx + 1);
                } else {
                    break;
                }
            }

            for piece in pieces {
                if let Some(&id) = self.token_to_id.get(&piece) {
                    tokens.push(id);
                } else {
                    for &b in piece.as_bytes() {
                        let hex_tok = format!("<0x{b:02X}>");
                        if let Some(&id) = self.token_to_id.get(&hex_tok) {
                            tokens.push(id);
                        } else if let Some(&id) = self.token_to_id.get(&(b as char).to_string()) {
                            tokens.push(id);
                        } else if let Some(unk) = self.unk_id {
                            tokens.push(unk);
                        } else {
                            tokens.push(u32::from(b));
                        }
                    }
                }
            }
            return;
        }
        let bytes = text.as_bytes();
        let mut i = 0;

        while i < bytes.len() {
            let max_len = (bytes.len() - i).min(64);
            let mut matched = false;

            // 1. Try exact longest matching substring from current position.
            // For SentencePiece/Gemma (!is_gpt2), check \u{2581}-normalized/prefixed tokens BEFORE raw
            // substring so leading-space words ("What", " is") map to "▁What"/"▁is" instead of
            // splitting into standalone "▁" (245237) + "is".
            for len in (1..=max_len).rev() {
                if let Ok(sub) = std::str::from_utf8(&bytes[i..i + len]) {
                    if !is_gpt2 {
                        // SentencePiece with spaces replaced by \u{2581} (e.g. " is" -> "▁is")
                        let sp_sub = sub.replace(' ', "\u{2581}");
                        if let Some(&id) = self.token_to_id.get(&sp_sub) {
                            tokens.push(id);
                            i += len;
                            matched = true;
                            break;
                        }
                        // SentencePiece leading underscore prefix (e.g. first word "What" -> "▁What")
                        if !sub.starts_with(' ') {
                            let sp_prefixed = format!("\u{2581}{sp_sub}");
                            if let Some(&id) = self.token_to_id.get(&sp_prefixed) {
                                tokens.push(id);
                                i += len;
                                matched = true;
                                break;
                            }
                        }
                    } else {
                        // GPT-2 / Qwen byte BPE mapping
                        let gpt2_sub = sub
                            .replace(' ', "\u{0120}")
                            .replace('\n', "\u{010A}")
                            .replace('\t', "\u{0109}")
                            .replace('\r', "\u{010D}");
                        if let Some(&id) = self.token_to_id.get(&gpt2_sub) {
                            tokens.push(id);
                            i += len;
                            matched = true;
                            break;
                        }
                    }
                    if let Some(&id) = self.token_to_id.get(sub) {
                        tokens.push(id);
                        i += len;
                        matched = true;
                        break;
                    }
                }
            }

            if !matched {
                // 5. Fallback to single byte
                let b = bytes[i];
                let hex_tok = format!("<0x{b:02X}>");
                if let Some(&id) = self.token_to_id.get(&hex_tok) {
                    tokens.push(id);
                } else if b == b' '
                    && !is_gpt2
                    && let Some(&id) = self.token_to_id.get("\u{2581}")
                {
                    tokens.push(id);
                } else if b == b' '
                    && is_gpt2
                    && let Some(&id) = self.token_to_id.get("\u{0120}")
                {
                    tokens.push(id);
                } else if b == b'\n'
                    && let Some(&id) = self.token_to_id.get("\u{010A}")
                {
                    tokens.push(id);
                } else if let Some(&id) = self.token_to_id.get(&(b as char).to_string()) {
                    tokens.push(id);
                } else if let Some(unk) = self.unk_id {
                    tokens.push(unk);
                } else {
                    tokens.push(u32::from(b));
                }
                i += 1;
            }
        }
    }

    /// Encode input text into a sequence of token IDs using vocabulary lookup and BPE merging.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }

        let is_gpt2 =
            self.token_to_id.contains_key("<|im_start|>") || self.token_to_id.contains_key("Ġ");
        let mut tokens = Vec::new();

        if self.special_tokens.is_empty() {
            self.encode_normal(text, &mut tokens, is_gpt2);
            return tokens;
        }

        let mut rem = text;
        while !rem.is_empty() {
            // Find earliest occurrence of any special token
            let mut earliest: Option<(usize, &str)> = None;
            for spec in &self.special_tokens {
                if let Some(pos) = rem.find(spec.as_str()) {
                    match earliest {
                        None => earliest = Some((pos, spec.as_str())),
                        Some((cur_pos, cur_spec)) => {
                            if pos < cur_pos || (pos == cur_pos && spec.len() > cur_spec.len()) {
                                earliest = Some((pos, spec.as_str()));
                            }
                        }
                    }
                }
            }

            if let Some((pos, spec)) = earliest {
                if pos > 0 {
                    self.encode_normal(&rem[..pos], &mut tokens, is_gpt2);
                }
                if let Some(&id) = self.token_to_id.get(spec) {
                    tokens.push(id);
                }
                rem = &rem[pos + spec.len()..];
            } else {
                self.encode_normal(rem, &mut tokens, is_gpt2);
                break;
            }
        }

        tokens
    }

    /// Returns the vocabulary size.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bpe_merges_sentencepiece_space_handling() {
        let mut tok = GgufTokenizer::new_ascii_fallback();
        let vocab = [
            "<unk>", "▁", "W", "h", "a", "t", "i", "s", "▁W", "▁Wh", "▁Wha", "▁What", "▁i", "▁is",
        ];
        tok.id_to_token = vocab.iter().map(|s| (*s).to_string()).collect();
        tok.token_to_id = vocab
            .iter()
            .enumerate()
            .map(|(i, s)| ((*s).to_string(), i as u32))
            .collect();
        let merge_pairs = [
            ("▁", "W"),
            ("▁W", "h"),
            ("▁Wh", "a"),
            ("▁Wha", "t"),
            ("▁", "i"),
            ("▁i", "s"),
        ];
        for (rank, (l, r)) in merge_pairs.iter().enumerate() {
            tok.merges
                .insert(((*l).to_string(), (*r).to_string()), rank);
        }

        let ids = tok.encode("What is");
        assert_eq!(ids, vec![11, 13], "Expected [▁What, ▁is], got {ids:?}");
    }
}
