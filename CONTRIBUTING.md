# Contributing to Oxide-Tech-LLM-Engine

Thank you for contributing! `Oxide-Tech-LLM-Engine` is a pure-Rust (2024 Edition) bare-metal LLM inference engine dual-licensed under **AGPL-3.0-or-later OR GPL-3.0-or-later**.

## Engineering Invariants
1. **Zero-Allocation Hot Paths**: No heap allocations inside decode loops.
2. **No Silent Stubs**: Unsupported hardware/layer combinations must return an explicit `EngineError`, never silently skip execution.
3. **Scalar Parity**: Every SIMD (`oxide-quant`) or GPU (`oxide-backend-cuda`) kernel must include a unit test verifying parity against scalar/FP32.

## Local Verification
```bash
cargo fmt --check
cargo clippy -p oxide-core -p oxide-quant -p oxide-models -- -D warnings
cargo test -p oxide-core -p oxide-quant -p oxide-models --lib
```

## Good First Issues
- Implement native CUDA `ShortConv1D` kernel for `LFM3-1.7B` (`oxide-backend-cuda`).
- Add AVX-512 VNNI 512-bit ZMM `Q4_K × Q8_K` kernel with scalar parity test (`oxide-quant`).
- Expand `GgufTokenizer` BPE/Unigram coverage tests (`oxide-models`).
