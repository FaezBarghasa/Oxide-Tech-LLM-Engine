# Verified Hardware Proof Ledger (`oxide-cli` v0.7.0)

All measurements below were captured directly on physical hardware with `--greedy` sampling.

## Test Hardware
- **CPU**: AMD Ryzen 7 7745HX (8 Cores / 16 Threads)
- **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB VRAM, Driver `595.104.02`)

## Reproducibility Commands
```bash
export PATH="/usr/local/cuda/bin:$PATH"
cargo build --release -p oxide-cli
cargo test -p oxide-core -p oxide-quant -p oxide-models --lib
./scripts/bench_proof.sh
```

## Observed Results

| Model | Backend | TTFT | Decode Speed | CUDA Graph | Observed Output / Behavior |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | CUDA | `10.06 ms` (`1,491.39 tok/s`) | `397.95 tok/s` | `id=1, nodes=246` | **PASS**: `"The capital of France is Paris."` |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | CPU | `288.26 ms` (`52.04 tok/s`) | `88.14 tok/s` | — | **PASS**: `"The capital of France is Paris."` |
| `Huihui-Qwen3-8B-abliterated-v2.Q4_K_M.gguf` | CUDA | `154.26 ms` (`97.24 tok/s`) | `41.60 tok/s` | `id=1, nodes=330` | **PASS**: `"<think>\nOkay, the user is asking for the capital of France. Let me"` |
| `gemma-4-e2b-it.Q8_0.gguf` | CUDA | `46.13 ms` (`303.48 tok/s`) | `83.71 tok/s` | — | **VRAM OK / WIP**: All 35 layers fit in 8 GB physical VRAM; tokenizer/coherence WIP |
| `LFM3-1.7B-Q4_K_M.gguf` | CUDA | — | — | — | **Explicit Unsupported**: `BackendError("CUDA backend does not yet support non-attention hybrid layers (ShortConv/GDN) at layer 0; use --backend cpu")` |

## Unit Test Suite
- `cargo test -p oxide-core -p oxide-quant -p oxide-models --lib`: **69/69 passed** (`9` `oxide-core`, `24` `oxide-models`, `36` `oxide-quant`).
