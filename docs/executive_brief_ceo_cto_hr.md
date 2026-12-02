# Executive Brief: Oxide-Tech-LLM-Engine (CEO, CTO & HR Evaluation)

> **Author**: Faez Barghasa — Systems Engineer · Infrastructure Engineer · GTM Engineer  
> **Repository**: `Oxide-Tech-LLM-Engine` v0.7.0 (Rust 2024 Edition)  
> **License**: Dual-licensed `AGPL-3.0-or-later OR GPL-3.0-or-later` + Commercial Licensing (`faez.barghasa.org@gmail.com`)  
> **Every number below is directly measured on physical hardware and reproducible via [`scripts/bench_proof.sh`](../scripts/bench_proof.sh).**

---

## 1. For the CEO & Commercial Buyers: Cost, Risk & Monetization

- **Lower Infrastructure TCO**: Running an 8B parameter model (`Huihui-Qwen3-8B-abliterated-v2.Q4_K_M.gguf`, 4.7 GB) on a commodity **8 GB RTX 4060 Laptop GPU** achieves **41.60 tok/s decode** (`154.26 ms` TTFT) in a single compiled Rust binary—eliminating Python, PyTorch, and multi-gigabyte container overhead.
- **Zero Vendor Lock-In & Air-Gapped Ready**: Pure Rust + CUDA C kernels with `mmap` GGUF loading; deploys as a standalone binary for on-premise, edge, or air-gapped environments.
- **Proven Dual-License Business Model**: `AGPL-3.0-or-later OR GPL-3.0-or-later` protects open-source contributions while requiring commercial licenses for closed-source SaaS APIs (`oxide-server`) and proprietary edge appliances.

---

## 2. For the CTO & Principal Systems Architect: Architecture & Hard Proof

- **Bare-Metal Rust + Custom CUDA Kernels**:
  - Custom warp-level quantized GEMV (`mmvq_q4_k`, `mmvq_q8_0`, `mmvq_q5_0`, `mmvq_q6_k`), `fused_rmsnorm_q8_1`, and **CUDA Graph capture** (`246` nodes on Qwen2.5-0.5B, `330` nodes on Qwen3-8B).
  - **VRAM Capacity Discipline**: `configure_model` caps prefill scratch at `MAX_PREFILL_CHUNK = 1024`, and `CudaDeviceBuffer::allocate` reserves 256 MB of physical VRAM before `cudaMallocManaged` fallback with stream synchronization on managed host copies.
- **CPU SIMD & Cross-Backend Parity**:
  - Zen 4 AVX2/AVX-512 SIMD kernels achieve **88.14 tok/s decode** on `qwen2.5-0.5b-instruct-q4_k_m.gguf` with identical greedy output (`"The capital of France is Paris."`) to CUDA (**397.95 tok/s**).
- **Fail-Loudly Engineering Discipline**:
  - Unsupported hybrid layers (`ShortConv`/`GDN` on CUDA for `LFM3-1.7B`) return an explicit `EngineError::BackendError` rather than silently producing corrupted activations.
- **Automated Verification**:
  - `cargo check -p oxide-core -p oxide-quant -p oxide-models -p oxide-engine` passes cleanly.
  - `cargo test -p oxide-core -p oxide-quant -p oxide-models --lib`: **69/69 unit tests passing** (`9` core, `24` models including BPE merge tests, `36` quant/SIMD parity).
  - GitHub Actions CI configured in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml).

---

## 3. For HR & Engineering Leadership: Systems + Infra + GTM Profile

| Pillar | Concrete Evidence in This Repository |
| :--- | :--- |
| **Systems Engineering** | 20+ crate Rust 2024 workspace; custom CUDA C kernels & FFI; x86_64 AVX2/AVX-512 SIMD dot products; zero-copy `mmap` GGUF parser & BPE tokenizer. |
| **Infrastructure Engineering** | VRAM budget planning & UVM failover; CUDA Graph capture; OpenAI-compatible `oxide-server`; CI & reproducible benchmark harness ([`scripts/bench_proof.sh`](../scripts/bench_proof.sh)). |
| **GTM Engineering** | Dual `AGPL-3.0 / GPL-3.0 + Commercial` licensing strategy; transparent hardware support matrix eliminating unverified hype; buyer-focused TCO proof on commodity 8 GB GPUs. |
