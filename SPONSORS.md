# Sponsoring Oxide-Tech LLM Engine

> **Bare-Metal, Zero-Allocation LLM Inference Engine in Pure Rust (2024 Edition)**
> Verified on physical AMD Zen 4 (AVX2 / AVX-512) CPUs and NVIDIA GeForce RTX 4060 (8 GB VRAM) GPUs.

---

## Our Mission

**Oxide-Tech LLM Engine** eliminates Python runtime overhead, scheduler jitter, and memory fragmentation for edge and on-premise AI inference:

1. **Zero Dynamic Allocation on Decode Hot Paths**: Pre-allocated activation and KV buffers eliminate allocator locks during autoregressive token generation.
2. **Pure Rust + Native Kernels**: Hand-tuned x86_64 SIMD (`AVX2`, `AVX-512`) and native CUDA (`mmvq_q4_k`, `mmvq_q8_0`, `fused_rmsnorm_q8_1`, CUDA Graph capture) without PyTorch or `libtorch`.
3. **8 GB GPU Efficiency**: Fits 2B–8B quantized GGUF models cleanly into consumer 8 GB VRAM with chunked prefill.
4. **AGPL-3.0 / GPL-3.0 + Commercial Dual-Licensing**: Open-source copyleft protection for the community, paired with commercial licenses and custom silicon bring-up for enterprises.

---

## Why Sponsor?

Your sponsorship directly funds:
- **Physical Hardware Access**: Expanding verification beyond Zen 4 + RTX 4060 to additional NVIDIA, AMD, and ARM edge boards.
- **Automated Regression & Parity CI**: Continuous testing of quantized kernels against scalar/FP32 references.
- **New Model & Hybrid Architecture Bring-Up**: Native CUDA kernels for `ShortConv` (LFM3) and `GatedDeltaNet` (Bonsai 2).

---

## Sponsorship Tiers

| Tier | Contribution | Recognition & Benefits |
| :--- | :--- | :--- |
| **Backer** | `$10 / month` | • Name listed in `SPONSORS.md` |
| **Developer Tier** | `$50 / month` | • Name credited in Release Notes<br>• Priority review on community issues |
| **Hardware Lab Partner** | `$250 / month` | • Company / Lab logo featured on `README.md`<br>• Quarterly architectural advisory session |
| **Silicon Champion** | `$1,000 / month` | • Dedicated kernel tuning & validation for sponsor's target hardware<br>• Direct 24h priority SLA for critical bugfixes |
| **Commercial / Enterprise** | Custom | • Commercial license (exempt from AGPL-3.0/GPL-3.0 copyleft)<br>• Custom silicon bring-up & on-premise appliance builds |

---

## Payment & Contact Channels

- **GitHub Sponsors**: [github.com/sponsors/FaezBarghasa](https://github.com/sponsors/FaezBarghasa)
- **Open Collective**: [opencollective.com/oxide-tech](https://opencollective.com/oxide-tech)
- **Commercial Licensing & Enterprise Inquiries**: `faez.barghasa.org@gmail.com`

---

## Governance & Licensing

`Oxide-Tech-LLM-Engine` is dual-licensed under **AGPL-3.0-or-later OR GPL-3.0-or-later** (see [LICENSE](LICENSE)). Commercial licenses are available for closed-source network services and proprietary edge appliances.
