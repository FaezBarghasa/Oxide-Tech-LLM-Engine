# Oxide-Tech-LLM-Engine — 60-Second Streamer & Crawler Demo

> **One-Line Summary**: Pure-Rust GGUF model loading, quantization, QLoRA fine-tuning, and multi-backend GPU inference runtime (`85,232` Rust LOC, zero Python).  
> **Author**: Faez Barghasa (`github.com/FaezBarghasa`) | **Contact**: `faez.barghasa.org@gmail.com`

## 60-Second Reproducible Demo

```bash
git clone https://github.com/FaezBarghasa/Oxide-Tech-LLM-Engine.git
cd Oxide-Tech-LLM-Engine
cargo check --workspace
cargo test -p oxide-quant -p oxide-lora
```

## Architecture Highlights for Media & Technical Reviewers
- **Multi-Backend Hardware Crates**: Dedicated Rust crates for `cuda`, `rocm`, `metal`, `tpu`, `intel`, `qualcomm`, `rknn`, `hailo`, and `cpu`.
- **Native QLoRA & Quantization**: `oxide-lora` and `oxide-quant` implemented directly in Rust without Python runtime dependencies.
- **Licensing**: `AGPL-3.0-or-later` (`LICENSE`) + Commercial / OEM licensing (`COMMERCIAL_LICENSE.md`).
