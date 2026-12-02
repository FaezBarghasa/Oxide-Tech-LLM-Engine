//! Lock-free Prometheus / OpenMetrics 0.0.4 telemetry for `oxide-server`.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

const TTFT_BOUNDS_US: &[u64] = &[
    10_000,    // 10ms
    25_000,    // 25ms
    50_000,    // 50ms
    100_000,   // 100ms
    250_000,   // 250ms
    500_000,   // 500ms
    1_000_000, // 1s
    2_500_000, // 2.5s
    5_000_000, // 5s
];

const TPOT_BOUNDS_US: &[u64] = &[
    2_000,   // 2ms
    5_000,   // 5ms
    10_000,  // 10ms
    20_000,  // 20ms
    40_000,  // 40ms
    80_000,  // 80ms
    160_000, // 160ms
    320_000, // 320ms
];

#[derive(Debug)]
pub struct AtomicHistogram {
    bounds_us: &'static [u64],
    buckets: Vec<AtomicU64>,
    sum_us: AtomicU64,
    count: AtomicU64,
}

impl AtomicHistogram {
    #[must_use]
    pub fn new(bounds_us: &'static [u64]) -> Self {
        let mut buckets = Vec::with_capacity(bounds_us.len() + 1);
        for _ in 0..=bounds_us.len() {
            buckets.push(AtomicU64::new(0));
        }
        Self {
            bounds_us,
            buckets,
            sum_us: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn observe_us(&self, val_us: u64) {
        self.sum_us.fetch_add(val_us, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
        let idx = self
            .bounds_us
            .iter()
            .position(|&b| val_us <= b)
            .unwrap_or(self.bounds_us.len());
        self.buckets[idx].fetch_add(1, Ordering::Relaxed);
    }

    pub fn write_prometheus(&self, out: &mut String, name: &str, help: &str) {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} histogram");
        let mut cumulative = 0u64;
        for (i, &bound_us) in self.bounds_us.iter().enumerate() {
            cumulative += self.buckets[i].load(Ordering::Relaxed);
            let bound_sec = bound_us as f64 / 1_000_000.0;
            let _ = writeln!(out, "{name}_bucket{{le=\"{bound_sec:.3}\"}} {cumulative}");
        }
        cumulative += self.buckets[self.bounds_us.len()].load(Ordering::Relaxed);
        let _ = writeln!(out, "{name}_bucket{{le=\"+Inf\"}} {cumulative}");
        let sum_sec = self.sum_us.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        let count = self.count.load(Ordering::Relaxed);
        let _ = writeln!(out, "{name}_sum {sum_sec:.6}");
        let _ = writeln!(out, "{name}_count {count}");
    }
}

#[derive(Debug)]
pub struct ServerMetrics {
    pub requests_2xx: AtomicU64,
    pub requests_429: AtomicU64,
    pub requests_5xx: AtomicU64,
    pub active_requests: AtomicU64,
    pub tokens_prompt_total: AtomicU64,
    pub tokens_generated_total: AtomicU64,
    pub ttft: AtomicHistogram,
    pub tpot: AtomicHistogram,
}

impl Default for ServerMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl ServerMetrics {
    #[must_use]
    pub fn new() -> Self {
        Self {
            requests_2xx: AtomicU64::new(0),
            requests_429: AtomicU64::new(0),
            requests_5xx: AtomicU64::new(0),
            active_requests: AtomicU64::new(0),
            tokens_prompt_total: AtomicU64::new(0),
            tokens_generated_total: AtomicU64::new(0),
            ttft: AtomicHistogram::new(TTFT_BOUNDS_US),
            tpot: AtomicHistogram::new(TPOT_BOUNDS_US),
        }
    }

    #[must_use]
    pub fn render_prometheus(
        &self,
        active_slots: usize,
        max_slots: usize,
        ready: bool,
        vram: Option<(usize, usize)>,
    ) -> String {
        let mut out = String::with_capacity(2048);
        let up = 1u8;
        let ready_val = u8::from(ready);
        let r2 = self.requests_2xx.load(Ordering::Relaxed);
        let r429 = self.requests_429.load(Ordering::Relaxed);
        let r5 = self.requests_5xx.load(Ordering::Relaxed);
        let active_reqs = self.active_requests.load(Ordering::Relaxed);
        let prompt_toks = self.tokens_prompt_total.load(Ordering::Relaxed);
        let gen_toks = self.tokens_generated_total.load(Ordering::Relaxed);

        let _ = writeln!(out, "# HELP oxide_up Server operational status");
        let _ = writeln!(out, "# TYPE oxide_up gauge");
        let _ = writeln!(out, "oxide_up {up}");

        let _ = writeln!(
            out,
            "# HELP oxide_ready Server readiness status (0 when draining)"
        );
        let _ = writeln!(out, "# TYPE oxide_ready gauge");
        let _ = writeln!(out, "oxide_ready {ready_val}");

        let _ = writeln!(
            out,
            "# HELP oxide_active_requests In-flight HTTP inference requests"
        );
        let _ = writeln!(out, "# TYPE oxide_active_requests gauge");
        let _ = writeln!(out, "oxide_active_requests {active_reqs}");

        let _ = writeln!(
            out,
            "# HELP oxide_active_inference_slots Number of currently leased inference slots"
        );
        let _ = writeln!(out, "# TYPE oxide_active_inference_slots gauge");
        let _ = writeln!(out, "oxide_active_inference_slots {active_slots}");

        let _ = writeln!(
            out,
            "# HELP oxide_max_inference_slots Maximum configured continuous batching slots"
        );
        let _ = writeln!(out, "# TYPE oxide_max_inference_slots gauge");
        let _ = writeln!(out, "oxide_max_inference_slots {max_slots}");

        let _ = writeln!(
            out,
            "# HELP oxide_requests_total Total HTTP inference requests by status class"
        );
        let _ = writeln!(out, "# TYPE oxide_requests_total counter");
        let _ = writeln!(out, "oxide_requests_total{{status=\"2xx\"}} {r2}");
        let _ = writeln!(out, "oxide_requests_total{{status=\"429\"}} {r429}");
        let _ = writeln!(out, "oxide_requests_total{{status=\"5xx\"}} {r5}");

        let _ = writeln!(
            out,
            "# HELP oxide_tokens_prompt_total Total prompt tokens processed"
        );
        let _ = writeln!(out, "# TYPE oxide_tokens_prompt_total counter");
        let _ = writeln!(out, "oxide_tokens_prompt_total {prompt_toks}");

        let _ = writeln!(
            out,
            "# HELP oxide_tokens_generated_total Total completion tokens generated"
        );
        let _ = writeln!(out, "# TYPE oxide_tokens_generated_total counter");
        let _ = writeln!(out, "oxide_tokens_generated_total {gen_toks}");

        if let Some((free, total)) = vram {
            let _ = writeln!(
                out,
                "# HELP oxide_vram_free_bytes Free physical GPU VRAM in bytes"
            );
            let _ = writeln!(out, "# TYPE oxide_vram_free_bytes gauge");
            let _ = writeln!(out, "oxide_vram_free_bytes {free}");
            let _ = writeln!(
                out,
                "# HELP oxide_vram_total_bytes Total physical GPU VRAM in bytes"
            );
            let _ = writeln!(out, "# TYPE oxide_vram_total_bytes gauge");
            let _ = writeln!(out, "oxide_vram_total_bytes {total}");
        }

        self.ttft.write_prometheus(
            &mut out,
            "oxide_ttft_seconds",
            "Time to first token in seconds",
        );
        self.tpot.write_prometheus(
            &mut out,
            "oxide_tpot_seconds",
            "Time per output token in seconds",
        );

        out
    }
}
