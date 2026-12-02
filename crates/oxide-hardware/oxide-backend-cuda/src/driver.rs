//! Real CUDA Driver & Runtime API FFI bindings for memory management, stream execution, and kernel dispatch.

#![allow(
    non_camel_case_types,
    non_snake_case,
    dead_code,
    clippy::not_unsafe_ptr_arg_deref,
    clippy::borrow_as_ptr,
    clippy::uninlined_format_args
)]

use std::ffi::c_void;
use std::ptr;

pub type cudaError_t = i32;
pub type cudaStream_t = *mut c_void;
pub type cudaEvent_t = *mut c_void;

pub const CUDA_SUCCESS: cudaError_t = 0;
pub const CUDA_MEMCPY_HOST_TO_DEVICE: u32 = 1;
pub const CUDA_MEMCPY_DEVICE_TO_HOST: u32 = 2;
pub const CUDA_MEMCPY_DEVICE_TO_DEVICE: u32 = 3;
pub const CUDA_MEMCPY_DEFAULT: u32 = 4;

pub const CUDA_DEVICE_SCHEDULE_SPIN: u32 = 0x01;
pub const CUDA_HOST_ALLOC_PORTABLE: u32 = 0x01;
pub const CUDA_HOST_ALLOC_MAPPED: u32 = 0x02;

#[link(name = "cudart")]
unsafe extern "C" {
    pub fn cudaSetDeviceFlags(flags: u32) -> cudaError_t;
    pub fn cudaSetDevice(device: i32) -> cudaError_t;
    pub fn cudaGetDevice(device: *mut i32) -> cudaError_t;
    pub fn cudaGetDeviceCount(count: *mut i32) -> cudaError_t;
    pub fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> cudaError_t;
    pub fn cudaMallocManaged(dev_ptr: *mut *mut c_void, size: usize, flags: u32) -> cudaError_t;
    pub fn cudaMemAdvise(dev_ptr: const_ptr, count: usize, advice: u32, device: i32)
    -> cudaError_t;
    pub fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> cudaError_t;
    pub fn cudaFree(dev_ptr: *mut c_void) -> cudaError_t;
    pub fn cudaHostAlloc(pHost: *mut *mut c_void, size: usize, flags: u32) -> cudaError_t;
    pub fn cudaFreeHost(pHost: *mut c_void) -> cudaError_t;
    pub fn cudaMemcpy(dst: *mut c_void, src: const_ptr, count: usize, kind: u32) -> cudaError_t;
    pub fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: const_ptr,
        count: usize,
        kind: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn cudaMemset(dev_ptr: *mut c_void, value: i32, count: usize) -> cudaError_t;
    pub fn cudaMemsetAsync(
        dev_ptr: *mut c_void,
        value: i32,
        count: usize,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn cudaStreamCreate(stream: *mut cudaStream_t) -> cudaError_t;
    pub fn cudaStreamDestroy(stream: cudaStream_t) -> cudaError_t;
    pub fn cudaStreamSynchronize(stream: cudaStream_t) -> cudaError_t;
    pub fn cudaDeviceSynchronize() -> cudaError_t;
    pub fn cudaEventCreate(event: *mut cudaEvent_t) -> cudaError_t;
    pub fn cudaEventDestroy(event: cudaEvent_t) -> cudaError_t;
    pub fn cudaEventRecord(event: cudaEvent_t, stream: cudaStream_t) -> cudaError_t;
    pub fn cudaEventQuery(event: cudaEvent_t) -> cudaError_t;
    pub fn cudaEventSynchronize(event: cudaEvent_t) -> cudaError_t;
    pub fn cudaGetLastError() -> cudaError_t;
    pub fn cudaGetErrorString(error: cudaError_t) -> *const std::os::raw::c_char;
    pub fn cudaStreamBeginCapture(stream: cudaStream_t, mode: u32) -> cudaError_t;
    pub fn cudaStreamEndCapture(stream: cudaStream_t, pGraph: *mut cudaGraph_t) -> cudaError_t;
    pub fn cudaGraphInstantiate(
        pGraphExec: *mut cudaGraphExec_t,
        graph: cudaGraph_t,
        flags: u64,
    ) -> cudaError_t;
    pub fn cudaGraphLaunch(graphExec: cudaGraphExec_t, stream: cudaStream_t) -> cudaError_t;
    pub fn cudaGraphUpload(graphExec: cudaGraphExec_t, stream: cudaStream_t) -> cudaError_t;
    pub fn cudaGraphGetNodes(
        graph: cudaGraph_t,
        nodes: *mut *mut c_void,
        numNodes: *mut usize,
    ) -> cudaError_t;
    pub fn cudaGraphExecDestroy(graphExec: cudaGraphExec_t) -> cudaError_t;
    pub fn cudaGraphDestroy(graph: cudaGraph_t) -> cudaError_t;
}

pub type cudaGraph_t = *mut c_void;
pub type cudaGraphExec_t = *mut c_void;

pub const CUDA_STREAM_CAPTURE_MODE_GLOBAL: u32 = 0;
pub const CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL: u32 = 1;
pub const CUDA_STREAM_CAPTURE_MODE_RELAXED: u32 = 2;

type const_ptr = *const c_void;

#[link(name = "oxide_cuda_kernels", kind = "static")]
unsafe extern "C" {
    pub fn oxide_cuda_init_cublas(stream: cudaStream_t) -> i32;

    pub fn launch_cuda_rmsnorm(
        output: *mut f32,
        input: *const f32,
        weight: *const f32,
        num_tokens: i32,
        hidden_dim: i32,
        eps: f32,
        weight_offset: f32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_fused_rmsnorm_q8_1(
        output: *mut f32,
        y_q8_1: *mut std::ffi::c_void,
        input: *const f32,
        weight: *const f32,
        num_tokens: i32,
        hidden_dim: i32,
        eps: f32,
        weight_offset: f32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_fused_residual_rmsnorm_q8_1(
        residual: *mut f32,
        output_norm: *mut f32,
        y_q8_1: *mut std::ffi::c_void,
        input: *const f32,
        weight: *const f32,
        num_tokens: i32,
        hidden_dim: i32,
        eps: f32,
        weight_offset: f32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_fused_paged_kv_write_fp16(
        k_paged_pool: *mut std::ffi::c_void,
        v_paged_pool: *mut std::ffi::c_void,
        k_src: *const f32,
        v_src: *const f32,
        block_table: *const i32,
        token_pos: i32,
        page_size: i32,
        kv_dim: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_rope(
        q: *mut f32,
        k: *mut f32,
        cos_table: *const f32,
        sin_table: *const f32,
        seq_len: i32,
        num_heads: i32,
        head_dim: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemv_q4_0(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const f32,
        m: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemv_q5_0(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const f32,
        m: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_mmvq_q5_0(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x_q8_1: *const std::ffi::c_void,
        m: i32,
        k: i32,
        batch_size: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_mmvq_q5_0_fused_add(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x_q8_1: *const std::ffi::c_void,
        m: i32,
        k: i32,
        batch_size: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemv_tq2_0(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const f32,
        m: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_quantize_q8_1(
        x: *const f32,
        y_q8_1: *mut std::ffi::c_void,
        n: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_mmvq_q8_0(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const std::ffi::c_void,
        m: i32,
        k: i32,
        batch_size: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemv_q8_0(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const std::ffi::c_void,
        m: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemv_q8_0_fused_add(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const std::ffi::c_void,
        m: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_mmvq_q8_0_fused_add(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const std::ffi::c_void,
        m: i32,
        k: i32,
        batch_size: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_mmvq_q6_k(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const std::ffi::c_void,
        m: i32,
        k: i32,
        batch_size: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_mmvq_q6_k_fused_add(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const std::ffi::c_void,
        m: i32,
        k: i32,
        batch_size: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemv_q6_k(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const std::ffi::c_void,
        m: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemv_q6_k_fused_add(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const std::ffi::c_void,
        m: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_mmvq_q4_k(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const std::ffi::c_void,
        m: i32,
        k: i32,
        batch_size: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_mmvq_q4_k_fused_add(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const std::ffi::c_void,
        m: i32,
        k: i32,
        batch_size: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemv_q4_k(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const std::ffi::c_void,
        m: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_dequantize_q4_k_f16(
        dst_f16: *mut std::ffi::c_void,
        src_q4_k: *const std::ffi::c_void,
        num_elements: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_dequantize_q6_k_f16(
        dst_f16: *mut std::ffi::c_void,
        src_q6_k: *const std::ffi::c_void,
        num_elements: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_dequantize_q5_0_f16(
        dst_f16: *mut std::ffi::c_void,
        src_q5_0: *const std::ffi::c_void,
        num_elements: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_dequantize_q8_0_f16(
        dst_f16: *mut std::ffi::c_void,
        src_q8_0: *const std::ffi::c_void,
        num_elements: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_cast_fp32_to_fp16(
        dst_f16: *mut std::ffi::c_void,
        src_f32: *const f32,
        num_elements: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_cublas_gemm_fp16_f32(
        d_y: *mut f32,
        d_w_f16: *const std::ffi::c_void,
        d_x_f16: *const std::ffi::c_void,
        m: i32,
        k: i32,
        batch_size: i32,
        add_to_y: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemv_q4_k_fused_add(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const std::ffi::c_void,
        m: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_mmvq_gate_up_q4_k(
        y_gate: *mut f32,
        y_up: *mut f32,
        raw_w1: *const std::ffi::c_void,
        raw_w3: *const std::ffi::c_void,
        x_q8_1: *const std::ffi::c_void,
        inter_m: i32,
        k: i32,
        batch_size: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemv_gate_up_q4_k(
        y_gate: *mut f32,
        y_up: *mut f32,
        raw_w1: *const std::ffi::c_void,
        raw_w3: *const std::ffi::c_void,
        x_q8_1: *const std::ffi::c_void,
        inter_m: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemv_gate_up_q5_0(
        y_gate: *mut f32,
        y_up: *mut f32,
        raw_w1: *const std::ffi::c_void,
        raw_w3: *const std::ffi::c_void,
        x_q8_1: *const std::ffi::c_void,
        inter_m: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_mmvq_gate_up_q5_0(
        y_gate: *mut f32,
        y_up: *mut f32,
        raw_w1: *const std::ffi::c_void,
        raw_w3: *const std::ffi::c_void,
        x_q8_1: *const std::ffi::c_void,
        inter_m: i32,
        k: i32,
        batch_size: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_mmvq_qkv_q5_0(
        y_q: *mut f32,
        y_k: *mut f32,
        y_v: *mut f32,
        raw_wq: *const std::ffi::c_void,
        raw_wk: *const std::ffi::c_void,
        raw_wv: *const std::ffi::c_void,
        x_q8_1: *const std::ffi::c_void,
        q_m: i32,
        kv_m: i32,
        k: i32,
        v_quant: i32,
        batch_size: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_mmvq_qkv_mixed(
        y_q: *mut f32,
        y_k: *mut f32,
        y_v: *mut f32,
        v_cache_fp16: *mut std::ffi::c_void,
        start_pos: i32,
        raw_wq: *const std::ffi::c_void,
        raw_wk: *const std::ffi::c_void,
        raw_wv: *const std::ffi::c_void,
        x_q8_1: *const std::ffi::c_void,
        q_m: i32,
        kv_m: i32,
        k: i32,
        v_quant: i32,
        batch_size: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_fused_qknorm_rope_batch(
        q: *mut f32,
        k: *mut f32,
        q_norm_weight: *const f32,
        k_norm_weight: *const f32,
        k_cache: *mut std::ffi::c_void,
        start_pos: i32,
        batch_size: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        eps: f32,
        theta: f32,
        is_fp16: i32,
        scaling_factor: f32,
        orig_ctx: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemv_qkv_q4_k(
        y_q: *mut f32,
        y_k: *mut f32,
        y_v: *mut f32,
        raw_wq: *const std::ffi::c_void,
        raw_wk: *const std::ffi::c_void,
        raw_wv: *const std::ffi::c_void,
        x_q8_1: *const std::ffi::c_void,
        q_m: i32,
        kv_m: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemv_qk_q4_k(
        y_q: *mut f32,
        y_k: *mut f32,
        raw_wq: *const std::ffi::c_void,
        raw_wk: *const std::ffi::c_void,
        x_q8_1: *const std::ffi::c_void,
        q_m: i32,
        kv_m: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemv_ptq1_0(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const f32,
        m: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemv_q2_k(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const f32,
        m: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemv_q3_k(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const f32,
        m: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemv_q5_k(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const f32,
        m: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemv_q4_1(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const f32,
        m: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemv_q5_1(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const f32,
        m: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemv_iq4_nl(
        y: *mut f32,
        raw_blocks: *const std::ffi::c_void,
        x: *const f32,
        m: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_vector_add(a: *mut f32, b: *const f32, n: i32, stream: cudaStream_t) -> i32;
    pub fn launch_cuda_vector_bias_add_batch(
        a: *mut f32,
        bias: *const f32,
        m: i32,
        batch_size: i32,
        stream: cudaStream_t,
    ) -> i32;
    pub fn launch_cuda_vector_scale(x: *mut f32, scale: f32, n: i32, stream: cudaStream_t) -> i32;

    pub fn launch_cuda_swiglu(
        out: *mut f32,
        gate: *const f32,
        up: *const f32,
        n: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_fused_swiglu_q8_1(
        y_q8_1: *mut std::ffi::c_void,
        out_f32: *mut f32,
        gate: *const f32,
        up: *const f32,
        n: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_fused_swiglu_q8_1_sparse(
        y_q8_1: *mut std::ffi::c_void,
        out_f32: *mut f32,
        gate: *const f32,
        up: *const f32,
        n: i32,
        sparsity_threshold: f32,
        enable_2_4: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gemm_sparse_2_4_tensor_core_s4(
        d: *mut i32,
        a_sparse: *const i32,
        b_dense: *const i32,
        meta_sparse: *const u32,
        m: i32,
        k: i32,
        n: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_rope_single(
        q: *mut f32,
        k: *mut f32,
        k_out: *mut std::ffi::c_void,
        pos: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        theta: f32,
        is_fp16: i32,
        scaling_factor: f32,
        orig_ctx: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_flash_decode(
        output: *mut f32,
        out_q8_1: *mut std::ffi::c_void,
        q: *const f32,
        k_cache: *const std::ffi::c_void,
        v_cache: *const std::ffi::c_void,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        num_kv_tokens: i32,
        start_token: i32,
        sm_scale: f32,
        is_fp16: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_rope_batch(
        q: *mut f32,
        k: *mut f32,
        k_cache: *mut std::ffi::c_void,
        start_pos: i32,
        batch_size: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        theta: f32,
        is_fp16: i32,
        scaling_factor: f32,
        orig_ctx: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_flash_causal_prefill(
        output: *mut f32,
        q: *const f32,
        k_cache: *const std::ffi::c_void,
        v_cache: *const std::ffi::c_void,
        start_pos: i32,
        batch_size: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        kv_cap: i32,
        sm_scale: f32,
        is_fp16: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_convert_f32_to_f16(
        dst: *mut std::ffi::c_void,
        src: *const f32,
        n: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_qk_norm(
        qk: *mut f32,
        weight: *const f32,
        num_heads: i32,
        head_dim: i32,
        eps: f32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_gelu(
        out: *mut f32,
        gate: *const f32,
        up: *const f32,
        n: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_logit_softcap(
        logits: *mut f32,
        vocab_size: i32,
        cap: f32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_argmax(
        logits: *const f32,
        vocab_size: i32,
        out_token: *mut u32,
        out_max_val: *mut f32,
        batch_size: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_sample_native(
        logits: *const f32,
        vocab_size: i32,
        out_token: *mut u32,
        out_max_val: *mut f32,
        temperature: f32,
        top_p: f32,
        seed: u64,
        d_seq_pos: *const i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_dequantize_token_embd(
        d_hidden: *mut f32,
        d_token_embd: *const std::ffi::c_void,
        tok_idx: i32,
        hidden_dim: i32,
        scale: f32,
        quant_type: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_dequantize_token_embd_batch(
        d_hidden: *mut f32,
        d_token_embd: *const std::ffi::c_void,
        d_tokens: *const i32,
        total_tokens: i32,
        hidden_dim: i32,
        scale: f32,
        quant_type: i32,
        vocab_size: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_dequantize_token_embd_ptr(
        d_hidden: *mut f32,
        d_token_embd: *const std::ffi::c_void,
        d_tok_idx: *const i32,
        hidden_dim: i32,
        scale: f32,
        quant_type: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_dequantize_token_embd_q4_k(
        d_hidden: *mut f32,
        d_token_embd: *const std::ffi::c_void,
        tok_idx: i32,
        hidden_dim: i32,
        scale: f32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_dequantize_token_embd_q4_k_ptr(
        d_hidden: *mut f32,
        d_token_embd: *const std::ffi::c_void,
        d_tok_idx: *const i32,
        hidden_dim: i32,
        scale: f32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_mmvq_qkv_mixed_ptr(
        y_q: *mut f32,
        y_k: *mut f32,
        y_v: *mut f32,
        v_cache_fp16: *mut std::ffi::c_void,
        d_start_pos: *const i32,
        raw_wq: *const std::ffi::c_void,
        raw_wk: *const std::ffi::c_void,
        raw_wv: *const std::ffi::c_void,
        x_q8_1: *const std::ffi::c_void,
        q_m: i32,
        kv_m: i32,
        k: i32,
        v_quant: i32,
        stream: cudaStream_t,
        q_bias: *const f32,
        k_bias: *const f32,
        v_bias: *const f32,
    ) -> i32;

    pub fn launch_cuda_mmvq_qkv_q5_0_ptr(
        y_q: *mut f32,
        y_k: *mut f32,
        y_v: *mut f32,
        v_cache_fp16: *mut std::ffi::c_void,
        start_pos: i32,
        d_start_pos: *const i32,
        raw_wq: *const std::ffi::c_void,
        raw_wk: *const std::ffi::c_void,
        raw_wv: *const std::ffi::c_void,
        x_q8_1: *const std::ffi::c_void,
        q_m: i32,
        kv_m: i32,
        k: i32,
        v_quant: i32,
        stream: cudaStream_t,
        q_bias: *const f32,
        k_bias: *const f32,
        v_bias: *const f32,
    ) -> i32;

    pub fn launch_cuda_write_v_cache_ptr(
        v_cache_fp16: *mut std::ffi::c_void,
        y_v: *const f32,
        d_start_pos: *const i32,
        kv_m: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_write_v_cache(
        v_cache_fp16: *mut std::ffi::c_void,
        y_v: *const f32,
        pos: i32,
        kv_m: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_fused_qknorm_rope_batch_ptr(
        q: *mut f32,
        k: *mut f32,
        q_norm_weight: *const f32,
        k_norm_weight: *const f32,
        k_cache: *mut std::ffi::c_void,
        d_start_pos: *const i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        eps: f32,
        theta: f32,
        is_fp16: i32,
        scaling_factor: f32,
        orig_ctx: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_flash_decode_ptr(
        output: *mut f32,
        out_q8_1: *mut std::ffi::c_void,
        q: *const f32,
        k_cache: *const std::ffi::c_void,
        v_cache: *const std::ffi::c_void,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        d_pos: *const i32,
        start_token: i32,
        sm_scale: f32,
        is_fp16: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_advance_decode_step(
        d_seq_pos: *mut i32,
        d_sampled_token: *const u32,
        d_input_token: *mut i32,
        h_sampled_token: *mut u32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_rope_continuous_batch(
        q: *mut f32,
        k: *mut f32,
        k_cache: *mut std::ffi::c_void,
        d_seq_positions: *const i32,
        d_slot_mapping: *const i32,
        batch_size: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        slot_stride_tokens: i32,
        theta: f32,
        is_fp16: i32,
        scaling_factor: f32,
        orig_ctx: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_rope_paged_continuous_batch(
        q: *mut f32,
        k: *mut f32,
        k_cache: *mut std::ffi::c_void,
        d_seq_positions: *const i32,
        d_slot_mapping: *const i32,
        d_block_table: *const i32,
        max_blocks_per_seq: i32,
        batch_size: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        slot_stride_tokens: i32,
        theta: f32,
        is_fp16: i32,
        scaling_factor: f32,
        orig_ctx: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_write_v_cache_paged_continuous_batch(
        v_cache: *mut std::ffi::c_void,
        v_src: *const f32,
        d_seq_positions: *const i32,
        d_slot_mapping: *const i32,
        d_block_table: *const i32,
        max_blocks_per_seq: i32,
        batch_size: i32,
        kv_dim: i32,
        slot_stride_tokens: i32,
        is_fp16: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_split_k_flash_decode(
        output: *mut f32,
        partial_out: *mut f32,
        partial_lse: *mut std::ffi::c_void,
        q: *const f32,
        k_cache: *const std::ffi::c_void,
        v_cache: *const std::ffi::c_void,
        d_seq_positions: *const i32,
        d_slot_mapping: *const i32,
        d_block_table: *const i32,
        max_blocks_per_seq: i32,
        batch_size: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        slot_stride_tokens: i32,
        sm_scale: f32,
        is_fp16: i32,
        num_splits: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_split_k_flash_decode_h2o(
        output: *mut f32,
        partial_out: *mut f32,
        partial_lse: *mut std::ffi::c_void,
        q: *const f32,
        k_cache: *const std::ffi::c_void,
        v_cache: *const std::ffi::c_void,
        d_seq_positions: *const i32,
        d_slot_mapping: *const i32,
        d_block_table: *const i32,
        max_blocks_per_seq: i32,
        batch_size: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        slot_stride_tokens: i32,
        sm_scale: f32,
        is_fp16: i32,
        num_splits: i32,
        d_block_scores: *mut f32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_write_v_cache_continuous_batch(
        v_cache: *mut std::ffi::c_void,
        v_src: *const f32,
        d_seq_positions: *const i32,
        d_slot_mapping: *const i32,
        batch_size: i32,
        kv_dim: i32,
        slot_stride_tokens: i32,
        is_fp16: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn launch_cuda_flash_decode_continuous_batch(
        output: *mut f32,
        q: *const f32,
        k_cache: *const std::ffi::c_void,
        v_cache: *const std::ffi::c_void,
        d_seq_positions: *const i32,
        d_slot_mapping: *const i32,
        batch_size: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        slot_stride_tokens: i32,
        sm_scale: f32,
        is_fp16: i32,
        stream: cudaStream_t,
    ) -> i32;

    pub fn fwht_kernel_128(d_out: *mut f32, d_in: *const f32, num_blocks: i32);
    pub fn init_cuda_kernel_attributes();
}

/// Safe wrapper around an allocated physical GPU buffer on the CUDA device.
#[derive(Debug)]
pub struct CudaDeviceBuffer {
    ptr: *mut c_void,
    size_bytes: usize,
    is_managed: bool,
}

// SAFETY: CUDA device buffers are thread-safe across host threads when synchronized properly.
unsafe impl Send for CudaDeviceBuffer {}
// SAFETY: CUDA device buffers are thread-safe across host threads when synchronized properly.
unsafe impl Sync for CudaDeviceBuffer {}

impl CudaDeviceBuffer {
    /// Creates an empty device buffer pointing to null.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            ptr: ptr::null_mut(),
            size_bytes: 0,
            is_managed: false,
        }
    }

    /// Allocates physical memory directly on the CUDA device via `cudaMalloc`,
    /// falling back to Unified Managed Memory (`cudaMallocManaged`) if physical VRAM is oversubscribed.
    pub fn allocate(size_bytes: usize) -> Result<Self, String> {
        if size_bytes == 0 {
            return Ok(Self {
                ptr: ptr::null_mut(),
                size_bytes: 0,
                is_managed: false,
            });
        }
        let mut d_ptr: *mut c_void = ptr::null_mut();
        // Reserve 256 MB of physical VRAM for KV cache, CUDA context, and UVM page tables.
        let reserve_bytes = 256 * 1024 * 1024;
        let has_headroom = Self::get_device_memory_info()
            .is_none_or(|(free, _)| free >= size_bytes + reserve_bytes);

        let status = if has_headroom {
            // First attempt standard device allocation via cudaMalloc
            unsafe { cudaMalloc(&raw mut d_ptr, size_bytes) }
        } else {
            2 // cudaErrorMemoryAllocation
        };
        if status == CUDA_SUCCESS {
            return Ok(Self {
                ptr: d_ptr,
                size_bytes,
                is_managed: false,
            });
        }

        // Clear the pending cudaErrorMemoryAllocation from cudaMalloc failure
        if has_headroom {
            let _ = unsafe { cudaGetLastError() };
        }

        // If physical VRAM is exhausted, fallback to Unified Managed Memory (cudaMallocManaged)
        let managed_status = unsafe { cudaMallocManaged(&raw mut d_ptr, size_bytes, 1) };
        if managed_status == CUDA_SUCCESS {
            tracing::info!(
                "cudaMalloc failed (status {status}), allocated {:.2} MB via cudaMallocManaged (ptr: {:?})",
                size_bytes as f64 / 1_048_576.0,
                d_ptr
            );
            return Ok(Self {
                ptr: d_ptr,
                size_bytes,
                is_managed: true,
            });
        }

        let mem_info = Self::get_device_memory_info()
            .map(|(free, total)| {
                format!(
                    " (physical VRAM free: {:.2} MB / {:.2} MB)",
                    free as f64 / 1_048_576.0,
                    total as f64 / 1_048_576.0
                )
            })
            .unwrap_or_default();

        Err(format!(
            "CUDA allocation failed: cudaMalloc status {status}, cudaMallocManaged status {managed_status} for {size_bytes} bytes ({:.2} MB){mem_info}",
            size_bytes as f64 / 1_048_576.0
        ))
    }

    /// Returns (free_bytes, total_bytes) of physical device VRAM.
    pub fn get_device_memory_info() -> Option<(usize, usize)> {
        let mut free = 0usize;
        let mut total = 0usize;
        // SAFETY: Calling cudaMemGetInfo with valid stack pointers.
        let status = unsafe { cudaMemGetInfo(&raw mut free, &raw mut total) };
        if status == CUDA_SUCCESS {
            Some((free, total))
        } else {
            None
        }
    }

    /// Asynchronously copies memory from host slice into device memory.
    pub fn copy_from_host_async<T>(
        &mut self,
        src: &[T],
        stream: cudaStream_t,
    ) -> Result<(), String> {
        let bytes = std::mem::size_of_val(src);
        if bytes == 0 {
            return Ok(());
        }
        if bytes > self.size_bytes {
            return Err("Host slice exceeds device buffer capacity".to_string());
        }
        if self.is_managed {
            // Synchronize stream before host CPU write to avoid host/GPU data race on reused managed buffers.
            unsafe {
                cudaStreamSynchronize(stream);
                std::ptr::copy_nonoverlapping(
                    src.as_ptr().cast::<u8>(),
                    self.ptr.cast::<u8>(),
                    bytes,
                );
            }
            return Ok(());
        }
        // SAFETY: Calling cudaMemcpyAsync with valid destination pointer, host pointer, size, and stream.
        let status = unsafe {
            cudaMemcpyAsync(
                self.ptr,
                src.as_ptr().cast(),
                bytes,
                CUDA_MEMCPY_HOST_TO_DEVICE,
                stream,
            )
        };
        if status != CUDA_SUCCESS {
            return Err(format!("cudaMemcpyAsync (H2D) failed with code {status}"));
        }
        Ok(())
    }

    /// Asynchronously copies memory from device buffer into host mutable slice.
    pub fn copy_to_host_async<T>(&self, dst: &mut [T], stream: cudaStream_t) -> Result<(), String> {
        let bytes = std::mem::size_of_val(dst);
        if bytes == 0 {
            return Ok(());
        }
        if bytes > self.size_bytes {
            return Err("Destination slice exceeds device buffer size".to_string());
        }
        if self.is_managed {
            unsafe {
                cudaStreamSynchronize(stream);
                std::ptr::copy_nonoverlapping(
                    self.ptr.cast::<u8>(),
                    dst.as_mut_ptr().cast::<u8>(),
                    bytes,
                );
            }
            return Ok(());
        }
        // SAFETY: Calling cudaMemcpyAsync with valid destination host pointer, device pointer, and stream.
        let status = unsafe {
            cudaMemcpyAsync(
                dst.as_mut_ptr().cast(),
                self.ptr,
                bytes,
                CUDA_MEMCPY_DEVICE_TO_HOST,
                stream,
            )
        };
        if status != CUDA_SUCCESS {
            return Err(format!("cudaMemcpyAsync (D2H) failed with code {status}"));
        }
        Ok(())
    }

    #[inline]
    #[must_use]
    pub fn as_raw_ptr(&self) -> *mut c_void {
        self.ptr
    }

    #[inline]
    #[must_use]
    pub fn as_typed_ptr<T>(&self) -> *mut T {
        self.ptr.cast()
    }

    #[inline]
    #[must_use]
    pub fn size_bytes(&self) -> usize {
        self.size_bytes
    }

    pub fn memset_zero(&mut self) -> Result<(), String> {
        if !self.ptr.is_null() && self.size_bytes > 0 {
            let status = unsafe { cudaMemset(self.ptr, 0, self.size_bytes) };
            if status != CUDA_SUCCESS {
                return Err(format!("cudaMemset failed: {status}"));
            }
        }
        Ok(())
    }

    pub fn memset_async(&mut self, value: i32, stream: cudaStream_t) -> Result<(), String> {
        if !self.ptr.is_null() && self.size_bytes > 0 {
            if self.is_managed {
                unsafe {
                    cudaStreamSynchronize(stream);
                    std::ptr::write_bytes(self.ptr.cast::<u8>(), value as u8, self.size_bytes);
                }
                return Ok(());
            }
            let status = unsafe { cudaMemsetAsync(self.ptr, value, self.size_bytes, stream) };
            if status != CUDA_SUCCESS {
                return Err(format!("cudaMemsetAsync failed: {status}"));
            }
        }
        Ok(())
    }
}

impl Drop for CudaDeviceBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: Freeing non-null device pointer allocated by cudaMalloc.
            unsafe {
                let _ = cudaFree(self.ptr);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

/// Safe wrapper around a CUDA Stream.
#[derive(Debug)]
pub struct CudaStream {
    stream: cudaStream_t,
}

// SAFETY: CUDA streams can be transferred between threads.
unsafe impl Send for CudaStream {}
// SAFETY: CUDA streams can be transferred between threads.
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn new() -> Result<Self, String> {
        let mut stream: cudaStream_t = ptr::null_mut();
        // SAFETY: Creating a cudaStream.
        let status = unsafe { cudaStreamCreate(&raw mut stream) };
        if status != CUDA_SUCCESS {
            return Err(format!("cudaStreamCreate failed with status code {status}"));
        }
        Ok(Self { stream })
    }

    #[inline]
    #[must_use]
    pub fn raw(&self) -> cudaStream_t {
        self.stream
    }

    pub fn synchronize(&self) -> Result<(), String> {
        // SAFETY: Calling cudaStreamSynchronize.
        let status = unsafe { cudaStreamSynchronize(self.stream) };
        if status != CUDA_SUCCESS {
            let bt = std::backtrace::Backtrace::capture();
            eprintln!("[CUDA ERROR] cudaStreamSynchronize failed with code {status}:\n{bt}");
            return Err(format!("cudaStreamSynchronize failed with code {status}"));
        }
        Ok(())
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            // SAFETY: Destroying valid cudaStream.
            unsafe {
                let _ = cudaStreamDestroy(self.stream);
            }
            self.stream = ptr::null_mut();
        }
    }
}
