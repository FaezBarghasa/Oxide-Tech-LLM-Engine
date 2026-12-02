#![deny(
    unsafe_op_in_unsafe_fn,
    missing_debug_implementations,
    clippy::undocumented_unsafe_blocks,
    clippy::cast_ptr_alignment,
    clippy::ptr_as_ptr
)]
#![warn(clippy::pedantic)]
#![allow(
    clippy::module_name_repetitions,
    clippy::inline_always,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::return_self_not_must_use,
    clippy::doc_markdown,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::format_push_string,
    clippy::unused_async,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]

pub mod anthropic;
pub mod dfa;
pub mod grammar_engine;
pub mod grpc;
pub mod metrics;
pub mod reasoning_tools;
pub mod server;

use axum::extract::State;
use axum::response::IntoResponse;
use axum::response::sse::{Event, Sse};
use axum::routing::{get, post};
use axum::{Json, Router};
use dfa::DfaSchemaGrammar;
use oxide_core::worker::StepCommand;
use oxide_engine::{ContinuousBatchingSlotManager, SlotRequest, SpecializedPipeline};
use oxide_models::{ChatMessage, ChatTemplateFormat, ChatTemplateParser, ModelSpecification};
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::sync::Mutex;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;

#[derive(Debug, Deserialize)]
pub struct ChatMessageDto {
    pub role: String,
    pub content: String,
    pub name: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Option<Vec<ChatMessageDto>>,
    pub prompt: Option<String>,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub stream: Option<bool>,
    pub json_schema: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: String,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub stream: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct EmbeddingRequest {
    pub model: String,
    pub input: serde_json::Value, // String or Vec<String>
}

#[derive(Debug, Deserialize)]
pub struct ModelLoadRequest {
    pub model: String,
    pub alias: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ModelLoadResponse {
    pub success: bool,
    pub model: String,
    pub message: String,
}

#[derive(Debug, Serialize)]
pub struct ModelCard {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
}

#[derive(Debug, Serialize)]
pub struct ModelsListResponse {
    pub object: String,
    pub data: Vec<ModelCard>,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionChoiceMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionChoice {
    pub index: usize,
    pub message: ChatCompletionChoiceMessage,
    pub finish_reason: String,
}

#[derive(Debug, Serialize)]
pub struct UsageStatistics {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatCompletionChoice>,
    pub usage: UsageStatistics,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionChunkDelta {
    pub content: Option<String>,
    pub role: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionChunkChoice {
    pub index: usize,
    pub delta: ChatCompletionChunkDelta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatCompletionChunkChoice>,
}

#[derive(Debug, Serialize)]
pub struct CompletionChoice {
    pub text: String,
    pub index: usize,
    pub finish_reason: String,
}

#[derive(Debug, Serialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: UsageStatistics,
}

#[derive(Debug, Serialize)]
pub struct EmbeddingData {
    pub object: String,
    pub index: usize,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Serialize)]
pub struct EmbeddingResponse {
    pub object: String,
    pub data: Vec<EmbeddingData>,
    pub model: String,
    pub usage: UsageStatistics,
}

use oxide_alloc::HierarchicalKvCache;
use oxide_core::sampler::{AcademicSamplerEngine, SamplerState, SamplingConfig};
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

/// RAII Guard that leases an inference slot and guarantees its release on drop or cancellation.
#[derive(Debug)]
pub struct LeasedSlotGuard {
    slot_id: usize,
    slot_manager: Arc<Mutex<ContinuousBatchingSlotManager>>,
    released: bool,
}

impl LeasedSlotGuard {
    #[must_use]
    pub fn new(slot_id: usize, slot_manager: Arc<Mutex<ContinuousBatchingSlotManager>>) -> Self {
        Self {
            slot_id,
            slot_manager,
            released: false,
        }
    }

    #[must_use]
    pub const fn slot_id(&self) -> usize {
        self.slot_id
    }

    pub async fn lease(
        slot_manager: &Arc<Mutex<ContinuousBatchingSlotManager>>,
        request: SlotRequest,
    ) -> Option<Self> {
        let mut mgr = slot_manager.lock().await;
        let slot_id = mgr.submit_request(request)?;
        Some(Self::new(slot_id, Arc::clone(slot_manager)))
    }
}

impl Drop for LeasedSlotGuard {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            let slot_id = self.slot_id;
            let mgr = Arc::clone(&self.slot_manager);
            if let Ok(mut lock) = mgr.try_lock() {
                lock.release_slot(slot_id);
            } else {
                tokio::spawn(async move {
                    let mut lock = mgr.lock().await;
                    lock.release_slot(slot_id);
                });
            }
        }
    }
}

pub type VramProbeFn = Arc<dyn Fn() -> Option<(usize, usize)> + Send + Sync>;

#[derive(Clone)]
pub struct ServerState {
    pub pipeline: Arc<Mutex<SpecializedPipeline>>,
    pub model_manager: Option<Arc<Mutex<oxide_engine::DynamicModelManager>>>,
    pub batch_engine: Option<oxide_engine::EngineHandle>,
    pub dfa_grammar: Arc<DfaSchemaGrammar>,
    pub slot_manager: Arc<Mutex<ContinuousBatchingSlotManager>>,
    pub kv_cache: Arc<Mutex<HierarchicalKvCache>>,
    pub tokenizer: Arc<oxide_models::GgufTokenizer>,
    pub metrics: Arc<metrics::ServerMetrics>,
    pub admission_semaphore: Arc<tokio::sync::Semaphore>,
    pub is_draining: Arc<std::sync::atomic::AtomicBool>,
    pub chat_format: ChatTemplateFormat,
    pub vram_probe: Option<VramProbeFn>,
}

impl std::fmt::Debug for ServerState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServerState")
            .field("chat_format", &self.chat_format)
            .field("is_draining", &self.is_draining)
            .finish_non_exhaustive()
    }
}

impl ServerState {
    pub fn new(
        pipeline: Arc<Mutex<SpecializedPipeline>>,
        model_manager: Option<Arc<Mutex<oxide_engine::DynamicModelManager>>>,
        dfa_grammar: Arc<DfaSchemaGrammar>,
        slot_manager: Arc<Mutex<ContinuousBatchingSlotManager>>,
        kv_cache: Arc<Mutex<HierarchicalKvCache>>,
    ) -> Self {
        Self {
            pipeline,
            model_manager,
            batch_engine: None,
            dfa_grammar,
            slot_manager,
            kv_cache,
            tokenizer: Arc::new(oxide_models::GgufTokenizer::default()),
            metrics: Arc::new(metrics::ServerMetrics::new()),
            admission_semaphore: Arc::new(tokio::sync::Semaphore::new(32)),
            is_draining: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            chat_format: ChatTemplateFormat::ChatMl,
            vram_probe: None,
        }
    }

    pub fn with_max_concurrency(mut self, max_concurrency: usize) -> Self {
        self.admission_semaphore = Arc::new(tokio::sync::Semaphore::new(max_concurrency.max(1)));
        self
    }

    pub fn with_chat_format(mut self, format: ChatTemplateFormat) -> Self {
        self.chat_format = format;
        self
    }

    pub fn with_vram_probe(mut self, probe: VramProbeFn) -> Self {
        self.vram_probe = Some(probe);
        self
    }

    pub fn with_tokenizer(mut self, tokenizer: oxide_models::GgufTokenizer) -> Self {
        self.tokenizer = Arc::new(tokenizer);
        self
    }

    pub fn with_batch_engine(mut self, engine: oxide_engine::EngineHandle) -> Self {
        self.batch_engine = Some(engine);
        self
    }

    pub async fn resolve_pipeline(&self, model_name: &str) -> Arc<Mutex<SpecializedPipeline>> {
        if let Some(mgr) = &self.model_manager {
            let mut guard = mgr.lock().await;
            guard
                .get_or_load(model_name)
                .unwrap_or_else(|_| self.pipeline.clone())
        } else {
            self.pipeline.clone()
        }
    }
}

pub fn create_router(state: ServerState) -> Router {
    Router::new()
        .route("/health", get(readyz_handler))
        .route("/healthz", get(healthz_handler))
        .route("/readyz", get(readyz_handler))
        .route("/metrics", get(metrics_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/models/load", post(model_load_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/completions", post(completions_handler))
        .route("/v1/embeddings", post(embeddings_handler))
        .route("/v1/rerank", post(rerank_handler))
        .route("/v1/vision/detect", post(vision_detect_handler))
        .route("/v1/messages", post(anthropic::messages_handler))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

async fn healthz_handler() -> impl IntoResponse {
    (
        axum::http::StatusCode::OK,
        Json(serde_json::json!({ "status": "alive" })),
    )
}

async fn readyz_handler(State(state): State<ServerState>) -> impl IntoResponse {
    if state.is_draining.load(Ordering::Acquire) {
        return (
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({ "status": "draining" })),
        );
    }
    let active_requests = state.metrics.active_requests.load(Ordering::Relaxed);
    (
        axum::http::StatusCode::OK,
        Json(serde_json::json!({ "status": "ready", "active_requests": active_requests })),
    )
}

async fn models_handler(State(state): State<ServerState>) -> Json<ModelsListResponse> {
    let mut model_ids = Vec::new();
    if let Some(mgr) = &state.model_manager {
        let guard = mgr.lock().await;
        for m in guard.list_available() {
            model_ids.push(m);
        }
    }
    let catalog = ModelSpecification::catalog();
    for spec in catalog {
        let id_str = spec.identifier.to_string();
        if !model_ids.contains(&id_str) {
            model_ids.push(id_str);
        }
    }

    let data = model_ids
        .into_iter()
        .map(|id| ModelCard {
            id,
            object: "model".to_string(),
            created: 1_728_000_000,
            owned_by: "oxide-engine".to_string(),
        })
        .collect();

    Json(ModelsListResponse {
        object: "list".to_string(),
        data,
    })
}

async fn model_load_handler(
    State(state): State<ServerState>,
    Json(payload): Json<ModelLoadRequest>,
) -> Result<Json<ModelLoadResponse>, (axum::http::StatusCode, String)> {
    if let Some(mgr) = &state.model_manager {
        let mut guard = mgr.lock().await;
        match guard.get_or_load(&payload.model) {
            Ok(_) => {
                if let Some(alias) = &payload.alias {
                    guard.alias_model(alias, &payload.model);
                }
                guard.set_default_model(&payload.model);
                Ok(Json(ModelLoadResponse {
                    success: true,
                    model: payload.model,
                    message: "Model successfully hot-swapped into memory and set as default"
                        .to_string(),
                }))
            }
            Err(e) => Err((
                axum::http::StatusCode::BAD_REQUEST,
                format!("Failed to load model {}: {}", payload.model, e),
            )),
        }
    } else {
        Err((
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "Dynamic Model Manager not enabled on this server".to_string(),
        ))
    }
}

async fn chat_completions_handler(
    State(state): State<ServerState>,
    Json(payload): Json<ChatCompletionRequest>,
) -> impl IntoResponse {
    if state.is_draining.load(Ordering::Acquire) {
        state.metrics.requests_5xx.fetch_add(1, Ordering::Relaxed);
        return (
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "error": {
                    "message": "Server is draining for shutdown",
                    "type": "server_error",
                    "code": 503
                }
            })),
        )
            .into_response();
    }

    let Ok(permit) = state.admission_semaphore.clone().try_acquire_owned() else {
        state.metrics.requests_429.fetch_add(1, Ordering::Relaxed);
        return (
            axum::http::StatusCode::TOO_MANY_REQUESTS,
            [(axum::http::header::RETRY_AFTER, "1")],
            Json(serde_json::json!({
                "error": {
                    "message": "Server concurrency limit reached; retry after 1s",
                    "type": "rate_limit_error",
                    "code": 429
                }
            })),
        )
            .into_response();
    };

    let t_req_start = std::time::Instant::now();
    state
        .metrics
        .active_requests
        .fetch_add(1, Ordering::Relaxed);

    let stream_mode = payload.stream.unwrap_or(false);
    let max_tokens = payload.max_tokens.unwrap_or(64);

    // Parse messages into prompt if provided
    let prompt_text = if let Some(msgs) = &payload.messages {
        let chat_msgs: Vec<ChatMessage> = msgs
            .iter()
            .map(|m| match m.role.as_str() {
                "system" => ChatMessage::system(&m.content),
                "assistant" => ChatMessage::assistant(&m.content),
                _ => ChatMessage::user(&m.content),
            })
            .collect();
        let parser = ChatTemplateParser::new(state.chat_format);
        parser.render_chat(&chat_msgs)
    } else {
        payload.prompt.clone().unwrap_or_default()
    };

    let prompt_tokens = state.tokenizer.encode(&prompt_text);
    let prompt_len = prompt_tokens.len().max(1);
    state
        .metrics
        .tokens_prompt_total
        .fetch_add(prompt_len as u64, Ordering::Relaxed);
    let req_num = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let req_id = format!("chatcmpl-oxide-{req_num}");

    let slot_request = SlotRequest {
        request_id: req_id.clone(),
        prompt_tokens: if prompt_tokens.is_empty() {
            vec![1]
        } else {
            prompt_tokens.clone()
        },
        max_tokens,
        temperature: payload.temperature.unwrap_or(0.7),
        top_p: payload.top_p.unwrap_or(0.9),
        stream: stream_mode,
    };

    let target_pipeline = state.resolve_pipeline(&payload.model).await;
    let tokenizer = Arc::clone(&state.tokenizer);
    let initial_token = prompt_tokens.last().copied().unwrap_or(1);

    let dfa_opt = if payload.json_schema == Some(true) {
        Some(Arc::clone(&state.dfa_grammar))
    } else {
        None
    };

    // High-throughput Continuous Batching path (zero lock contention on hot loop)
    if let Some(engine) = &state.batch_engine {
        match engine
            .generate_stream_with_grammar(
                req_id.clone(),
                slot_request.prompt_tokens.clone(),
                max_tokens,
                slot_request.temperature,
                slot_request.top_p,
                dfa_opt,
            )
            .await
        {
            Ok(mut token_rx) => {
                if stream_mode {
                    let metrics = Arc::clone(&state.metrics);
                    let stream = async_stream::stream! {
                        let _permit = permit;
                        let mut first = true;
                        let mut last_tok_time = t_req_start;

                        while let Some(event) = token_rx.recv().await {
                            let now = std::time::Instant::now();
                            if first {
                                metrics.ttft.observe_us(now.duration_since(t_req_start).as_micros() as u64);
                            } else {
                                metrics.tpot.observe_us(now.duration_since(last_tok_time).as_micros() as u64);
                            }
                            last_tok_time = now;
                            metrics.tokens_generated_total.fetch_add(1, Ordering::Relaxed);

                            let token_str = tokenizer.decode_token(event.token_id);
                            let chunk = ChatCompletionChunk {
                                id: req_id.clone(),
                                object: "chat.completion.chunk".to_string(),
                                created: 1_728_000_000,
                                model: payload.model.clone(),
                                choices: vec![ChatCompletionChunkChoice {
                                    index: 0,
                                    delta: ChatCompletionChunkDelta {
                                        content: Some(token_str),
                                        role: if first { Some("assistant".to_string()) } else { None },
                                    },
                                    finish_reason: event.finish_reason.clone(),
                                }],
                            };

                            first = false;
                            let json_data = serde_json::to_string(&chunk).unwrap_or_default();
                            yield Ok::<Event, Infallible>(Event::default().data(json_data));

                            if event.is_terminal {
                                break;
                            }
                        }
                        metrics.requests_2xx.fetch_add(1, Ordering::Relaxed);
                        metrics.active_requests.fetch_sub(1, Ordering::Relaxed);
                        yield Ok::<Event, Infallible>(Event::default().data("[DONE]"));
                    };
                    return Sse::new(stream).into_response();
                }

                let mut generated_text = String::new();
                let mut completion_tokens = 0;
                let mut first = true;
                let mut last_tok_time = t_req_start;

                while let Some(event) = token_rx.recv().await {
                    let now = std::time::Instant::now();
                    if first {
                        state
                            .metrics
                            .ttft
                            .observe_us(now.duration_since(t_req_start).as_micros() as u64);
                        first = false;
                    } else {
                        state
                            .metrics
                            .tpot
                            .observe_us(now.duration_since(last_tok_time).as_micros() as u64);
                    }
                    last_tok_time = now;
                    generated_text.push_str(&tokenizer.decode_token(event.token_id));
                    completion_tokens += 1;
                    if event.is_terminal {
                        break;
                    }
                }
                state
                    .metrics
                    .tokens_generated_total
                    .fetch_add(completion_tokens as u64, Ordering::Relaxed);
                state.metrics.requests_2xx.fetch_add(1, Ordering::Relaxed);
                state
                    .metrics
                    .active_requests
                    .fetch_sub(1, Ordering::Relaxed);
                drop(permit);

                let response = ChatCompletionResponse {
                    id: req_id,
                    object: "chat.completion".to_string(),
                    created: 1_728_000_000,
                    model: payload.model,
                    choices: vec![ChatCompletionChoice {
                        index: 0,
                        message: ChatCompletionChoiceMessage {
                            role: "assistant".to_string(),
                            content: generated_text,
                        },
                        finish_reason: "stop".to_string(),
                    }],
                    usage: UsageStatistics {
                        prompt_tokens: prompt_len,
                        completion_tokens,
                        total_tokens: prompt_len + completion_tokens,
                    },
                };
                return Json(response).into_response();
            }
            Err(e) => {
                state
                    .metrics
                    .active_requests
                    .fetch_sub(1, Ordering::Relaxed);
                state.metrics.requests_429.fetch_add(1, Ordering::Relaxed);
                drop(permit);
                tracing::warn!("ContinuousBatchingEngine enqueue rejected: {e}");
                return (
                    axum::http::StatusCode::TOO_MANY_REQUESTS,
                    [(axum::http::header::RETRY_AFTER, "1")],
                    Json(serde_json::json!({
                        "error": {
                            "message": format!("Inference queue full: {e}"),
                            "type": "rate_limit_error",
                            "code": 429
                        }
                    })),
                )
                    .into_response();
            }
        }
    }

    // Acquire RAII slot lease for single-request pipeline fallback
    let Some(slot_guard) = LeasedSlotGuard::lease(&state.slot_manager, slot_request.clone()).await
    else {
        return (
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "error": {
                    "message": "All inference slots busy (concurrency limit reached)",
                    "type": "server_error",
                    "code": 503
                }
            })),
        )
            .into_response();
    };

    let prefill_tokens = if prompt_tokens.len() > 1 {
        &prompt_tokens[..prompt_tokens.len() - 1]
    } else {
        &[]
    };
    if !prefill_tokens.is_empty() {
        let mut pipeline = target_pipeline.lock().await;
        let _ = pipeline.prefill(req_num, prefill_tokens, slot_guard.slot_id() as u16);
    }

    if stream_mode {
        let pipeline_for_stream = Arc::clone(&target_pipeline);
        let stream = async_stream::stream! {
            let guard = slot_guard;
            let mut cur_token: u32 = initial_token;

            for i in 0..max_tokens {
                let cmd = StepCommand::new(req_num, cur_token, guard.slot_id() as u16, false);
                let res = {
                    let mut pipeline = target_pipeline.lock().await;
                    pipeline.step(&cmd)
                };
                let completion = match res {
                    Ok(c) => c,
                    Err(e) => {
                        tracing::error!("Inference pipeline step failed: {e}");
                        break;
                    }
                };

                cur_token = completion.sampled_token;
                let token_str = tokenizer.decode_token(cur_token);
                let is_last = i == max_tokens - 1 || completion.is_terminal;

                let chunk = ChatCompletionChunk {
                    id: req_id.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created: 1_728_000_000,
                    model: payload.model.clone(),
                    choices: vec![ChatCompletionChunkChoice {
                        index: 0,
                        delta: ChatCompletionChunkDelta {
                            content: Some(token_str),
                            role: if i == 0 { Some("assistant".to_string()) } else { None },
                        },
                        finish_reason: if is_last { Some("stop".to_string()) } else { None },
                    }],
                };

                let json_data = serde_json::to_string(&chunk).unwrap_or_default();
                yield Ok::<Event, Infallible>(Event::default().data(json_data));

                if is_last {
                    break;
                }
            }
            {
                let mut pipeline = pipeline_for_stream.lock().await;
                pipeline.evict_sequence(req_num);
            }
            yield Ok::<Event, Infallible>(Event::default().data("[DONE]"));
        };

        Sse::new(stream).into_response()
    } else {
        let mut generated_text = String::new();
        let mut cur_token: u32 = initial_token;
        let mut completion_tokens = 0;

        for i in 0..max_tokens {
            let cmd = StepCommand::new(req_num, cur_token, slot_guard.slot_id() as u16, false);
            let res = {
                let mut pipeline = target_pipeline.lock().await;
                pipeline.step(&cmd)
            };
            let completion = match res {
                Ok(c) => c,
                Err(e) => {
                    tracing::error!("Inference pipeline step failed: {e}");
                    break;
                }
            };

            cur_token = completion.sampled_token;
            generated_text.push_str(&tokenizer.decode_token(cur_token));
            completion_tokens += 1;

            if completion.is_terminal || i == max_tokens - 1 {
                break;
            }
        }

        {
            let mut pipeline = target_pipeline.lock().await;
            pipeline.evict_sequence(req_num);
        }

        drop(slot_guard);

        let resp = ChatCompletionResponse {
            id: req_id,
            object: "chat.completion".to_string(),
            created: 1_728_000_000,
            model: payload.model,
            choices: vec![ChatCompletionChoice {
                index: 0,
                message: ChatCompletionChoiceMessage {
                    role: "assistant".to_string(),
                    content: generated_text,
                },
                finish_reason: "stop".to_string(),
            }],
            usage: UsageStatistics {
                prompt_tokens: prompt_len,
                completion_tokens,
                total_tokens: prompt_len + completion_tokens,
            },
        };

        Json(resp).into_response()
    }
}

async fn completions_handler(
    State(state): State<ServerState>,
    Json(payload): Json<CompletionRequest>,
) -> impl IntoResponse {
    let max_tokens = payload.max_tokens.unwrap_or(64);
    let prompt_tokens = state.tokenizer.encode(&payload.prompt);
    let prompt_len = prompt_tokens.len().max(1);
    let req_num = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let req_id = format!("cmpl-oxide-{req_num}");

    let slot_request = SlotRequest {
        request_id: req_id.clone(),
        prompt_tokens: if prompt_tokens.is_empty() {
            vec![1]
        } else {
            prompt_tokens.clone()
        },
        max_tokens,
        temperature: payload.temperature.unwrap_or(0.7),
        top_p: payload.top_p.unwrap_or(0.9),
        stream: false,
    };

    let tokenizer = Arc::clone(&state.tokenizer);

    // High-throughput Continuous Batching path for completions
    if let Some(engine) = &state.batch_engine
        && let Ok(mut token_rx) = engine
            .generate_stream(
                req_id.clone(),
                slot_request.prompt_tokens.clone(),
                max_tokens,
                slot_request.temperature,
                slot_request.top_p,
            )
            .await
    {
        let mut generated_text = String::new();
        let mut completion_tokens = 0;

        while let Some(event) = token_rx.recv().await {
            generated_text.push_str(&tokenizer.decode_token(event.token_id));
            completion_tokens += 1;
            if event.is_terminal {
                break;
            }
        }

        let resp = CompletionResponse {
            id: req_id,
            object: "text_completion".to_string(),
            created: 1_728_000_000,
            model: payload.model,
            choices: vec![CompletionChoice {
                text: generated_text,
                index: 0,
                finish_reason: "stop".to_string(),
            }],
            usage: UsageStatistics {
                prompt_tokens: prompt_len,
                completion_tokens,
                total_tokens: prompt_len + completion_tokens,
            },
        };

        return Json(resp).into_response();
    }

    let Some(slot_guard) = LeasedSlotGuard::lease(&state.slot_manager, slot_request.clone()).await
    else {
        return (
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "error": {
                    "message": "All inference slots busy (concurrency limit reached)",
                    "type": "server_error",
                    "code": 503
                }
            })),
        )
            .into_response();
    };

    let sampling_config = SamplingConfig {
        temperature: payload.temperature.unwrap_or(0.7),
        top_p: payload.top_p.unwrap_or(0.9),
        ..SamplingConfig::default()
    };
    let sampler = AcademicSamplerEngine::new(sampling_config);
    let target_pipeline = state.resolve_pipeline(&payload.model).await;

    let prefill_tokens = if prompt_tokens.len() > 1 {
        &prompt_tokens[..prompt_tokens.len() - 1]
    } else {
        &[]
    };
    if !prefill_tokens.is_empty() {
        let mut pipeline = target_pipeline.lock().await;
        let _ = pipeline.prefill(req_num, prefill_tokens, slot_guard.slot_id() as u16);
    }

    let mut generated_text = String::new();
    let mut cur_token: u32 = prompt_tokens.last().copied().unwrap_or(1);
    let mut completion_tokens = 0;
    let mut sampler_state = SamplerState::from_config(&sampler.config);

    for i in 0..max_tokens {
        let cmd = StepCommand::new(req_num, cur_token, slot_guard.slot_id() as u16, false);
        let (completion, logits) = {
            let mut pipeline = target_pipeline.lock().await;
            let completion = match pipeline.step(&cmd) {
                Ok(c) => c,
                Err(e) => {
                    tracing::error!("Inference pipeline step failed: {e}");
                    break;
                }
            };
            let logits = pipeline.logits().map(<[f32]>::to_vec);
            (completion, logits)
        };

        if let Some(mut l) = logits {
            cur_token = sampler
                .sample_token(&mut l, &mut sampler_state, 10)
                .unwrap_or(completion.sampled_token);
        } else {
            cur_token = completion.sampled_token;
        }

        generated_text.push_str(&tokenizer.decode_token(cur_token));
        completion_tokens += 1;

        if completion.is_terminal || i == max_tokens - 1 {
            break;
        }
    }

    {
        let mut pipeline = target_pipeline.lock().await;
        pipeline.evict_sequence(req_num);
    }

    drop(slot_guard);

    let resp = CompletionResponse {
        id: req_id,
        object: "text_completion".to_string(),
        created: 1_728_000_000,
        model: payload.model,
        choices: vec![CompletionChoice {
            text: generated_text,
            index: 0,
            finish_reason: "stop".to_string(),
        }],
        usage: UsageStatistics {
            prompt_tokens: prompt_len,
            completion_tokens,
            total_tokens: prompt_len + completion_tokens,
        },
    };

    Json(resp).into_response()
}

async fn embeddings_handler(
    State(state): State<ServerState>,
    Json(payload): Json<EmbeddingRequest>,
) -> Json<EmbeddingResponse> {
    let inputs: Vec<String> = match payload.input {
        serde_json::Value::String(s) => vec![s],
        serde_json::Value::Array(arr) => arr
            .into_iter()
            .filter_map(|v| v.as_str().map(ToString::to_string))
            .collect(),
        _ => vec!["default".to_string()],
    };

    let target_pipeline = state.resolve_pipeline(&payload.model).await;
    let pipe_lock = target_pipeline.lock().await;

    let mut data = Vec::with_capacity(inputs.len());
    let mut total_tokens = 0;

    for (idx, text) in inputs.iter().enumerate() {
        let tokens = state.tokenizer.encode(text);
        let count = tokens.len().max(1);
        total_tokens += count;

        let vec = pipe_lock
            .extract_sequence_embedding(&tokens)
            .unwrap_or_else(|_| vec![0.0f32; pipe_lock.hidden_dim()]);

        data.push(EmbeddingData {
            object: "embedding".to_string(),
            index: idx,
            embedding: vec,
        });
    }

    Json(EmbeddingResponse {
        object: "list".to_string(),
        data,
        model: payload.model,
        usage: UsageStatistics {
            prompt_tokens: total_tokens,
            completion_tokens: 0,
            total_tokens,
        },
    })
}

static RERANK_REQUEST_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Request for semantic reranking (Cohere / Jina format).
#[derive(Debug, Clone, Deserialize)]
pub struct RerankRequest {
    pub model: String,
    pub query: String,
    pub documents: Vec<String>,
    pub top_n: Option<usize>,
    #[serde(default)]
    pub return_documents: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct RerankDocumentText {
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct RerankDocumentResult {
    pub index: usize,
    pub relevance_score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document: Option<RerankDocumentText>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RerankApiVersion {
    pub version: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct RerankBilledUnits {
    pub search_units: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct RerankMeta {
    pub api_version: RerankApiVersion,
    pub billed_units: RerankBilledUnits,
}

#[derive(Debug, Clone, Serialize)]
pub struct RerankResponse {
    pub id: String,
    pub results: Vec<RerankDocumentResult>,
    pub meta: RerankMeta,
}

async fn rerank_handler(
    State(state): State<ServerState>,
    Json(payload): Json<RerankRequest>,
) -> Json<RerankResponse> {
    let target_pipeline = state.resolve_pipeline(&payload.model).await;
    let pipe_lock = target_pipeline.lock().await;

    let query_tokens = state.tokenizer.encode(&payload.query);
    let mut total_tokens = query_tokens.len().max(1);

    let query_emb = pipe_lock
        .extract_sequence_embedding(&query_tokens)
        .unwrap_or_else(|_| vec![0.0f32; pipe_lock.hidden_dim()]);

    let mut scored_results = Vec::with_capacity(payload.documents.len());

    for (orig_idx, doc_text) in payload.documents.iter().enumerate() {
        let doc_tokens = state.tokenizer.encode(doc_text);
        total_tokens += doc_tokens.len().max(1);

        let doc_emb = pipe_lock
            .extract_sequence_embedding(&doc_tokens)
            .unwrap_or_else(|_| vec![0.0f32; pipe_lock.hidden_dim()]);

        // Dot product between L2-normalized embeddings gives the cosine similarity [-1.0, 1.0]
        let score: f32 = query_emb
            .iter()
            .zip(doc_emb.iter())
            .map(|(&q, &d)| q * d)
            .sum();

        scored_results.push((orig_idx, score, doc_text));
    }

    // Sort descending by relevance score
    scored_results.sort_by(|a, b| b.1.total_cmp(&a.1));

    let top_n = payload
        .top_n
        .unwrap_or(scored_results.len())
        .min(scored_results.len());

    let results: Vec<RerankDocumentResult> = scored_results
        .into_iter()
        .take(top_n)
        .map(|(orig_idx, score, doc_text)| RerankDocumentResult {
            index: orig_idx,
            relevance_score: score,
            document: if payload.return_documents {
                Some(RerankDocumentText {
                    text: doc_text.clone(),
                })
            } else {
                None
            },
        })
        .collect();

    let req_num = RERANK_REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let id = format!("rerank-{req_num:08x}");

    Json(RerankResponse {
        id,
        results,
        meta: RerankMeta {
            api_version: RerankApiVersion {
                version: "1".to_string(),
            },
            billed_units: RerankBilledUnits {
                search_units: 1,
                total_tokens,
            },
        },
    })
}

async fn metrics_handler(State(state): State<ServerState>) -> impl IntoResponse {
    let (active_slots, max_slots) = {
        let mgr = state.slot_manager.lock().await;
        (mgr.total_active_slots(), mgr.max_slots)
    };
    let ready = !state.is_draining.load(Ordering::Acquire);
    let vram = state.vram_probe.as_ref().and_then(|f| f());
    let metrics = state
        .metrics
        .render_prometheus(active_slots, max_slots, ready, vram);

    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4",
        )],
        metrics,
    )
}

/// Request for Edge Computer Vision detection.
#[derive(Debug, Clone, Deserialize)]
pub struct VisionDetectRequest {
    pub model: String,
    pub image_width: usize,
    pub image_height: usize,
    pub rgb_base64: Option<String>,
    pub confidence_threshold: Option<f32>,
    pub iou_threshold: Option<f32>,
}

/// Response containing detected objects with bounding boxes.
#[derive(Debug, Clone, Serialize)]
pub struct VisionDetectResponse {
    pub model: String,
    pub objects: Vec<oxide_models::DetectedObject>,
    pub latency_ms: f32,
}

async fn vision_detect_handler(
    State(_state): State<ServerState>,
    Json(payload): Json<VisionDetectRequest>,
) -> Result<Json<VisionDetectResponse>, (axum::http::StatusCode, Json<serde_json::Value>)> {
    if payload.rgb_base64.is_none() {
        return Err((
            axum::http::StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": {
                    "message": "Missing required 'rgb_base64' payload for image detection",
                    "type": "invalid_request_error",
                    "code": 400
                }
            })),
        ));
    }

    // In accordance with zero-stub production invariants, edge vision detection requires a loaded vision model
    Err((
        axum::http::StatusCode::NOT_IMPLEMENTED,
        Json(serde_json::json!({
            "error": {
                "message": "Object detection requires a vision-language backbone or YOLO checkpoint. Currently loaded architecture is text-only.",
                "type": "unsupported_capability",
                "code": 501
            }
        })),
    ))
}

pub async fn start_server(
    addr: SocketAddr,
    state: ServerState,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let draining = Arc::clone(&state.is_draining);
    let router = create_router(state);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("Oxide-Tech-LLM-Engine serving on http://{}", addr);
    axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            shutdown_signal().await;
            draining.store(true, Ordering::Release);
            tracing::info!(
                "Shutdown signal received; /readyz marked draining, draining in-flight requests"
            );
        })
        .await?;
    tracing::info!("Oxide-Tech-LLM-Engine shutdown cleanly");
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
}
