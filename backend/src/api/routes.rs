//! Axum HTTP router implementing the OpenAI-compatible proxy and ED-KVM control plane.

use std::convert::Infallible;

use axum::{
    extract::{Query, State},
    http::{header, HeaderName, HeaderValue, Method, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use futures::stream;
use tower_http::cors::{Any, CorsLayer};

use crate::api::dto::{
    AnalogyRequest, AnalogyResponse, ChatChoice, ChatChunkChoice, ChatChunkDelta,
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatResponseMessage,
    ChatUsage, ConfigUpdateResponse, EdkvmResponseMeta, HealthResponse, InteractiveQueryRequest,
    InteractiveQueryResponse, LatestBenchmarkResponse, ModelDescriptor, ModelListResponse,
    PersistAction, PersistRequest, PersistResponse, PrecisionPresetResponse, QaEvalPresetResponse,
    QaEvalRequest, QaPresetQuestionItem, QaPresetSeedItem, TracesQueryParams, TracesResponse,
};
use crate::api::state::AppState;
use crate::benchmarks::{
    default_qa_question_list, default_qa_seed_list, long_engineering_80_questions,
    long_engineering_qa_list, normalize_qa_inputs, production_stress_pairs,
    run_adversarial_benchmark, run_custom_qa_evaluation, run_precision_benchmark,
    PrecisionBenchmarkReport, QaEvalReport,
};
use crate::domain::{
    current_epoch_ms, BenchmarkReport, EdkvmConfig, EdkvmError, EdkvmMetrics, EdkvmResult,
    PartialEdkvmConfig, RouteTier,
};
use crate::pipeline::ProcessQueryOptions;

const HEADER_ROUTE: HeaderName = HeaderName::from_static("x-edkvm-route");
const HEADER_RISK: HeaderName = HeaderName::from_static("x-edkvm-risk");
const HEADER_LAMBDA: HeaderName = HeaderName::from_static("x-edkvm-lambda");
const HEADER_TOKENS_SAVED: HeaderName = HeaderName::from_static("x-edkvm-tokens-saved");

fn route_wire_str(route: RouteTier) -> &'static str {
    match route {
        RouteTier::LocalDirect => "LOCAL_DIRECT",
        RouteTier::SurgicalPatch => "SURGICAL_PATCH",
        RouteTier::FullOracle => "FULL_ORACLE",
    }
}

fn attach_edkvm_headers(
    headers: &mut axum::http::HeaderMap,
    route: RouteTier,
    risk_score: f64,
    lambda: f64,
    tokens_saved: usize,
) {
    if let Ok(val) = HeaderValue::from_str(route_wire_str(route)) {
        headers.insert(HEADER_ROUTE, val);
    }
    if let Ok(val) = HeaderValue::from_str(&risk_score.to_string()) {
        headers.insert(HEADER_RISK, val);
    }
    if let Ok(val) = HeaderValue::from_str(&lambda.to_string()) {
        headers.insert(HEADER_LAMBDA, val);
    }
    if let Ok(val) = HeaderValue::from_str(&tokens_saved.to_string()) {
        headers.insert(HEADER_TOKENS_SAVED, val);
    }
}

/// Build the complete Axum router with CORS and trace middleware.
pub fn build_router(state: AppState) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers([header::CONTENT_TYPE, header::AUTHORIZATION])
        .expose_headers([
            HEADER_ROUTE,
            HEADER_RISK,
            HEADER_LAMBDA,
            HEADER_TOKENS_SAVED,
        ]);

    Router::new()
        .route("/healthz", get(healthz))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/edkvm/metrics", get(get_metrics))
        .route("/v1/edkvm/traces", get(get_traces))
        .route("/v1/edkvm/query", post(run_query))
        .route("/v1/edkvm/benchmark", post(run_benchmark))
        .route("/v1/edkvm/benchmark/latest", get(get_latest_benchmark))
        .route("/v1/edkvm/qa-eval/preset", get(get_qa_preset))
        .route("/v1/edkvm/qa-eval", post(run_qa_eval))
        .route(
            "/v1/edkvm/precision-benchmark/preset",
            get(get_precision_preset),
        )
        .route("/v1/edkvm/precision-benchmark", post(run_precision))
        .route("/v1/edkvm/analogy", post(run_analogy))
        .route("/v1/edkvm/config", get(get_config).post(update_config))
        .route("/v1/edkvm/persist", post(handle_persist))
        .layer(cors)
        .with_state(state)
}

async fn healthz() -> Json<HealthResponse> {
    Json(HealthResponse { ok: true })
}

async fn list_models() -> Json<ModelListResponse> {
    Json(ModelListResponse {
        object: "list",
        data: vec![ModelDescriptor {
            id: "edkvm-manifold-proxy",
            object: "model",
            created: current_epoch_ms() / 1000,
            owned_by: "ed-kvm-middleware",
        }],
    })
}

async fn chat_completions(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> EdkvmResult<Response> {
    if req.messages.is_empty() {
        return Err(EdkvmError::InvalidInput(
            "messages array is required and must be non-empty".into(),
        ));
    }

    let mut extracted: Option<String> = None;
    for msg in req.messages.iter().rev() {
        if msg.role == "user" {
            extracted = Some(msg.content.clone().into_text());
            break;
        }
    }
    let query_text = match extracted {
        Some(text) => text,
        None => req
            .messages
            .last()
            .map(|m| m.content.clone().into_text())
            .unwrap_or_default(),
    };

    if query_text.trim().is_empty() {
        return Err(EdkvmError::InvalidInput("Empty prompt content".into()));
    }

    let (trace, deferred) = {
        let mut engine = state.engine.lock().await;
        engine
            .process_query(
                query_text.trim(),
                ProcessQueryOptions {
                    sync_background: false,
                    ..Default::default()
                },
            )
            .await?
    };
    state.dispatch_evolution(deferred);

    let model_id = req
        .model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| "edkvm-manifold-proxy".to_string());
    let completion_id = format!("chatcmpl-{}", trace.trace_id);
    let created = trace.timestamp / 1000;

    if req.stream.unwrap_or(false) {
        let chars: Vec<char> = trace.response_text.chars().collect();
        let mut events: Vec<Result<Event, Infallible>> = Vec::new();
        if chars.is_empty() {
            let chunk = ChatCompletionChunk {
                id: completion_id.clone(),
                object: "chat.completion.chunk",
                created,
                model: model_id.clone(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatChunkDelta {
                        content: Some(String::new()),
                    },
                    finish_reason: None,
                }],
            };
            if let Ok(json) = serde_json::to_string(&chunk) {
                events.push(Ok(Event::default().data(json)));
            }
        } else {
            for part in chars.chunks(16) {
                let piece: String = part.iter().collect();
                let chunk = ChatCompletionChunk {
                    id: completion_id.clone(),
                    object: "chat.completion.chunk",
                    created,
                    model: model_id.clone(),
                    choices: vec![ChatChunkChoice {
                        index: 0,
                        delta: ChatChunkDelta {
                            content: Some(piece),
                        },
                        finish_reason: None,
                    }],
                };
                if let Ok(json) = serde_json::to_string(&chunk) {
                    events.push(Ok(Event::default().data(json)));
                }
            }
        }

        let stop_chunk = ChatCompletionChunk {
            id: completion_id,
            object: "chat.completion.chunk",
            created,
            model: model_id,
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatChunkDelta { content: None },
                finish_reason: Some("stop"),
            }],
        };
        if let Ok(json) = serde_json::to_string(&stop_chunk) {
            events.push(Ok(Event::default().data(json)));
        }
        events.push(Ok(Event::default().data("[DONE]")));

        let mut response = Sse::new(stream::iter(events))
            .keep_alive(KeepAlive::default())
            .into_response();
        attach_edkvm_headers(
            response.headers_mut(),
            trace.route,
            trace.risk_score,
            trace.lambda_at_decision,
            trace.tokens_saved_est,
        );
        return Ok(response);
    }

    let completion_tokens = ((trace.response_text.chars().count() as f64) * 1.1).round() as usize;
    let payload = ChatCompletionResponse {
        id: completion_id,
        object: "chat.completion",
        created,
        model: model_id,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatResponseMessage {
                role: "assistant",
                content: trace.response_text,
            },
            finish_reason: "stop",
        }],
        usage: ChatUsage {
            prompt_tokens: trace.tokens_prompt_est,
            completion_tokens: completion_tokens.max(12),
            total_tokens: trace.tokens_oracle_used,
        },
        edkvm: EdkvmResponseMeta {
            route: trace.route,
            risk_score: trace.risk_score,
            lambda_t: trace.lambda_at_decision,
            sheaf_energy: trace.sheaf_energy_after,
            tokens_saved: trace.tokens_saved_est,
        },
    };

    let mut response = (StatusCode::OK, Json(payload)).into_response();
    attach_edkvm_headers(
        response.headers_mut(),
        trace.route,
        trace.risk_score,
        trace.lambda_at_decision,
        trace.tokens_saved_est,
    );
    Ok(response)
}

async fn get_metrics(State(state): State<AppState>) -> Json<EdkvmMetrics> {
    let engine = state.engine.lock().await;
    Json(engine.metrics())
}

async fn get_traces(
    State(state): State<AppState>,
    Query(params): Query<TracesQueryParams>,
) -> Json<TracesResponse> {
    let limit = params.limit.unwrap_or(25).clamp(1, 60);
    let engine = state.engine.lock().await;
    Json(TracesResponse {
        traces: engine.recent_traces(limit),
    })
}

async fn run_query(
    State(state): State<AppState>,
    Json(req): Json<InteractiveQueryRequest>,
) -> EdkvmResult<Json<InteractiveQueryResponse>> {
    let trimmed = req.query.trim();
    if trimmed.is_empty() {
        return Err(EdkvmError::InvalidInput("Query text is required.".into()));
    }
    let sync_background = req.sync_background.unwrap_or(true);

    let (trace, deferred, metrics) = {
        let mut engine = state.engine.lock().await;
        let (trace, deferred) = engine
            .process_query(
                trimmed,
                ProcessQueryOptions {
                    sync_background,
                    ..Default::default()
                },
            )
            .await?;
        let metrics = engine.metrics();
        (trace, deferred, metrics)
    };
    state.dispatch_evolution(deferred);

    Ok(Json(InteractiveQueryResponse { trace, metrics }))
}

async fn run_benchmark(State(state): State<AppState>) -> EdkvmResult<Json<BenchmarkReport>> {
    let report = run_adversarial_benchmark().await?;
    {
        let mut latest = state.last_benchmark.write().await;
        *latest = Some(report.clone());
    }
    Ok(Json(report))
}

async fn get_latest_benchmark(State(state): State<AppState>) -> Json<LatestBenchmarkResponse> {
    let latest = state.last_benchmark.read().await.clone();
    Json(LatestBenchmarkResponse { report: latest })
}

async fn get_qa_preset() -> Json<QaEvalPresetResponse> {
    let qa_list = default_qa_seed_list()
        .into_iter()
        .map(|item| QaPresetSeedItem {
            question: item.question,
            answer: item.answer,
        })
        .collect();
    let question_list = default_qa_question_list()
        .into_iter()
        .map(|item| QaPresetQuestionItem {
            question: item.question,
            expected_qa_index: item.expected_qa_index,
        })
        .collect();
    Json(QaEvalPresetResponse {
        qa_list,
        question_list,
    })
}

async fn run_qa_eval(Json(req): Json<QaEvalRequest>) -> EdkvmResult<Json<QaEvalReport>> {
    let raw_qa = req.qa_list.or(req.qa_list_camel).unwrap_or_default();
    let raw_questions = req
        .question_list
        .or(req.question_list_camel)
        .unwrap_or_default();

    let (qa_list, question_list) = if !raw_qa.is_empty() && !raw_questions.is_empty() {
        normalize_qa_inputs(&raw_qa, &raw_questions)
    } else {
        (default_qa_seed_list(), default_qa_question_list())
    };

    let pre_warm = req.pre_warm_crc.unwrap_or(true);
    let cosine_thresh = req.cosine_threshold.unwrap_or(0.72).clamp(0.1, 0.99);
    let report =
        run_custom_qa_evaluation(&qa_list, &question_list, pre_warm, cosine_thresh).await?;
    Ok(Json(report))
}

async fn get_precision_preset() -> Json<PrecisionPresetResponse> {
    let seeds = long_engineering_qa_list();
    let variants = long_engineering_80_questions();
    let stress = production_stress_pairs();
    Json(PrecisionPresetResponse {
        seed_count: seeds.len(),
        core_query_count: seeds.len() + variants.len(),
        stress_count: stress.len(),
    })
}

async fn run_precision() -> EdkvmResult<Json<PrecisionBenchmarkReport>> {
    let report = run_precision_benchmark().await?;
    Ok(Json(report))
}

async fn run_analogy(
    State(state): State<AppState>,
    Json(req): Json<AnalogyRequest>,
) -> EdkvmResult<Json<AnalogyResponse>> {
    let qa = req.query_a.trim();
    let qb = req.query_b.trim();
    if qa.is_empty() || qb.is_empty() {
        return Err(EdkvmError::InvalidInput(
            "Both queryA and queryB are required.".into(),
        ));
    }
    let mut engine = state.engine.lock().await;
    Ok(Json(engine.run_algebra_diagnostics(qa, qb)))
}

async fn get_config(State(state): State<AppState>) -> Json<EdkvmConfig> {
    let engine = state.engine.lock().await;
    Json(engine.config.clone())
}

async fn update_config(
    State(state): State<AppState>,
    Json(partial): Json<PartialEdkvmConfig>,
) -> Json<ConfigUpdateResponse> {
    let mut engine = state.engine.lock().await;
    let config = engine.update_config(partial);
    let metrics = engine.metrics();
    Json(ConfigUpdateResponse { config, metrics })
}

async fn handle_persist(
    State(state): State<AppState>,
    Json(req): Json<PersistRequest>,
) -> EdkvmResult<Json<PersistResponse>> {
    let mut engine = state.engine.lock().await;
    match req.action {
        PersistAction::Save => {
            let saved = engine.save_checkpoint()?;
            Ok(Json(PersistResponse {
                ok: true,
                action: PersistAction::Save,
                saved_path: Some(saved.saved_path),
                saved_at: Some(saved.saved_at),
                metrics: engine.metrics(),
            }))
        }
        PersistAction::Load => {
            let loaded = engine.load_checkpoint()?;
            Ok(Json(PersistResponse {
                ok: loaded,
                action: PersistAction::Load,
                saved_path: None,
                saved_at: None,
                metrics: engine.metrics(),
            }))
        }
        PersistAction::Reset => {
            engine.reset();
            Ok(Json(PersistResponse {
                ok: true,
                action: PersistAction::Reset,
                saved_path: None,
                saved_at: None,
                metrics: engine.metrics(),
            }))
        }
    }
}
