use crate::{
    config::{HistoryBackend, RouterConfig, TraceConfig},
    core::{WorkerRegistry, WorkerType},
    data_connector::{MemoryResponseStorage, NoOpResponseStorage, SharedResponseStorage},
    logging::{self, LoggingConfig},
    metrics::{self, PrometheusConfig},
    middleware::{self, QueuedRequest, TokenBucket},
    policies::PolicyRegistry,
    protocols::{
        spec::{
            ChatCompletionRequest, CompletionRequest, EmbeddingRequest, GenerateRequest,
            InferenceGenerateRequest, RerankRequest, V1RerankReqInput,
        },
        worker_spec::{WorkerApiResponse, WorkerConfigRequest, WorkerErrorResponse},
    },
    routers::{
        router_manager::{RouterId, RouterManager},
        RouterFactory, RouterTrait,
    },
    service_discovery::{start_service_discovery, ServiceDiscoveryConfig},
};
use axum::{
    extract::{DefaultBodyLimit, Path, Query, Request, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{delete, get, post},
    serve, Json, Router,
};
use lru::LruCache;
use parking_lot::Mutex;
use reqwest::Client;
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    num::NonZeroUsize,
    sync::atomic::{AtomicBool, Ordering},
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{net::TcpListener, signal, spawn};
use tracing::{error, info, warn, Level};

pub const DEFAULT_API_KEY_CACHE_CAPACITY: usize = 10_000;
pub const DEFAULT_API_KEY_NEGATIVE_CACHE_CAPACITY: usize = 64;
pub const DEFAULT_API_KEY_CACHE_TTL: Duration = Duration::from_secs(60);
pub const DEFAULT_API_KEY_NEGATIVE_CACHE_TTL: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, Debug)]
struct ApiKeyCacheEntry {
    valid: bool,
    expires_at: Instant,
}

struct ApiKeyCacheState {
    positive: Option<LruCache<[u8; 32], ApiKeyCacheEntry>>,
    negative: Option<LruCache<[u8; 32], ApiKeyCacheEntry>>,
}

/// Bounded, TTL-enforcing LRU cache for API key validation results.
///
/// Tokens are hashed with SHA-256 before lookup or insertion so raw credentials
/// are never retained in memory. Positive (valid) and negative (invalid) results
/// are stored in separate bounded LRU tiers so an unauthenticated flood of
/// distinct invalid tokens cannot evict active valid keys or exhaust memory.
pub struct ApiKeyCache {
    state: Mutex<ApiKeyCacheState>,
    positive_ttl: Duration,
    negative_ttl: Duration,
}

impl Default for ApiKeyCache {
    fn default() -> Self {
        Self::new(
            DEFAULT_API_KEY_CACHE_CAPACITY,
            DEFAULT_API_KEY_CACHE_TTL,
            DEFAULT_API_KEY_NEGATIVE_CACHE_CAPACITY,
            DEFAULT_API_KEY_NEGATIVE_CACHE_TTL,
        )
    }
}

impl ApiKeyCache {
    pub fn new(
        positive_capacity: usize,
        positive_ttl: Duration,
        negative_capacity: usize,
        negative_ttl: Duration,
    ) -> Self {
        let positive = NonZeroUsize::new(positive_capacity).map(LruCache::sparse);
        let negative = NonZeroUsize::new(negative_capacity).map(LruCache::sparse);
        Self {
            state: Mutex::new(ApiKeyCacheState { positive, negative }),
            positive_ttl,
            negative_ttl,
        }
    }

    fn hash_token(token: &str) -> [u8; 32] {
        Sha256::digest(token.as_bytes()).into()
    }

    pub fn get(&self, token: &str) -> Option<bool> {
        self.get_at(token, Instant::now())
    }

    fn get_at(&self, token: &str, now: Instant) -> Option<bool> {
        let key = Self::hash_token(token);
        let mut state = self.state.lock();

        if let Some(positive) = state.positive.as_mut() {
            if let Some(entry) = positive.get(&key).copied() {
                if now < entry.expires_at {
                    return Some(entry.valid);
                }
                positive.pop(&key);
            }
        }

        if let Some(negative) = state.negative.as_mut() {
            if let Some(entry) = negative.get(&key).copied() {
                if now < entry.expires_at {
                    return Some(entry.valid);
                }
                negative.pop(&key);
            }
        }

        None
    }

    pub fn insert(&self, token: &str, valid: bool) {
        self.insert_at(token, valid, Instant::now());
    }

    fn insert_at(&self, token: &str, valid: bool, now: Instant) {
        let key = Self::hash_token(token);
        let mut state = self.state.lock();

        if valid {
            if let Some(negative) = state.negative.as_mut() {
                negative.pop(&key);
            }
            if !self.positive_ttl.is_zero() {
                if let (Some(positive), Some(expires_at)) =
                    (state.positive.as_mut(), now.checked_add(self.positive_ttl))
                {
                    positive.put(
                        key,
                        ApiKeyCacheEntry {
                            valid: true,
                            expires_at,
                        },
                    );
                }
            }
        } else {
            if let Some(positive) = state.positive.as_mut() {
                positive.pop(&key);
            }
            if !self.negative_ttl.is_zero() {
                if let (Some(negative), Some(expires_at)) =
                    (state.negative.as_mut(), now.checked_add(self.negative_ttl))
                {
                    negative.put(
                        key,
                        ApiKeyCacheEntry {
                            valid: false,
                            expires_at,
                        },
                    );
                }
            }
        }
    }

    pub fn positive_len(&self) -> usize {
        self.state.lock().positive.as_ref().map_or(0, LruCache::len)
    }

    pub fn negative_len(&self) -> usize {
        self.state.lock().negative.as_ref().map_or(0, LruCache::len)
    }
}

#[derive(Clone)]
pub struct AppContext {
    pub client: Client,
    pub router_config: RouterConfig,
    pub rate_limiter: Arc<TokenBucket>,
    pub worker_registry: Arc<WorkerRegistry>,
    pub policy_registry: Arc<PolicyRegistry>,
    pub router_manager: Option<Arc<RouterManager>>,
    pub response_storage: SharedResponseStorage,
    pub api_key_cache: Arc<ApiKeyCache>,
    pub api_key_validation_urls: Arc<Vec<String>>,
}

impl AppContext {
    pub fn new(
        router_config: RouterConfig,
        client: Client,
        max_concurrent_requests: usize,
        rate_limit_tokens_per_second: Option<usize>,
        api_key_validation_urls: Vec<String>,
    ) -> Result<Self, String> {
        let rate_limit_tokens = rate_limit_tokens_per_second.unwrap_or(max_concurrent_requests);
        let rate_limiter = Arc::new(TokenBucket::new(max_concurrent_requests, rate_limit_tokens));

        let worker_registry = Arc::new(WorkerRegistry::new());
        let policy_registry = Arc::new(PolicyRegistry::new(router_config.policy.clone()));

        let router_manager = None;

        // Initialize response storage based on configuration
        let response_storage: SharedResponseStorage = match router_config.history_backend {
            HistoryBackend::Memory => Arc::new(MemoryResponseStorage::new()),
            HistoryBackend::None => Arc::new(NoOpResponseStorage::new()),
        };

        Ok(Self {
            client,
            router_config,
            rate_limiter,
            worker_registry,
            policy_registry,
            router_manager,
            response_storage,
            api_key_cache: Arc::new(ApiKeyCache::default()),
            api_key_validation_urls: Arc::new(api_key_validation_urls),
        })
    }
}

#[derive(Clone)]
pub struct AppState {
    pub router: Arc<dyn RouterTrait>,
    pub context: Arc<AppContext>,
    pub concurrency_queue_tx: Option<tokio::sync::mpsc::Sender<QueuedRequest>>,
    pub router_manager: Option<Arc<RouterManager>>,
}

// Fallback handler for unmatched routes
async fn sink_handler() -> Response {
    StatusCode::NOT_FOUND.into_response()
}

/// Transparent proxy handler for unmatched routes
/// Routes requests through the router's route_transparent method
async fn transparent_proxy_handler(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let headers = req.headers().clone();

    // Check authorization
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    // Extract path and method
    let path = req.uri().path().to_string();
    let method = req.method().clone();

    // Read body
    let body_bytes = match axum::body::to_bytes(req.into_body(), usize::MAX).await {
        Ok(bytes) => bytes,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                format!("Failed to read request body: {}", e),
            )
                .into_response()
        }
    };

    // Parse body as JSON
    let body_json: serde_json::Value = if body_bytes.is_empty() {
        serde_json::Value::Null
    } else {
        match serde_json::from_slice(&body_bytes) {
            Ok(json) => json,
            Err(e) => {
                return (StatusCode::BAD_REQUEST, format!("Invalid JSON body: {}", e))
                    .into_response()
            }
        }
    };

    // Route through transparent proxy
    state
        .router
        .route_transparent(Some(&headers), &path, &method, body_json)
        .await
}

// Health check endpoints
async fn liveness(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let headers = req.headers().clone();
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.liveness()
}

async fn readiness(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let headers = req.headers().clone();
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.readiness()
}

async fn health(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let headers = req.headers().clone();
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.health(req).await
}

async fn health_generate(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let headers = req.headers().clone();
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.health_generate(req).await
}

async fn get_server_info(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let headers = req.headers().clone();
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.get_server_info(req).await
}

async fn v1_models(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let headers = req.headers().clone();
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.get_models(req).await
}

async fn get_model_info(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let headers = req.headers().clone();
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.get_model_info(req).await
}

// Generation endpoints
// The RouterTrait now accepts optional headers and typed body directly
async fn generate(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<GenerateRequest>,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state
        .router
        .route_generate(Some(&headers), &body, None)
        .await
}

async fn inference_generate(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<InferenceGenerateRequest>,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state
        .router
        .route_inference_generate(Some(&headers), &body, None)
        .await
}

async fn v1_chat_completions(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<ChatCompletionRequest>,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.route_chat(Some(&headers), &body, None).await
}

async fn v1_completions(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<CompletionRequest>,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state
        .router
        .route_completion(Some(&headers), &body, None)
        .await
}

async fn rerank(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<RerankRequest>,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.route_rerank(Some(&headers), &body, None).await
}

async fn v1_rerank(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<V1RerankReqInput>,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state
        .router
        .route_rerank(Some(&headers), &body.into(), None)
        .await
}

async fn v1_responses(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<serde_json::Value>,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state
        .router
        .route_transparent(Some(&headers), "/v1/responses", &http::Method::POST, body)
        .await
}

async fn v1_embeddings(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<EmbeddingRequest>,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state
        .router
        .route_embeddings(Some(&headers), &body, None)
        .await
}

async fn v1_responses_get(
    State(state): State<Arc<AppState>>,
    Path(response_id): Path<String>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state
        .router
        .get_response(Some(&headers), &response_id)
        .await
}

async fn v1_responses_cancel(
    State(state): State<Arc<AppState>>,
    Path(response_id): Path<String>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state
        .router
        .cancel_response(Some(&headers), &response_id)
        .await
}

async fn v1_responses_delete(
    State(state): State<Arc<AppState>>,
    Path(response_id): Path<String>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    // Python server does not support this yet
    state
        .router
        .delete_response(Some(&headers), &response_id)
        .await
}

async fn v1_responses_list_input_items(
    State(state): State<Arc<AppState>>,
    Path(response_id): Path<String>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    // Python server does not support this yet
    state
        .router
        .list_response_input_items(Some(&headers), &response_id)
        .await
}

const AUTH_FAILURE_MESSAGE: &str =
    "You must provide a valid API key. Obtain one from http://helmholtz.cloud";

// ---------- Worker management endpoints (Legacy) ----------

#[derive(Deserialize)]
struct UrlQuery {
    url: String,
}

async fn authorize_request(
    state: &Arc<AppState>,
    headers: &http::HeaderMap,
) -> Result<(), Response> {
    let validation_urls = state.context.api_key_validation_urls.as_ref();
    if validation_urls.is_empty() {
        return Ok(());
    }

    let auth_header = headers
        .get(http::header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();

    let token = auth_header
        .strip_prefix("Bearer ")
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| (StatusCode::UNAUTHORIZED, AUTH_FAILURE_MESSAGE).into_response())?;

    if let Some(valid) = state.context.api_key_cache.get(token) {
        if valid {
            return Ok(());
        }
        return Err((StatusCode::UNAUTHORIZED, AUTH_FAILURE_MESSAGE).into_response());
    }

    let mut validated = false;
    let mut had_transient_error = false;
    for url in validation_urls {
        match state
            .context
            .client
            .get(url)
            .header(http::header::AUTHORIZATION, format!("Bearer {token}"))
            .send()
            .await
        {
            Ok(response) if response.status() == StatusCode::OK => {
                validated = true;
                break;
            }
            Ok(response)
                if response.status().is_server_error()
                    || response.status() == StatusCode::TOO_MANY_REQUESTS =>
            {
                warn!(
                    "Transient validation error from {url}: status {}",
                    response.status()
                );
                had_transient_error = true;
            }
            Ok(_) => {
                continue;
            }
            Err(err) => {
                warn!("Failed to validate API key against {url}: {err}");
                had_transient_error = true;
            }
        }
    }

    if validated {
        state.context.api_key_cache.insert(token, true);
        Ok(())
    } else {
        if !had_transient_error {
            state.context.api_key_cache.insert(token, false);
        }
        Err((StatusCode::UNAUTHORIZED, AUTH_FAILURE_MESSAGE).into_response())
    }
}

async fn add_worker(
    State(state): State<Arc<AppState>>,
    Query(UrlQuery { url }): Query<UrlQuery>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    match state.router.add_worker(&url).await {
        Ok(message) => (StatusCode::OK, message).into_response(),
        Err(error) => (StatusCode::BAD_REQUEST, error).into_response(),
    }
}

async fn list_workers(State(state): State<Arc<AppState>>, headers: http::HeaderMap) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    let worker_list = state.router.get_worker_urls();
    Json(serde_json::json!({ "urls": worker_list })).into_response()
}

async fn remove_worker(
    State(state): State<Arc<AppState>>,
    Query(UrlQuery { url }): Query<UrlQuery>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.remove_worker(&url);
    (
        StatusCode::OK,
        format!("Successfully removed worker: {url}"),
    )
        .into_response()
}

async fn flush_cache(State(state): State<Arc<AppState>>, headers: http::HeaderMap) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.flush_cache().await
}

async fn get_loads(State(state): State<Arc<AppState>>, headers: http::HeaderMap) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    state.router.get_worker_loads().await
}

async fn scheduling_diagnostics(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }
    match state.router.scheduling_diagnostics() {
        Some(diagnostics) => Json(diagnostics).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({
                "enabled": false,
                "error": "This Router does not own Program scheduling"
            })),
        )
            .into_response(),
    }
}

// ---------- Worker management endpoints (RESTful) ----------

/// POST /workers - Add a new worker with full configuration
async fn create_worker(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(config): Json<WorkerConfigRequest>,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    // Check if we have a RouterManager (enable_igw=true)
    if let Some(router_manager) = &state.router_manager {
        // Call RouterManager's add_worker method directly with the full config
        match router_manager.add_worker(config).await {
            Ok(response) => (StatusCode::OK, Json(response)).into_response(),
            Err(error) => (StatusCode::BAD_REQUEST, Json(error)).into_response(),
        }
    } else {
        // In single router mode, use the router's add_worker with basic config
        match state.router.add_worker(&config.url).await {
            Ok(message) => {
                let response = WorkerApiResponse {
                    success: true,
                    message,
                    worker: None,
                };
                (StatusCode::OK, Json(response)).into_response()
            }
            Err(error) => {
                let error_response = WorkerErrorResponse {
                    error,
                    code: "ADD_WORKER_FAILED".to_string(),
                };
                (StatusCode::BAD_REQUEST, Json(error_response)).into_response()
            }
        }
    }
}

async fn list_workers_rest(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    if let Some(router_manager) = &state.router_manager {
        let response = router_manager.list_workers();
        Json(response).into_response()
    } else {
        // In single router mode, get detailed worker info from registry
        let workers = state.context.worker_registry.get_all();
        let response = serde_json::json!({
            "workers": workers.iter().map(|worker| {
                let mut worker_info = serde_json::json!({
                    "url": worker.url(),
                    "model_id": worker.model_id(),
                    "worker_type": match worker.worker_type() {
                        WorkerType::Regular => "regular",
                        WorkerType::Prefill { .. } => "prefill",
                        WorkerType::Decode => "decode",
                    },
                    "is_healthy": worker.is_healthy(),
                    "load": worker.load(),
                    "connection_mode": format!("{:?}", worker.connection_mode()),
                    "priority": worker.priority(),
                    "cost": worker.cost(),
                });

                // Add bootstrap_port for Prefill workers
                if let WorkerType::Prefill { bootstrap_port } = worker.worker_type() {
                    worker_info["bootstrap_port"] = serde_json::json!(bootstrap_port);
                }

                worker_info
            }).collect::<Vec<_>>(),
            "total": workers.len(),
            "stats": {
                "prefill_count": state.context.worker_registry.get_prefill_workers().len(),
                "decode_count": state.context.worker_registry.get_decode_workers().len(),
                "regular_count": state.context.worker_registry.get_by_type(&WorkerType::Regular).len(),
            }
        });
        Json(response).into_response()
    }
}

/// GET /workers/{url} - Get specific worker info
async fn get_worker(
    State(state): State<Arc<AppState>>,
    Path(url): Path<String>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    if let Some(router_manager) = &state.router_manager {
        if let Some(worker) = router_manager.get_worker(&url) {
            Json(worker).into_response()
        } else {
            let error = WorkerErrorResponse {
                error: format!("Worker {url} not found"),
                code: "WORKER_NOT_FOUND".to_string(),
            };
            (StatusCode::NOT_FOUND, Json(error)).into_response()
        }
    } else {
        let workers = state.router.get_worker_urls();
        if workers.contains(&url) {
            Json(json!({
                "url": url,
                "model_id": "unknown",
                "is_healthy": true
            }))
            .into_response()
        } else {
            let error = WorkerErrorResponse {
                error: format!("Worker {url} not found"),
                code: "WORKER_NOT_FOUND".to_string(),
            };
            (StatusCode::NOT_FOUND, Json(error)).into_response()
        }
    }
}

/// DELETE /workers/{url} - Remove a worker
async fn delete_worker(
    State(state): State<Arc<AppState>>,
    Path(url): Path<String>,
    headers: http::HeaderMap,
) -> Response {
    if let Err(response) = authorize_request(&state, &headers).await {
        return response;
    }

    if let Some(router_manager) = &state.router_manager {
        match router_manager.remove_worker_from_registry(&url) {
            Ok(response) => (StatusCode::OK, Json(response)).into_response(),
            Err(error) => (StatusCode::BAD_REQUEST, Json(error)).into_response(),
        }
    } else {
        // In single router mode, use router's remove_worker
        state.router.remove_worker(&url);
        let response = WorkerApiResponse {
            success: true,
            message: format!("Worker {url} removed successfully"),
            worker: None,
        };
        (StatusCode::OK, Json(response)).into_response()
    }
}

pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub router_config: RouterConfig,
    pub max_payload_size: usize,
    pub wasm_middleware: Option<String>,
    pub wasm_middleware_sha256: Option<String>,
    pub wasm_middleware_routes: Vec<String>,
    pub log_dir: Option<String>,
    pub log_level: Option<String>,
    pub service_discovery_config: Option<ServiceDiscoveryConfig>,
    pub prometheus_config: Option<PrometheusConfig>,
    pub request_timeout_secs: u64,
    pub request_id_headers: Option<Vec<String>>,
    pub trace_config: Option<TraceConfig>,
}

/// Build the Axum application with all routes and middleware using the
/// current runtime OpenTelemetry state.
pub fn build_app(
    app_state: Arc<AppState>,
    max_payload_size: usize,
    request_id_headers: Vec<String>,
    cors_allowed_origins: Vec<String>,
    enable_transparent_proxy: bool,
) -> Router {
    build_app_with_wasm_middleware(
        app_state,
        max_payload_size,
        request_id_headers,
        cors_allowed_origins,
        enable_transparent_proxy,
        crate::otel_trace::is_otel_enabled(),
        None,
    )
}

/// Build the Axum application with an explicit request-tracing toggle.
pub fn build_app_with_request_tracing(
    app_state: Arc<AppState>,
    max_payload_size: usize,
    request_id_headers: Vec<String>,
    cors_allowed_origins: Vec<String>,
    enable_transparent_proxy: bool,
    enable_request_tracing: bool,
) -> Router {
    build_app_with_wasm_middleware(
        app_state,
        max_payload_size,
        request_id_headers,
        cors_allowed_origins,
        enable_transparent_proxy,
        enable_request_tracing,
        None,
    )
}

/// Build the Axum application with optional WASM OnRequest middleware.
pub fn build_app_with_wasm_middleware(
    app_state: Arc<AppState>,
    max_payload_size: usize,
    request_id_headers: Vec<String>,
    cors_allowed_origins: Vec<String>,
    enable_transparent_proxy: bool,
    enable_request_tracing: bool,
    wasm_runtime: Option<Arc<crate::wasm_middleware::WasmMiddlewareRuntime>>,
) -> Router {
    // Layer order on the request path (outer → inner):
    //   concurrency_limit → optional WASM OnRequest → handler
    let mut protected_routes = Router::new()
        .route("/generate", post(generate))
        .route("/inference/v1/generate", post(inference_generate))
        .route("/v1/chat/completions", post(v1_chat_completions))
        .route("/v1/completions", post(v1_completions))
        .route("/rerank", post(rerank))
        .route("/v1/rerank", post(v1_rerank))
        .route("/v1/responses", post(v1_responses))
        .route("/v1/embeddings", post(v1_embeddings))
        .route("/v1/responses/{response_id}", get(v1_responses_get))
        .route(
            "/v1/responses/{response_id}/cancel",
            post(v1_responses_cancel),
        )
        .route("/v1/responses/{response_id}", delete(v1_responses_delete))
        .route(
            "/v1/responses/{response_id}/input",
            get(v1_responses_list_input_items),
        );

    if let Some(runtime) = wasm_runtime {
        protected_routes = protected_routes.route_layer(axum::middleware::from_fn_with_state(
            crate::wasm_middleware::WasmRouteMiddlewareState {
                runtime,
                max_payload_size,
            },
            crate::wasm_middleware::wasm_on_request_middleware,
        ));
    }

    let protected_routes = protected_routes.route_layer(axum::middleware::from_fn_with_state(
        app_state.clone(),
        middleware::concurrency_limit_middleware,
    ));

    let public_routes = Router::new()
        .route("/liveness", get(liveness))
        .route("/readiness", get(readiness))
        .route("/health", get(health))
        .route("/health_generate", get(health_generate))
        .route("/v1/models", get(v1_models))
        .route("/get_model_info", get(get_model_info))
        .route("/get_server_info", get(get_server_info));

    let admin_routes = Router::new()
        .route("/add_worker", post(add_worker))
        .route("/remove_worker", post(remove_worker))
        .route("/list_workers", get(list_workers))
        .route("/flush_cache", post(flush_cache))
        .route("/get_loads", get(get_loads))
        .route("/scheduling/diagnostics", get(scheduling_diagnostics));

    // Worker management routes
    let worker_routes = Router::new()
        .route("/workers", post(create_worker))
        .route("/workers", get(list_workers_rest))
        .route("/workers/{url}", get(get_worker))
        .route("/workers/{url}", delete(delete_worker));

    // Build base app with all routes and middleware
    let base_app = Router::new()
        .merge(protected_routes)
        .merge(public_routes)
        .merge(admin_routes)
        .merge(worker_routes)
        // Request body size limiting
        .layer(DefaultBodyLimit::max(max_payload_size))
        .layer(tower_http::limit::RequestBodyLimitLayer::new(
            max_payload_size,
        ));

    let base_app = if enable_request_tracing {
        base_app.layer(middleware::create_logging_layer())
    } else {
        base_app
    };

    let base_app = base_app
        .layer(middleware::RequestIdLayer::new(request_id_headers))
        .layer(create_cors_layer(cors_allowed_origins));

    // Choose fallback based on transparent proxy mode
    if enable_transparent_proxy {
        base_app
            .fallback(transparent_proxy_handler)
            .with_state(app_state)
    } else {
        base_app.fallback(sink_handler).with_state(app_state)
    }
}

pub async fn startup(config: ServerConfig) -> Result<(), Box<dyn std::error::Error>> {
    println!("DEBUG: Server startup function called");

    // Only initialize logging if not already done (for Python bindings support)
    static LOGGING_INITIALIZED: AtomicBool = AtomicBool::new(false);

    println!("DEBUG: Initializing logging");
    let _log_guard = if !LOGGING_INITIALIZED.swap(true, Ordering::SeqCst) {
        Some(logging::init_logging(
            LoggingConfig {
                level: config
                    .log_level
                    .as_deref()
                    .and_then(|s| match s.to_uppercase().parse::<Level>() {
                        Ok(l) => Some(l),
                        Err(_) => {
                            warn!("Invalid log level string: '{s}'. Defaulting to INFO.");
                            None
                        }
                    })
                    .unwrap_or(Level::INFO),
                json_format: false,
                log_dir: config.log_dir.clone(),
                colorize: true,
                log_file_name: "vllm-router".to_string(),
                log_targets: None,
            },
            config.trace_config.clone(),
        ))
    } else {
        if config.trace_config.is_some() && !crate::otel_trace::is_otel_enabled() {
            warn!(
                "Tracing was requested after logging was already initialized; \
                 the existing subscriber will continue without enabling OpenTelemetry"
            );
        }
        None
    };
    println!("DEBUG: Logging initialized");

    // Initialize prometheus metrics exporter
    println!("DEBUG: Initializing Prometheus metrics");
    if let Some(prometheus_config) = config.prometheus_config {
        metrics::start_prometheus(prometheus_config);
    }
    println!("DEBUG: Prometheus metrics initialized");

    info!(
        "Starting router on {}:{} | mode: {:?} | policy: {:?} | kv_connector: {:?} | max_payload: {}MB",
        config.host,
        config.port,
        config.router_config.mode,
        config.router_config.policy,
        config.router_config.kv_connector,
        config.max_payload_size / (1024 * 1024)
    );

    println!("DEBUG: Creating HTTP client");
    let client = Client::builder()
        .pool_idle_timeout(Some(Duration::from_secs(50)))
        .pool_max_idle_per_host(500)
        .timeout(Duration::from_secs(config.request_timeout_secs))
        .connect_timeout(Duration::from_secs(10))
        .tcp_nodelay(true)
        .tcp_keepalive(Some(Duration::from_secs(30)))
        .build()
        .expect("Failed to create HTTP client");
    println!("DEBUG: HTTP client created");

    // Create the application context with all dependencies
    println!("DEBUG: Creating AppContext");
    let app_context = AppContext::new(
        config.router_config.clone(),
        client.clone(),
        config.router_config.max_concurrent_requests,
        config.router_config.rate_limit_tokens_per_second,
        config.router_config.api_key_validation_urls.clone(),
    )?;
    println!("DEBUG: AppContext created");

    let app_context = Arc::new(app_context);

    // Create the appropriate router based on enable_igw flag
    let (router, router_manager): (Arc<dyn RouterTrait>, Option<Arc<RouterManager>>) =
        if config.router_config.enable_igw {
            info!("Multi-router mode enabled (enable_igw=true)");

            // Create RouterManager with shared registries from AppContext
            let router_manager = Arc::new(RouterManager::new(
                config.router_config.clone(),
                client.clone(),
                app_context.worker_registry.clone(),
                app_context.policy_registry.clone(),
            ));

            // 1. HTTP Regular Router
            match RouterFactory::create_regular_router(
                &[], // Empty worker list - workers added later
                &app_context,
            )
            .await
            {
                Ok(http_regular) => {
                    info!("Created HTTP Regular router");
                    router_manager.register_router(
                        RouterId::new("http-regular".to_string()),
                        Arc::from(http_regular),
                    );
                }
                Err(e) => {
                    warn!("Failed to create HTTP Regular router: {e}");
                }
            }

            // 2. HTTP vLLM PD Router
            match RouterFactory::create_vllm_pd_router(
                &[],
                &[],
                None,
                None,
                None,
                &config.router_config.policy,
                &app_context,
            )
            .await
            {
                Ok(http_pd) => {
                    info!("Created HTTP vLLM PD router");
                    router_manager
                        .register_router(RouterId::new("http-pd".to_string()), Arc::from(http_pd));
                }
                Err(e) => {
                    warn!("Failed to create HTTP vLLM PD router: {e}");
                }
            }

            info!(
                "RouterManager initialized with {} routers",
                router_manager.router_count()
            );
            (
                router_manager.clone() as Arc<dyn RouterTrait>,
                Some(router_manager),
            )
        } else {
            info!("Single router mode (enable_igw=false)");
            // Create single router with the context
            (
                Arc::from(RouterFactory::create_router(&app_context).await?),
                None,
            )
        };

    // Start health checker for all workers in the registry
    let _health_checker = app_context
        .worker_registry
        .start_health_checker(config.router_config.health_check.check_interval_secs);
    info!(
        "Started health checker for workers with {}s interval",
        config.router_config.health_check.check_interval_secs
    );

    // Set up concurrency limiter with queue if configured
    let (limiter, processor) = middleware::ConcurrencyLimiter::new(
        app_context.rate_limiter.clone(),
        config.router_config.queue_size,
        Duration::from_secs(config.router_config.queue_timeout_secs),
    );

    // Start queue processor if enabled
    if let Some(processor) = processor {
        tokio::spawn(processor.run());
        info!(
            "Started request queue with size: {}, timeout: {}s",
            config.router_config.queue_size, config.router_config.queue_timeout_secs
        );
    }

    // Create app state with router and context
    let app_state = Arc::new(AppState {
        router,
        context: app_context.clone(),
        concurrency_queue_tx: limiter.queue_tx.clone(),
        router_manager,
    });
    let router_arc = Arc::clone(&app_state.router);

    // Start the service discovery if enabled
    if let Some(service_discovery_config) = config.service_discovery_config {
        if service_discovery_config.enabled {
            match start_service_discovery(service_discovery_config, router_arc).await {
                Ok(handle) => {
                    info!("Service discovery started");
                    // Spawn a task to handle the service discovery thread
                    spawn(async move {
                        if let Err(e) = handle.await {
                            error!("Service discovery task failed: {:?}", e);
                        }
                    });
                }
                Err(e) => {
                    error!("Failed to start service discovery: {e}");
                    warn!("Continuing without service discovery");
                }
            }
        }
    }

    info!(
        "Router ready | workers: {:?}",
        app_state.router.get_worker_urls()
    );

    let request_id_headers = config.request_id_headers.clone().unwrap_or_else(|| {
        vec![
            "x-request-id".to_string(),
            "x-correlation-id".to_string(),
            "x-trace-id".to_string(),
            "request-id".to_string(),
        ]
    });

    // Build the application
    // Enable transparent proxy for all routing modes
    let enable_transparent_proxy = true;

    let wasm_runtime = if let Some(path) = config
        .wasm_middleware
        .as_deref()
        .map(str::trim)
        .filter(|v| !v.is_empty())
    {
        let mut wasm_config = crate::wasm_middleware::WasmMiddlewareConfig::from_path(path);
        wasm_config.max_input_bytes = wasm_config.max_input_bytes.min(config.max_payload_size);
        if let Some(digest) = config
            .wasm_middleware_sha256
            .as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty())
        {
            wasm_config = wasm_config.with_sha256_hex(digest);
        }
        if !config.wasm_middleware_routes.is_empty() {
            wasm_config = wasm_config.with_routes(config.wasm_middleware_routes.clone());
        }
        info!(
            "Loading WASM OnRequest middleware from {} for routes {:?}",
            wasm_config.component_path.display(),
            wasm_config.routes
        );
        Some(Arc::new(
            crate::wasm_middleware::WasmMiddlewareRuntime::load(wasm_config).map_err(|err| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("failed to load --wasm-middleware: {err}"),
                )
            })?,
        ))
    } else {
        if config
            .wasm_middleware_sha256
            .as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .is_some()
        {
            return Err(Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "--wasm-middleware-sha256 requires --wasm-middleware <path>",
            )));
        }
        None
    };

    let app = build_app_with_wasm_middleware(
        app_state,
        config.max_payload_size,
        request_id_headers,
        config.router_config.cors_allowed_origins.clone(),
        enable_transparent_proxy,
        crate::otel_trace::is_otel_enabled(),
        wasm_runtime,
    );

    let addr = format!("{}:{}", config.host, config.port);
    let listener = TcpListener::bind(&addr).await?;
    info!("Starting server on {}", addr);
    serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|e| Box::new(e) as Box<dyn std::error::Error>)?;

    Ok(())
}

// Graceful shutdown handler
async fn shutdown_signal() {
    let ctrl_c = async {
        signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        signal::unix::signal(signal::unix::SignalKind::terminate())
            .expect("failed to install signal handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {
            info!("Received Ctrl+C, starting graceful shutdown");
        },
        _ = terminate => {
            info!("Received terminate signal, starting graceful shutdown");
        },
    }
}

// CORS Layer Creation
fn create_cors_layer(allowed_origins: Vec<String>) -> tower_http::cors::CorsLayer {
    use tower_http::cors::Any;

    let cors = if allowed_origins.is_empty() {
        // Allow all origins if none specified
        tower_http::cors::CorsLayer::new()
            .allow_origin(Any)
            .allow_methods(Any)
            .allow_headers(Any)
            .expose_headers(Any)
    } else {
        // Restrict to specific origins
        let origins: Vec<http::HeaderValue> = allowed_origins
            .into_iter()
            .filter_map(|origin| origin.parse().ok())
            .collect();

        tower_http::cors::CorsLayer::new()
            .allow_origin(origins)
            .allow_methods([http::Method::GET, http::Method::POST, http::Method::OPTIONS])
            .allow_headers([http::header::CONTENT_TYPE, http::header::AUTHORIZATION])
            .expose_headers([http::header::HeaderName::from_static("x-request-id")])
    };

    cors.max_age(Duration::from_secs(3600))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::{HeaderMap, HeaderValue};
    use std::sync::atomic::AtomicUsize;

    async fn build_test_state(
        validation_urls: Vec<String>,
        api_key_cache: ApiKeyCache,
    ) -> Arc<AppState> {
        let router_config = RouterConfig {
            worker_startup_timeout_secs: 1,
            api_key_validation_urls: validation_urls.clone(),
            ..Default::default()
        };
        let mut context = AppContext::new(router_config, Client::new(), 100, None, validation_urls)
            .expect("create AppContext");
        context.api_key_cache = Arc::new(api_key_cache);
        let context = Arc::new(context);
        let router = crate::routers::http::router::Router::new(vec![], &context)
            .await
            .expect("create test router");
        Arc::new(AppState {
            router: Arc::new(router),
            context,
            concurrency_queue_tx: None,
            router_manager: None,
        })
    }

    fn bearer_headers(token: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            http::header::AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {token}")).expect("valid header"),
        );
        headers
    }

    #[test]
    fn test_api_key_cache_positive_ttl_expiry() {
        let cache = ApiKeyCache::new(16, Duration::from_secs(60), 8, Duration::from_secs(5));
        let t0 = Instant::now();

        cache.insert_at("secret-key", true, t0);
        assert_eq!(cache.positive_len(), 1);
        assert_eq!(
            cache.get_at("secret-key", t0 + Duration::from_secs(59)),
            Some(true)
        );
        assert_eq!(
            cache.get_at("secret-key", t0 + Duration::from_secs(60)),
            None
        );
        assert_eq!(cache.positive_len(), 0);
    }

    #[test]
    fn test_api_key_cache_negative_capacity_and_positive_isolation() {
        let cache = ApiKeyCache::new(2, Duration::from_secs(60), 4, Duration::from_secs(5));
        let t0 = Instant::now();

        cache.insert_at("active-valid-key", true, t0);
        for i in 0..100 {
            cache.insert_at(&format!("invalid-token-{i}"), false, t0);
        }

        assert_eq!(cache.negative_len(), 4);
        assert_eq!(cache.positive_len(), 1);
        assert_eq!(cache.get_at("active-valid-key", t0), Some(true));
        assert_eq!(cache.get_at("invalid-token-0", t0), None);
        assert_eq!(cache.get_at("invalid-token-99", t0), Some(false));
        assert_eq!(
            cache.get_at("invalid-token-99", t0 + Duration::from_secs(5)),
            None
        );
    }

    #[test]
    fn test_api_key_cache_reinsert_clears_opposite_tier() {
        let cache = ApiKeyCache::new(8, Duration::from_secs(60), 8, Duration::from_secs(5));
        let t0 = Instant::now();

        cache.insert_at("rotating-key", true, t0);
        assert_eq!(cache.positive_len(), 1);
        assert_eq!(cache.negative_len(), 0);

        cache.insert_at("rotating-key", false, t0);
        assert_eq!(cache.positive_len(), 0);
        assert_eq!(cache.negative_len(), 1);
        assert_eq!(cache.get_at("rotating-key", t0), Some(false));

        cache.insert_at("rotating-key", true, t0);
        assert_eq!(cache.positive_len(), 1);
        assert_eq!(cache.negative_len(), 0);
        assert_eq!(cache.get_at("rotating-key", t0), Some(true));
    }

    #[test]
    fn test_api_key_cache_zero_capacity_or_ttl_disables_tier() {
        let cache_zero_cap =
            ApiKeyCache::new(4, Duration::from_secs(60), 0, Duration::from_secs(5));
        cache_zero_cap.insert("bad-key", false);
        assert_eq!(cache_zero_cap.negative_len(), 0);
        assert_eq!(cache_zero_cap.get("bad-key"), None);

        let cache_zero_ttl = ApiKeyCache::new(4, Duration::ZERO, 4, Duration::ZERO);
        cache_zero_ttl.insert("good-key", true);
        cache_zero_ttl.insert("bad-key", false);
        assert_eq!(cache_zero_ttl.positive_len(), 0);
        assert_eq!(cache_zero_ttl.negative_len(), 0);
    }

    #[tokio::test]
    async fn test_authorize_request_positive_ttl_expiry_after_revocation() {
        let key_active = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));

        let app = Router::new().route(
            "/validate",
            get({
                let key_active = key_active.clone();
                let calls = calls.clone();
                move |headers: HeaderMap| {
                    let key_active = key_active.clone();
                    let calls = calls.clone();
                    async move {
                        calls.fetch_add(1, Ordering::SeqCst);
                        let is_expected = headers
                            .get(http::header::AUTHORIZATION)
                            .and_then(|v| v.to_str().ok())
                            == Some("Bearer MARKER_TEST_KEY");
                        if is_expected && key_active.load(Ordering::SeqCst) {
                            StatusCode::OK
                        } else {
                            StatusCode::UNAUTHORIZED
                        }
                    }
                }
            }),
        );

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let server_handle = tokio::spawn(async move {
            let _ = serve(listener, app).await;
        });

        let state = build_test_state(
            vec![format!("http://{addr}/validate")],
            ApiKeyCache::new(
                16,
                Duration::from_millis(120),
                8,
                Duration::from_millis(120),
            ),
        )
        .await;
        let headers = bearer_headers("MARKER_TEST_KEY");

        // Initial validation hits validator and caches positive result.
        assert!(authorize_request(&state, &headers).await.is_ok());
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Cached within TTL.
        assert!(authorize_request(&state, &headers).await.is_ok());
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Revoke key and wait for TTL to expire.
        key_active.store(false, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(160)).await;

        let err = authorize_request(&state, &headers)
            .await
            .expect_err("revoked key must be rejected after TTL expiry");
        assert_eq!(err.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        server_handle.abort();
    }

    #[tokio::test]
    async fn test_authorize_request_invalid_token_flood_bounded_and_isolated() {
        let calls = Arc::new(AtomicUsize::new(0));

        let app = Router::new().route(
            "/validate",
            get({
                let calls = calls.clone();
                move |headers: HeaderMap| {
                    let calls = calls.clone();
                    async move {
                        calls.fetch_add(1, Ordering::SeqCst);
                        let is_valid = headers
                            .get(http::header::AUTHORIZATION)
                            .and_then(|v| v.to_str().ok())
                            == Some("Bearer VALID_ACTIVE_KEY");
                        if is_valid {
                            StatusCode::OK
                        } else {
                            StatusCode::UNAUTHORIZED
                        }
                    }
                }
            }),
        );

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let server_handle = tokio::spawn(async move {
            let _ = serve(listener, app).await;
        });

        let state = build_test_state(
            vec![format!("http://{addr}/validate")],
            ApiKeyCache::new(8, Duration::from_secs(60), 8, Duration::from_secs(60)),
        )
        .await;

        // Prime positive cache with a valid key.
        let valid_headers = bearer_headers("VALID_ACTIVE_KEY");
        assert!(authorize_request(&state, &valid_headers).await.is_ok());
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Flood with 25 distinct invalid tokens (> negative capacity of 8).
        for i in 0..25 {
            let headers = bearer_headers(&format!("MARKER_TEST_INVALID_{i}"));
            let err = authorize_request(&state, &headers)
                .await
                .expect_err("invalid token must fail");
            assert_eq!(err.status(), StatusCode::UNAUTHORIZED);
        }
        assert_eq!(state.context.api_key_cache.negative_len(), 8);
        assert_eq!(calls.load(Ordering::SeqCst), 26);

        // Active valid key must still be cached (not evicted by invalid flood).
        assert!(authorize_request(&state, &valid_headers).await.is_ok());
        assert_eq!(calls.load(Ordering::SeqCst), 26);

        // Replaying evicted invalid tokens must re-hit the validator.
        let before_replay = calls.load(Ordering::SeqCst);
        for i in 0..25 {
            let headers = bearer_headers(&format!("MARKER_TEST_INVALID_{i}"));
            let err = authorize_request(&state, &headers)
                .await
                .expect_err("replayed invalid token must fail");
            assert_eq!(err.status(), StatusCode::UNAUTHORIZED);
        }
        assert!(calls.load(Ordering::SeqCst) > before_replay);
        assert_eq!(state.context.api_key_cache.negative_len(), 8);

        server_handle.abort();
    }

    #[tokio::test]
    async fn test_authorize_request_transient_validator_errors_not_cached() {
        let outage = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));

        let app = Router::new().route(
            "/validate",
            get({
                let outage = outage.clone();
                let calls = calls.clone();
                move || {
                    let outage = outage.clone();
                    let calls = calls.clone();
                    async move {
                        calls.fetch_add(1, Ordering::SeqCst);
                        if outage.load(Ordering::SeqCst) {
                            StatusCode::INTERNAL_SERVER_ERROR
                        } else {
                            StatusCode::OK
                        }
                    }
                }
            }),
        );

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let server_handle = tokio::spawn(async move {
            let _ = serve(listener, app).await;
        });

        let state = build_test_state(
            vec![format!("http://{addr}/validate")],
            ApiKeyCache::new(8, Duration::from_secs(60), 8, Duration::from_secs(60)),
        )
        .await;
        let headers = bearer_headers("RECOVERING_KEY");

        // HTTP 500 must fail closed with 401 and must NOT cache a negative entry.
        let err = authorize_request(&state, &headers)
            .await
            .expect_err("500 outage must fail closed");
        assert_eq!(err.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(state.context.api_key_cache.negative_len(), 0);
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Once validator recovers, the immediate next request must succeed.
        outage.store(false, Ordering::SeqCst);
        assert!(authorize_request(&state, &headers).await.is_ok());
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(state.context.api_key_cache.positive_len(), 1);

        server_handle.abort();

        // Connection-refused transport error must also fail closed without caching.
        let closed_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let closed_addr = closed_listener.local_addr().expect("local_addr");
        drop(closed_listener);

        let unreachable_state = build_test_state(
            vec![format!("http://{closed_addr}/validate")],
            ApiKeyCache::new(8, Duration::from_secs(60), 8, Duration::from_secs(60)),
        )
        .await;
        let err = authorize_request(&unreachable_state, &bearer_headers("TRANSPORT_ERR_KEY"))
            .await
            .expect_err("transport error must fail closed");
        assert_eq!(err.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(unreachable_state.context.api_key_cache.negative_len(), 0);
    }

    #[tokio::test]
    async fn test_authorize_request_allows_unauthenticated_when_no_validation_urls() {
        let state = build_test_state(vec![], ApiKeyCache::default()).await;
        assert!(authorize_request(&state, &HeaderMap::new()).await.is_ok());
    }
}
