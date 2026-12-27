//! Integration tests verifying transparent proxy fail-closed defaults,
//! path canonicalization, middleware enforcement on fallback, and backend
//! credential protection.

mod common;

use axum::{
    body::Body,
    extract::Request,
    http::{header::CONTENT_TYPE, Method, StatusCode},
    routing::any,
    Json, Router as AxumRouter,
};
use common::mock_worker::{self, HealthStatus, MockWorker, MockWorkerConfig, WorkerType};
use common::test_app::{create_test_app, create_test_app_with_wasm};
use reqwest::Client;
use serde_json::json;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::net::TcpListener;
use tower::ServiceExt;
use vllm_router_rs::config::{RouterConfig, RoutingMode};
use vllm_router_rs::routers::{RouterFactory, RouterTrait};
use vllm_router_rs::wasm_middleware::{
    ensure_example_component_artifact, WasmMiddlewareConfig, WasmMiddlewareRuntime,
};

#[derive(Clone, Debug)]
struct RecordedWorkerRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
}

async fn start_recording_worker(
    delay: Duration,
) -> (String, Arc<Mutex<Vec<RecordedWorkerRequest>>>) {
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let state = recorded.clone();

    let app = AxumRouter::new().fallback(any(move |req: Request| {
        let state = state.clone();
        async move {
            let method = req.method().to_string();
            let path = req.uri().path().to_string();
            let mut headers = HashMap::new();
            for (k, v) in req.headers() {
                if let Ok(val) = v.to_str() {
                    headers.insert(k.as_str().to_ascii_lowercase(), val.to_string());
                }
            }

            if path == "/health" {
                return (StatusCode::OK, Json(json!({"status": "ok"})));
            }

            state.lock().unwrap().push(RecordedWorkerRequest {
                method,
                path: path.clone(),
                headers,
            });

            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }

            (
                StatusCode::OK,
                Json(json!({
                    "id": "mock-resp",
                    "object": "chat.completion",
                    "path": path,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop"
                    }]
                })),
            )
        }
    }));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    (format!("http://{addr}"), recorded)
}

#[tokio::test]
async fn default_disables_transparent_proxy_and_returns_404_for_unmatched_paths() {
    let (worker_url, recorded) = start_recording_worker(Duration::ZERO).await;

    let config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec![worker_url],
        },
        worker_startup_timeout_secs: 2,
        worker_startup_check_interval_secs: 1,
        ..Default::default()
    };
    assert!(!config.enable_transparent_proxy);
    assert!(config.transparent_proxy_allowed_paths.is_empty());

    let app_context = common::create_test_context(config.clone());
    let router: Arc<dyn RouterTrait> =
        Arc::from(RouterFactory::create_router(&app_context).await.unwrap());
    let app = create_test_app(router, Client::new(), &config);

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/internal-canary")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    assert!(
        recorded.lock().unwrap().is_empty(),
        "unmatched path must not be forwarded to backend worker"
    );
}

#[tokio::test]
async fn dot_segment_paths_are_rejected_with_400_before_routing() {
    let (worker_url, recorded) = start_recording_worker(Duration::ZERO).await;

    let config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec![worker_url],
        },
        enable_transparent_proxy: true,
        transparent_proxy_allowed_paths: vec!["/custom".to_string()],
        worker_startup_timeout_secs: 2,
        worker_startup_check_interval_secs: 1,
        ..Default::default()
    };

    let app_context = common::create_test_context(config.clone());
    let router: Arc<dyn RouterTrait> =
        Arc::from(RouterFactory::create_router(&app_context).await.unwrap());
    let app = create_test_app(router, Client::new(), &config);

    for bad_uri in [
        "/v1/chat/../chat/completions",
        "/v1/./models",
        "/custom/../internal-canary",
        "/%2e%2e/internal-canary",
    ] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(bad_uri)
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"model":"m","messages":[]}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "dot-segment path `{bad_uri}` should return 400"
        );
    }

    assert!(
        recorded.lock().unwrap().is_empty(),
        "dot-segment paths must never reach backend workers"
    );
}

#[tokio::test]
async fn non_canonical_inference_paths_cannot_bypass_concurrency_limit() {
    let (worker_url, _recorded) = start_recording_worker(Duration::from_millis(350)).await;

    let config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec![worker_url],
        },
        max_concurrent_requests: 1,
        queue_size: 0,
        worker_startup_timeout_secs: 2,
        worker_startup_check_interval_secs: 1,
        ..Default::default()
    };

    let app_context = common::create_test_context(config.clone());
    let router: Arc<dyn RouterTrait> =
        Arc::from(RouterFactory::create_router(&app_context).await.unwrap());
    let app = create_test_app(router, Client::new(), &config);

    let payload = json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "hold permit"}]
    })
    .to_string();

    // Start canonical request that holds the only concurrency permit
    let app_first = app.clone();
    let payload_first = payload.clone();
    let first_task = tokio::spawn(async move {
        app_first
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(payload_first))
                    .unwrap(),
            )
            .await
            .unwrap()
    });

    // Wait briefly so the first request holds the permit
    tokio::time::sleep(Duration::from_millis(75)).await;

    // Trailing-slash and duplicate-slash variants must be rejected with 429
    for variant in ["/v1/chat/completions/", "//v1/chat/completions"] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(variant)
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(payload.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::TOO_MANY_REQUESTS,
            "variant `{variant}` must not bypass concurrency limit"
        );
    }

    let first_resp = first_task.await.unwrap();
    assert_eq!(first_resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn opt_in_transparent_proxy_enforces_allowlist_and_concurrency_limit() {
    let (worker_url, recorded) = start_recording_worker(Duration::from_millis(300)).await;

    let config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec![worker_url],
        },
        max_concurrent_requests: 1,
        queue_size: 0,
        enable_transparent_proxy: true,
        transparent_proxy_allowed_paths: vec!["/custom/infer".to_string()],
        worker_startup_timeout_secs: 2,
        worker_startup_check_interval_secs: 1,
        ..Default::default()
    };

    let app_context = common::create_test_context(config.clone());
    let router: Arc<dyn RouterTrait> =
        Arc::from(RouterFactory::create_router(&app_context).await.unwrap());
    let app = create_test_app(router, Client::new(), &config);

    // Unallowed paths must return 404 (including prefix-boundary confusion)
    for unallowed in ["/internal-canary", "/custom/infer2", "/custom/infer-admin"] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(unallowed)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::NOT_FOUND,
            "unallowed path `{unallowed}` must return 404"
        );
    }
    assert!(recorded.lock().unwrap().is_empty());

    // Allowed path succeeds when permit is free
    let allowed_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/custom/infer/run")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"prompt":"hi"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(allowed_resp.status(), StatusCode::OK);
    assert_eq!(recorded.lock().unwrap().len(), 1);
    assert_eq!(recorded.lock().unwrap()[0].path, "/custom/infer/run");

    // While a canonical request holds the permit, allowed transparent proxy path must hit 429
    let app_first = app.clone();
    let first_task = tokio::spawn(async move {
        app_first
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
                            .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap()
    });

    tokio::time::sleep(Duration::from_millis(75)).await;

    let blocked_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/custom/infer")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"prompt":"blocked"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        blocked_resp.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "transparent proxy fallback must enforce concurrency_limit_middleware"
    );

    let first_resp = first_task.await.unwrap();
    assert_eq!(first_resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn route_transparent_does_not_forward_backend_api_key_to_unallowed_paths() {
    let (worker_url, recorded) = start_recording_worker(Duration::ZERO).await;

    let config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec![worker_url],
        },
        api_key: Some("secret-backend-worker-token".to_string()),
        enable_transparent_proxy: true,
        transparent_proxy_allowed_paths: vec!["/custom/allowed".to_string()],
        worker_startup_timeout_secs: 2,
        worker_startup_check_interval_secs: 1,
        ..Default::default()
    };

    let app_context = common::create_test_context(config);
    let router = RouterFactory::create_router(&app_context).await.unwrap();

    // Direct call to unallowed path must NOT forward self.api_key
    let _ = router
        .route_transparent(
            None,
            "/internal-canary",
            &Method::GET,
            serde_json::Value::Null,
        )
        .await;

    // Direct call to allowed transparent proxy path MUST forward self.api_key
    let _ = router
        .route_transparent(None, "/custom/allowed", &Method::POST, json!({"ok": true}))
        .await;

    // Explicit internal /v1/responses route delegating to route_transparent MUST forward self.api_key
    let _ = router
        .route_transparent(None, "/v1/responses", &Method::POST, json!({"input": "hi"}))
        .await;

    let requests = recorded.lock().unwrap();
    assert_eq!(requests.len(), 3);

    let canary = requests
        .iter()
        .find(|r| r.path == "/internal-canary")
        .expect("canary request");
    assert_eq!(canary.method, "GET");
    assert!(
        !canary.headers.contains_key("authorization"),
        "backend api_key must NOT be forwarded to unallowed path"
    );

    let allowed = requests
        .iter()
        .find(|r| r.path == "/custom/allowed")
        .expect("allowed request");
    assert_eq!(allowed.method, "POST");
    assert_eq!(
        allowed.headers.get("authorization").map(String::as_str),
        Some("Bearer secret-backend-worker-token")
    );

    let responses = requests
        .iter()
        .find(|r| r.path == "/v1/responses")
        .expect("responses request");
    assert_eq!(responses.method, "POST");
    assert_eq!(
        responses.headers.get("authorization").map(String::as_str),
        Some("Bearer secret-backend-worker-token")
    );
}

#[tokio::test]
async fn wasm_middleware_cannot_be_bypassed_by_non_canonical_paths_or_transparent_fallback() {
    let Some(component) = ensure_example_component_artifact() else {
        eprintln!("skipping wasm test: example component artifact unavailable");
        return;
    };

    let mut worker = MockWorker::new(MockWorkerConfig {
        port: 0,
        worker_type: WorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    });
    let worker_url = worker.start().await.expect("start mock worker");
    let worker_port: u16 = worker_url
        .rsplit(':')
        .next()
        .unwrap()
        .parse()
        .expect("parse worker port");

    let config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec![worker_url],
        },
        enable_transparent_proxy: true,
        transparent_proxy_allowed_paths: vec!["/custom/infer".to_string()],
        worker_startup_timeout_secs: 2,
        worker_startup_check_interval_secs: 1,
        ..Default::default()
    };

    let wasm_config = WasmMiddlewareConfig::from_path(component)
        .with_extra_allowed_routes(config.transparent_proxy_allowed_paths.clone())
        .with_routes(vec![
            "/v1/chat/completions".to_string(),
            "/custom/infer".to_string(),
        ]);
    let wasm_runtime = match WasmMiddlewareRuntime::load(wasm_config) {
        Ok(runtime) => Arc::new(runtime),
        Err(vllm_router_rs::wasm_middleware::WasmMiddlewareError::Instantiate(msg))
            if msg.contains("wasi:cli/exit@0.2.") =>
        {
            eprintln!("skipping wasm runtime check due to host WASI version mismatch: {msg}");
            worker.stop().await;
            return;
        }
        Err(err) => panic!("load wasm runtime: {err}"),
    };

    let app_context = common::create_test_context(config.clone());
    let router = RouterFactory::create_router(&app_context)
        .await
        .expect("create router");
    tokio::time::sleep(Duration::from_millis(300)).await;

    let app = create_test_app_with_wasm(
        Arc::from(router),
        Client::new(),
        &config,
        false,
        Some(wasm_runtime),
    );

    let reject_payload = json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "nope"}],
        "note": "__wasm_reject__"
    })
    .to_string();

    // Non-canonical chat completion variants and opt-in transparent proxy path must all be rejected by WASM
    for uri in [
        "/v1/chat/completions/",
        "//v1/chat/completions",
        "//v1//chat//completions///",
        "/custom/infer",
        "/custom/infer/",
    ] {
        mock_worker::clear_captured_requests(worker_port);
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(reject_payload.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "WASM middleware must reject `{uri}`"
        );
        assert!(
            mock_worker::get_captured_requests(worker_port).is_empty(),
            "rejected request to `{uri}` must not reach the worker"
        );
    }

    worker.stop().await;
}
