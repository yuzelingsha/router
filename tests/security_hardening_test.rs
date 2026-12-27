use axum::{
    body::Body,
    extract::Request,
    http::{header, HeaderMap, StatusCode},
    response::IntoResponse,
    routing::{any, get},
    Json, Router as AxumRouter,
};
use reqwest::Client;
use serde_json::json;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use tokio::{net::TcpListener, sync::Mutex};
use tower::ServiceExt;
use vllm_router_rs::{
    config::{PolicyConfig, RouterConfig, RoutingMode},
    routers::{
        router_manager::{RouterId, RouterManager},
        RouterFactory, RouterTrait,
    },
    security::ValidatingDnsResolver,
    server::{build_app_with_wasm_middleware, AppContext, AppState},
};

async fn spawn_http_server(app: AxumRouter) -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{}", addr), handle)
}

fn build_hardened_client(config: &RouterConfig) -> Client {
    let dns_policy = config.proxy_dns_policy().unwrap();
    Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .dns_resolver(Arc::new(ValidatingDnsResolver::new(dns_policy)))
        .build()
        .unwrap()
}

async fn build_single_router_app(config: RouterConfig) -> AxumRouter {
    let client = build_hardened_client(&config);
    let app_context = Arc::new(
        AppContext::new(
            config.clone(),
            client,
            config.max_concurrent_requests,
            config.rate_limit_tokens_per_second,
            config.api_key_validation_urls.clone(),
        )
        .unwrap(),
    );
    let router: Arc<dyn RouterTrait> =
        Arc::from(RouterFactory::create_router(&app_context).await.unwrap());
    let app_state = Arc::new(AppState {
        router,
        context: app_context,
        concurrency_queue_tx: None,
        router_manager: None,
    });
    build_app_with_wasm_middleware(
        app_state,
        config.max_payload_size,
        vec![],
        config.cors_allowed_origins.clone(),
        config.enable_transparent_proxy,
        false,
        None,
    )
}

async fn build_igw_app(config: RouterConfig) -> AxumRouter {
    let client = build_hardened_client(&config);
    let app_context = Arc::new(
        AppContext::new(
            config.clone(),
            client.clone(),
            config.max_concurrent_requests,
            config.rate_limit_tokens_per_second,
            config.api_key_validation_urls.clone(),
        )
        .unwrap(),
    );
    let router_manager = Arc::new(RouterManager::new(
        config.clone(),
        client,
        app_context.worker_registry.clone(),
        app_context.policy_registry.clone(),
    ));
    let http_regular = RouterFactory::create_regular_router(&[], &app_context)
        .await
        .unwrap();
    router_manager.register_router(
        RouterId::new("http-regular".to_string()),
        Arc::from(http_regular),
    );
    let app_state = Arc::new(AppState {
        router: router_manager.clone() as Arc<dyn RouterTrait>,
        context: app_context,
        concurrency_queue_tx: None,
        router_manager: Some(router_manager),
    });
    build_app_with_wasm_middleware(
        app_state,
        config.max_payload_size,
        vec![],
        config.cors_allowed_origins.clone(),
        config.enable_transparent_proxy,
        false,
        None,
    )
}

#[tokio::test]
async fn admin_and_worker_routes_fail_closed_by_default_without_admin_key() {
    let config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec![],
        },
        policy: PolicyConfig::RoundRobin,
        api_key_validation_urls: vec![],
        admin_api_key: None,
        ..Default::default()
    };
    let app = build_single_router_app(config).await;

    let endpoints = [
        ("POST", "/add_worker?url=http://127.0.0.1:9999", None),
        ("POST", "/remove_worker?url=http://127.0.0.1:9999", None),
        ("GET", "/list_workers", None),
        ("POST", "/flush_cache", None),
        ("GET", "/get_loads", None),
        ("GET", "/scheduling/diagnostics", None),
        (
            "POST",
            "/workers",
            Some(json!({ "url": "http://127.0.0.1:9999" }).to_string()),
        ),
        ("GET", "/workers", None),
        ("GET", "/workers/http%3A%2F%2F127.0.0.1%3A9999", None),
        ("DELETE", "/workers/http%3A%2F%2F127.0.0.1%3A9999", None),
    ];

    for (method, uri, body) in endpoints {
        let mut builder = Request::builder().method(method).uri(uri);
        let req_body = if let Some(b) = body {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
            Body::from(b)
        } else {
            Body::empty()
        };
        let resp = app
            .clone()
            .oneshot(builder.body(req_body).unwrap())
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::FORBIDDEN,
            "Expected 403 Forbidden for unauthenticated {method} {uri} when admin_api_key is unset"
        );
    }
}

#[tokio::test]
async fn valid_inference_key_cannot_authorize_admin_or_worker_endpoints() {
    // Mock inference API key validation server that accepts "inference-user-key"
    let auth_app = AxumRouter::new().route(
        "/validate",
        get(|headers: HeaderMap| async move {
            let auth = headers
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .unwrap_or_default();
            if auth == "Bearer inference-user-key" {
                StatusCode::OK
            } else {
                StatusCode::UNAUTHORIZED
            }
        }),
    );
    let (auth_url, auth_handle) = spawn_http_server(auth_app).await;

    // Case 1: admin_api_key is None, inference key is valid -> 403 Forbidden
    let config_no_admin = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec![],
        },
        api_key_validation_urls: vec![format!("{auth_url}/validate")],
        admin_api_key: None,
        ..Default::default()
    };
    let app_no_admin = build_single_router_app(config_no_admin).await;

    for (method, uri, body) in [
        ("POST", "/add_worker?url=http://127.0.0.1:9999", None),
        (
            "POST",
            "/workers",
            Some(json!({ "url": "http://127.0.0.1:9999" }).to_string()),
        ),
        ("POST", "/remove_worker?url=http://127.0.0.1:9999", None),
        ("DELETE", "/workers/http%3A%2F%2F127.0.0.1%3A9999", None),
        ("POST", "/flush_cache", None),
    ] {
        let mut builder = Request::builder()
            .method(method)
            .uri(uri)
            .header(header::AUTHORIZATION, "Bearer inference-user-key");
        let req_body = if let Some(b) = body {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
            Body::from(b)
        } else {
            Body::empty()
        };
        let resp = app_no_admin
            .clone()
            .oneshot(builder.body(req_body).unwrap())
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::FORBIDDEN,
            "Inference key must not authorize {method} {uri} when admin_api_key is unset"
        );
    }

    // Case 2: admin_api_key is configured -> inference key gets 401, admin key gets 200
    let admin_secret = "dedicated-admin-secret-987654";
    let config_with_admin = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec![],
        },
        api_key_validation_urls: vec![format!("{auth_url}/validate")],
        admin_api_key: Some(admin_secret.to_string()),
        ..Default::default()
    };
    let app_with_admin = build_single_router_app(config_with_admin).await;

    // Valid inference key is rejected on admin endpoints with 401
    let resp = app_with_admin
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/list_workers")
                .header(header::AUTHORIZATION, "Bearer inference-user-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    let body_bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let body_str = String::from_utf8_lossy(&body_bytes);
    assert!(
        !body_str.contains(admin_secret),
        "Error response must never leak admin token"
    );

    // Dedicated admin key succeeds
    let resp = app_with_admin
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/list_workers")
                .header(header::AUTHORIZATION, format!("Bearer {admin_secret}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    auth_handle.abort();
}

#[tokio::test]
async fn dynamic_worker_registration_rejects_metadata_private_loopback_and_non_allowlisted_before_probing(
) {
    // Local probe-counting listener on loopback
    let probe_count = Arc::new(AtomicUsize::new(0));
    let probe_count_clone = probe_count.clone();
    let probe_app = AxumRouter::new().fallback(any(move || {
        let counter = probe_count_clone.clone();
        async move {
            counter.fetch_add(1, Ordering::SeqCst);
            (StatusCode::OK, Json(json!({ "model_id": "test-model" })))
        }
    }));
    let (probe_url, probe_handle) = spawn_http_server(probe_app).await;

    let admin_secret = "operator-admin-token";

    // --- Single-router mode ---
    let single_config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec![],
        },
        admin_api_key: Some(admin_secret.to_string()),
        allowed_worker_hosts: vec!["allowed.workers.example".to_string()],
        allow_private_worker_ips: false,
        allow_loopback_worker_ips: false,
        worker_startup_timeout_secs: 2,
        ..Default::default()
    };
    let single_app = build_single_router_app(single_config).await;

    for blocked_url in [
        "http://169.254.169.254:80",
        "http://10.0.0.1:8000",
        "http://0.0.0.0:8000",
        "http://not-allowed.example.com:8000",
        probe_url.as_str(),
    ] {
        // Legacy POST /add_worker
        let resp = single_app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/add_worker?url={blocked_url}"))
                    .header(header::AUTHORIZATION, format!("Bearer {admin_secret}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "Single router POST /add_worker should reject {blocked_url} with 400"
        );

        // RESTful POST /workers
        let resp = single_app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/workers")
                    .header(header::AUTHORIZATION, format!("Bearer {admin_secret}"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({ "url": blocked_url }).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "Single router POST /workers should reject {blocked_url} with 400"
        );
    }

    assert_eq!(
        probe_count.load(Ordering::SeqCst),
        0,
        "No outbound /health probe should be sent for rejected worker URLs in single-router mode"
    );

    // --- IGW (RouterManager) mode ---
    let igw_config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec![],
        },
        enable_igw: true,
        admin_api_key: Some(admin_secret.to_string()),
        allowed_worker_hosts: vec!["allowed.workers.example".to_string()],
        allow_private_worker_ips: false,
        allow_loopback_worker_ips: false,
        ..Default::default()
    };
    let igw_app = build_igw_app(igw_config).await;

    for blocked_url in [
        "http://169.254.169.254:80",
        "http://10.0.0.1:8000",
        "http://not-allowed.example.com:8000",
        probe_url.as_str(),
    ] {
        let resp = igw_app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/workers")
                    .header(header::AUTHORIZATION, format!("Bearer {admin_secret}"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({ "url": blocked_url }).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "IGW POST /workers should reject {blocked_url} with 400"
        );
    }

    assert_eq!(
        probe_count.load(Ordering::SeqCst),
        0,
        "No outbound /get_server_info probe should be sent for rejected worker URLs in IGW mode"
    );

    // Explicitly allowlisting 127.0.0.1 allows registration in IGW mode
    let igw_allowed_config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec![],
        },
        enable_igw: true,
        admin_api_key: Some(admin_secret.to_string()),
        allowed_worker_hosts: vec!["127.0.0.1".to_string()],
        ..Default::default()
    };
    let igw_allowed_app = build_igw_app(igw_allowed_config).await;
    let resp = igw_allowed_app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/workers")
                .header(header::AUTHORIZATION, format!("Bearer {admin_secret}"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "url": probe_url }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(probe_count.load(Ordering::SeqCst) >= 1);

    probe_handle.abort();
}

#[tokio::test]
async fn redirects_are_blocked_and_api_key_is_never_leaked_to_redirect_target() {
    // Target server that must NEVER be hit via redirect
    let target_hits = Arc::new(AtomicUsize::new(0));
    let seen_auth_headers: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let target_hits_clone = target_hits.clone();
    let seen_auth_clone = seen_auth_headers.clone();

    let target_app = AxumRouter::new().fallback(any(move |headers: HeaderMap| {
        let hits = target_hits_clone.clone();
        let auths = seen_auth_clone.clone();
        async move {
            hits.fetch_add(1, Ordering::SeqCst);
            if let Some(val) = headers
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
            {
                auths.lock().await.push(val.to_string());
            }
            (StatusCode::OK, "internal-secret-metadata")
        }
    }));
    let (target_url, target_handle) = spawn_http_server(target_app).await;

    // Worker 1: redirects /health to target_url
    let redirect_health_loc = format!("{target_url}/latest/meta-data/");
    let redirecting_health_worker = AxumRouter::new().route(
        "/health",
        get(move || {
            let loc = redirect_health_loc.clone();
            async move { (StatusCode::FOUND, [(header::LOCATION, loc)]) }
        }),
    );
    let (health_redirect_worker_url, health_worker_handle) =
        spawn_http_server(redirecting_health_worker).await;

    let admin_secret = "admin-redirect-test";
    let backend_api_key = "super-secret-backend-api-key";

    let config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec![],
        },
        admin_api_key: Some(admin_secret.to_string()),
        api_key: Some(backend_api_key.to_string()),
        allow_loopback_worker_ips: true,
        worker_startup_timeout_secs: 1,
        worker_startup_check_interval_secs: 1,
        ..Default::default()
    };
    let app = build_single_router_app(config).await;

    // Adding a worker whose /health returns 302 must fail without following the redirect
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/add_worker?url={health_redirect_worker_url}"))
                .header(header::AUTHORIZATION, format!("Bearer {admin_secret}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        target_hits.load(Ordering::SeqCst),
        0,
        "Health check client must not follow HTTP redirects"
    );

    // Worker 2: healthy on /health, but redirects /v1/custom to target_url
    let redirect_proxy_loc = format!("{target_url}/steal-key");
    let redirecting_proxy_worker = AxumRouter::new()
        .route("/health", get(|| async { StatusCode::OK }))
        .route(
            "/v1/custom",
            any(move || {
                let loc = redirect_proxy_loc.clone();
                async move { (StatusCode::FOUND, [(header::LOCATION, loc)]).into_response() }
            }),
        );
    let (proxy_redirect_worker_url, proxy_worker_handle) =
        spawn_http_server(redirecting_proxy_worker).await;

    let proxy_config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec![proxy_redirect_worker_url],
        },
        api_key: Some(backend_api_key.to_string()),
        enable_transparent_proxy: true,
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 1,
        ..Default::default()
    };
    let proxy_app = build_single_router_app(proxy_config).await;

    let resp = proxy_app
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/custom")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    // The router returns the raw 302 without following it
    assert_eq!(resp.status(), StatusCode::FOUND);
    assert_eq!(
        target_hits.load(Ordering::SeqCst),
        0,
        "Proxy client must not follow redirects to secondary targets"
    );
    assert!(
        seen_auth_headers.lock().await.is_empty(),
        "Backend --api-key must never be forwarded to a redirect target"
    );

    health_worker_handle.abort();
    proxy_worker_handle.abort();
    target_handle.abort();
}

#[tokio::test]
async fn transparent_proxy_is_opt_in_by_default() {
    let worker_hits = Arc::new(AtomicUsize::new(0));
    let worker_hits_clone = worker_hits.clone();
    let worker_app = AxumRouter::new()
        .route("/health", get(|| async { StatusCode::OK }))
        .fallback(any(move || {
            let hits = worker_hits_clone.clone();
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                (StatusCode::OK, "proxied-ok")
            }
        }));
    let (worker_url, worker_handle) = spawn_http_server(worker_app).await;

    // Default config: enable_transparent_proxy == false -> unmatched route returns 404
    let default_config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec![worker_url.clone()],
        },
        api_key: Some("secret-backend-key".to_string()),
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 1,
        ..Default::default()
    };
    assert!(!default_config.enable_transparent_proxy);
    let default_app = build_single_router_app(default_config).await;

    let resp = default_app
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/arbitrary/unmatched/path")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    assert_eq!(
        worker_hits.load(Ordering::SeqCst),
        0,
        "Unmatched route must not reach backend when transparent proxy is disabled"
    );

    // Explicit opt-in: enable_transparent_proxy == true -> unmatched route proxies
    let opt_in_config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec![worker_url],
        },
        enable_transparent_proxy: true,
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 1,
        ..Default::default()
    };
    let opt_in_app = build_single_router_app(opt_in_config).await;
    let resp = opt_in_app
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/arbitrary/unmatched/path")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(worker_hits.load(Ordering::SeqCst), 1);

    worker_handle.abort();
}
