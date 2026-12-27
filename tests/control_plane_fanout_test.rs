mod common;

use axum::{
    body::Body,
    http::{Request, StatusCode},
    routing::{get, post},
    Json, Router as AxumRouter,
};
use common::test_app::create_test_app;
use http_body_util::BodyExt;
use serde_json::Value;
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};
use tower::ServiceExt;
use vllm_router_rs::{
    config::{PolicyConfig, RouterConfig, RoutingMode},
    routers::{
        http::{pd_router::PdRouterBase, router::Router},
        RouterTrait,
    },
    server::AppContext,
};

struct MockHost {
    base_url: String,
    get_load_hits: Arc<AtomicUsize>,
    flush_cache_hits: Arc<AtomicUsize>,
    handle: tokio::task::JoinHandle<()>,
}

impl Drop for MockHost {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

async fn spawn_mock_worker_host(load: i64, latency: Duration) -> MockHost {
    let get_load_hits = Arc::new(AtomicUsize::new(0));
    let flush_cache_hits = Arc::new(AtomicUsize::new(0));

    let load_hits_clone = Arc::clone(&get_load_hits);
    let flush_hits_clone = Arc::clone(&flush_cache_hits);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let app = AxumRouter::new()
        .route("/health", get(|| async { StatusCode::OK }))
        .route(
            "/get_load",
            get(move || {
                let hits = Arc::clone(&load_hits_clone);
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    if !latency.is_zero() {
                        tokio::time::sleep(latency).await;
                    }
                    Json(serde_json::json!({ "load": load }))
                }
            }),
        )
        .route(
            "/flush_cache",
            post(move || {
                let hits = Arc::clone(&flush_hits_clone);
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    if !latency.is_zero() {
                        tokio::time::sleep(latency).await;
                    }
                    StatusCode::OK
                }
            }),
        );

    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    MockHost {
        base_url: format!("http://{}", addr),
        get_load_hits,
        flush_cache_hits,
        handle,
    }
}

async fn spawn_mock_auth_server(
    status: StatusCode,
    latency: Duration,
) -> (String, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_clone = Arc::clone(&hits);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let app = AxumRouter::new().route(
        "/validate",
        get(move || {
            let hits = Arc::clone(&hits_clone);
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                if !latency.is_zero() {
                    tokio::time::sleep(latency).await;
                }
                status
            }
        }),
    );

    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    (format!("http://{}/validate", addr), hits, handle)
}

fn make_app_context(router_config: RouterConfig, client: reqwest::Client) -> Arc<AppContext> {
    Arc::new(
        AppContext::new(
            router_config.clone(),
            client,
            router_config.max_concurrent_requests,
            router_config.rate_limit_tokens_per_second,
            router_config.api_key_validation_urls.clone(),
        )
        .unwrap(),
    )
}

#[tokio::test]
async fn test_router_get_worker_loads_dp_dedup_and_benchmark() {
    // 16 mock workers (4 hosts x 4 DP ranks) with 50ms simulated worker latency
    let latency = Duration::from_millis(50);
    let mut hosts = Vec::new();
    for i in 0..4 {
        hosts.push(spawn_mock_worker_host((i + 1) * 10, latency).await);
    }

    let base_urls: Vec<String> = hosts.iter().map(|h| h.base_url.clone()).collect();
    let client = reqwest::Client::new();

    // Measure baseline: sequential 16-request loop (1 request per DP rank, no dedup)
    let mut dp_urls = Vec::new();
    for base in &base_urls {
        for rank in 0..4 {
            dp_urls.push(format!("{}@{}", base, rank));
        }
    }
    assert_eq!(dp_urls.len(), 16);

    let baseline_start = Instant::now();
    for dp_url in &dp_urls {
        let base = dp_url.split('@').next().unwrap();
        let resp = client
            .get(format!("{}/get_load", base))
            .send()
            .await
            .unwrap();
        assert!(resp.status().is_success());
    }
    let baseline_elapsed = baseline_start.elapsed();
    let baseline_requests: usize = hosts
        .iter()
        .map(|h| h.get_load_hits.swap(0, Ordering::SeqCst))
        .sum();
    assert_eq!(baseline_requests, 16);

    // Now construct Router with intra_node_data_parallel_size = 4
    let router_config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: base_urls.clone(),
        },
        policy: PolicyConfig::RoundRobin,
        intra_node_data_parallel_size: 4,
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 1,
        ..Default::default()
    };
    let ctx = make_app_context(router_config, client);
    let router = Router::new(base_urls.clone(), &ctx).await.unwrap();

    let optimized_start = Instant::now();
    let response = router.get_worker_loads().await;
    let optimized_elapsed = optimized_start.elapsed();

    assert_eq!(response.status(), StatusCode::OK);
    let body_bytes = response.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body_bytes).unwrap();
    let workers = json["workers"].as_array().unwrap();
    assert_eq!(workers.len(), 16);

    let load_map: HashMap<String, i64> = workers
        .iter()
        .map(|w| {
            (
                w["worker"].as_str().unwrap().to_string(),
                w["load"].as_i64().unwrap(),
            )
        })
        .collect();
    for (host_idx, base) in base_urls.iter().enumerate() {
        let expected_load = ((host_idx + 1) * 10) as i64;
        for rank in 0..4 {
            let key = format!("{}@{}", base, rank);
            assert_eq!(load_map.get(&key), Some(&expected_load));
        }
    }

    let optimized_requests: usize = hosts
        .iter()
        .map(|h| h.get_load_hits.load(Ordering::SeqCst))
        .sum();
    let speedup = baseline_elapsed.as_secs_f64() / optimized_elapsed.as_secs_f64();

    println!(
        "Router::get_worker_loads benchmark (16 DP workers = 4 hosts x 4 DP, 50ms latency): \
         baseline={:?} ({} reqs) vs optimized={:?} ({} reqs) => {:.2}x speedup, {:.1}x fewer requests",
        baseline_elapsed,
        baseline_requests,
        optimized_elapsed,
        optimized_requests,
        speedup,
        baseline_requests as f64 / optimized_requests as f64,
    );

    assert_eq!(
        optimized_requests, 4,
        "Expected 4x drop in HTTP requests (4 instead of 16)"
    );
    assert!(
        speedup >= 10.0,
        "Expected at least 10x speedup, got {:.2}x (baseline={:?}, optimized={:?})",
        speedup,
        baseline_elapsed,
        optimized_elapsed
    );
}

#[tokio::test]
async fn test_pd_router_dp_dedup_concurrent_get_loads_and_flush_cache() {
    // 16 mock workers (2 prefill hosts x 4 DP + 2 decode hosts x 4 DP) with 50ms latency
    let latency = Duration::from_millis(50);
    let p1 = spawn_mock_worker_host(11, latency).await;
    let p2 = spawn_mock_worker_host(22, latency).await;
    let d1 = spawn_mock_worker_host(33, latency).await;
    let d2 = spawn_mock_worker_host(44, latency).await;

    let prefill_urls = vec![(p1.base_url.clone(), None), (p2.base_url.clone(), None)];
    let decode_urls = vec![d1.base_url.clone(), d2.base_url.clone()];

    let router_config = RouterConfig {
        mode: RoutingMode::VllmPrefillDecode {
            prefill_urls: prefill_urls.clone(),
            decode_urls: decode_urls.clone(),
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        },
        policy: PolicyConfig::RoundRobin,
        intra_node_data_parallel_size: 4,
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 1,
        ..Default::default()
    };

    let client = reqwest::Client::new();
    let ctx = make_app_context(router_config, client);
    let pd_router = PdRouterBase::new(prefill_urls, decode_urls, &ctx)
        .await
        .unwrap();

    // 1. Test PdRouterBase::get_worker_loads
    let loads_start = Instant::now();
    let loads_resp = pd_router.get_worker_loads().await;
    let loads_elapsed = loads_start.elapsed();

    assert_eq!(loads_resp.status(), StatusCode::OK);
    let body_bytes = loads_resp.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body_bytes).unwrap();
    let loads_obj = json["loads"].as_object().unwrap();
    let errors_arr = json["errors"].as_array().unwrap();
    assert!(
        errors_arr.is_empty(),
        "Expected no errors, got {:?}",
        errors_arr
    );
    assert_eq!(loads_obj.len(), 16);

    for rank in 0..4 {
        assert_eq!(
            loads_obj
                .get(&format!("prefill_{}@{}", p1.base_url, rank))
                .and_then(Value::as_i64),
            Some(11)
        );
        assert_eq!(
            loads_obj
                .get(&format!("prefill_{}@{}", p2.base_url, rank))
                .and_then(Value::as_i64),
            Some(22)
        );
        assert_eq!(
            loads_obj
                .get(&format!("decode_{}@{}", d1.base_url, rank))
                .and_then(Value::as_i64),
            Some(33)
        );
        assert_eq!(
            loads_obj
                .get(&format!("decode_{}@{}", d2.base_url, rank))
                .and_then(Value::as_i64),
            Some(44)
        );
    }

    let total_load_hits = p1.get_load_hits.load(Ordering::SeqCst)
        + p2.get_load_hits.load(Ordering::SeqCst)
        + d1.get_load_hits.load(Ordering::SeqCst)
        + d2.get_load_hits.load(Ordering::SeqCst);
    assert_eq!(
        total_load_hits, 4,
        "Expected 1 GET /get_load per unique host"
    );
    assert!(
        loads_elapsed < Duration::from_millis(120),
        "PdRouterBase::get_worker_loads took {:?}, expected concurrent ~50ms",
        loads_elapsed
    );

    // 2. Test PdRouterBase::flush_cache (prefill + decode concurrently via tokio::join!)
    let flush_start = Instant::now();
    let flush_resp = pd_router.flush_cache().await;
    let flush_elapsed = flush_start.elapsed();

    assert_eq!(flush_resp.status(), StatusCode::OK);
    let total_flush_hits = p1.flush_cache_hits.load(Ordering::SeqCst)
        + p2.flush_cache_hits.load(Ordering::SeqCst)
        + d1.flush_cache_hits.load(Ordering::SeqCst)
        + d2.flush_cache_hits.load(Ordering::SeqCst);
    assert_eq!(
        total_flush_hits, 4,
        "Expected 1 POST /flush_cache per unique host"
    );
    assert!(
        flush_elapsed < Duration::from_millis(120),
        "PdRouterBase::flush_cache took {:?}, expected concurrent prefill+decode ~50ms",
        flush_elapsed
    );
}

#[tokio::test]
async fn test_hung_worker_isolated_by_per_request_timeout() {
    // 3 healthy workers + 1 worker that hangs for 5 seconds
    let h1 = spawn_mock_worker_host(5, Duration::ZERO).await;
    let h2 = spawn_mock_worker_host(6, Duration::ZERO).await;
    let h3 = spawn_mock_worker_host(7, Duration::ZERO).await;
    let hung = spawn_mock_worker_host(99, Duration::from_secs(5)).await;

    let worker_urls = vec![
        h1.base_url.clone(),
        h2.base_url.clone(),
        h3.base_url.clone(),
        hung.base_url.clone(),
    ];

    let router_config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: worker_urls.clone(),
        },
        policy: PolicyConfig::RoundRobin,
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 1,
        ..Default::default()
    };

    // Use a client with a very long default timeout (30s) to prove the per-request control-plane timeout applies
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .unwrap();
    let ctx = make_app_context(router_config, client);
    let router = Router::new(worker_urls.clone(), &ctx).await.unwrap();

    let start = Instant::now();
    let response = router.get_worker_loads().await;
    let elapsed = start.elapsed();

    assert_eq!(response.status(), StatusCode::OK);
    let body_bytes = response.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body_bytes).unwrap();
    let workers = json["workers"].as_array().unwrap();
    assert_eq!(workers.len(), 4);

    let load_map: HashMap<String, i64> = workers
        .iter()
        .map(|w| {
            (
                w["worker"].as_str().unwrap().to_string(),
                w["load"].as_i64().unwrap(),
            )
        })
        .collect();

    assert_eq!(load_map.get(&h1.base_url), Some(&5));
    assert_eq!(load_map.get(&h2.base_url), Some(&6));
    assert_eq!(load_map.get(&h3.base_url), Some(&7));
    assert_eq!(load_map.get(&hung.base_url), Some(&-1));

    assert!(
        elapsed < Duration::from_millis(3500),
        "Expected hung 5s worker to be bounded by per-request timeout (<3.5s), took {:?}",
        elapsed
    );
}

#[tokio::test]
async fn test_authorize_request_concurrent_first_ok_and_single_flight_coalescing() {
    // Part 1: Multiple validation URLs where the first hangs for 5s and the second returns 200 OK quickly
    let (slow_url, _slow_hits, slow_handle) =
        spawn_mock_auth_server(StatusCode::UNAUTHORIZED, Duration::from_secs(5)).await;
    let (fast_ok_url, fast_ok_hits, fast_ok_handle) =
        spawn_mock_auth_server(StatusCode::OK, Duration::from_millis(40)).await;

    let router_config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec![],
        },
        policy: PolicyConfig::RoundRobin,
        api_key_validation_urls: vec![slow_url, fast_ok_url],
        ..Default::default()
    };

    let client = reqwest::Client::new();
    let ctx = make_app_context(router_config.clone(), client.clone());
    let router = Arc::new(Router::new(vec![], &ctx).await.unwrap());
    let app = create_test_app(router, client, &router_config);

    // Burst of 16 concurrent requests with the same uncached token
    let start = Instant::now();
    let mut join_set = tokio::task::JoinSet::new();
    for _ in 0..16 {
        let app_clone = app.clone();
        join_set.spawn(async move {
            let req = Request::builder()
                .method("GET")
                .uri("/get_loads")
                .header("Authorization", "Bearer burst-valid-token")
                .body(Body::empty())
                .unwrap();
            app_clone.oneshot(req).await.unwrap().status()
        });
    }

    while let Some(res) = join_set.join_next().await {
        assert_eq!(res.unwrap(), StatusCode::OK);
    }
    let elapsed = start.elapsed();

    assert!(
        elapsed < Duration::from_millis(500),
        "Expected immediate return on first 200 OK without waiting for 5s URL, took {:?}",
        elapsed
    );
    assert_eq!(
        fast_ok_hits.load(Ordering::SeqCst),
        1,
        "Single-flight coalescing should issue exactly 1 validation request for 16 concurrent cache misses"
    );

    // Subsequent requests with the same token should hit api_key_cache with 0 new validation calls
    for _ in 0..4 {
        let req = Request::builder()
            .method("GET")
            .uri("/get_loads")
            .header("Authorization", "Bearer burst-valid-token")
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }
    assert_eq!(
        fast_ok_hits.load(Ordering::SeqCst),
        1,
        "Cached valid token should not trigger additional validation requests"
    );

    slow_handle.abort();
    fast_ok_handle.abort();

    // Part 2: Single-flight coalescing on invalid tokens preserves negative caching
    let (bad_url_1, bad_hits_1, bad_handle_1) =
        spawn_mock_auth_server(StatusCode::UNAUTHORIZED, Duration::from_millis(40)).await;
    let (bad_url_2, bad_hits_2, bad_handle_2) =
        spawn_mock_auth_server(StatusCode::FORBIDDEN, Duration::from_millis(40)).await;

    let bad_config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec![],
        },
        policy: PolicyConfig::RoundRobin,
        api_key_validation_urls: vec![bad_url_1, bad_url_2],
        ..Default::default()
    };

    let client = reqwest::Client::new();
    let ctx = make_app_context(bad_config.clone(), client.clone());
    let router = Arc::new(Router::new(vec![], &ctx).await.unwrap());
    let bad_app = create_test_app(router, client, &bad_config);

    let mut bad_join_set = tokio::task::JoinSet::new();
    for _ in 0..16 {
        let app_clone = bad_app.clone();
        bad_join_set.spawn(async move {
            let req = Request::builder()
                .method("GET")
                .uri("/get_loads")
                .header("Authorization", "Bearer burst-invalid-token")
                .body(Body::empty())
                .unwrap();
            app_clone.oneshot(req).await.unwrap().status()
        });
    }

    while let Some(res) = bad_join_set.join_next().await {
        assert_eq!(res.unwrap(), StatusCode::UNAUTHORIZED);
    }
    assert_eq!(bad_hits_1.load(Ordering::SeqCst), 1);
    assert_eq!(bad_hits_2.load(Ordering::SeqCst), 1);

    // Subsequent invalid token request hits negative cache
    let req = Request::builder()
        .method("GET")
        .uri("/get_loads")
        .header("Authorization", "Bearer burst-invalid-token")
        .body(Body::empty())
        .unwrap();
    let resp = bad_app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(bad_hits_1.load(Ordering::SeqCst), 1);
    assert_eq!(bad_hits_2.load(Ordering::SeqCst), 1);

    bad_handle_1.abort();
    bad_handle_2.abort();
}
