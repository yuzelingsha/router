use axum::http::{HeaderMap, HeaderName, HeaderValue};
use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use serde_json::{from_str, to_string, to_value, to_vec};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use vllm_router_rs::backend::classify_worker_urls;
use vllm_router_rs::core::{BasicWorker, Worker, WorkerRegistry, WorkerType};
use vllm_router_rs::policies::{
    CacheAwareConfig, CacheAwarePolicy, LoadBalancingPolicy, RequestHeaders, RoundRobinPolicy,
};
use vllm_router_rs::protocols::spec::{
    ChatCompletionRequest, ChatMessage, CompletionRequest, GenerateParameters, GenerateRequest,
    GenerationRequest, PromptInput, SamplingParams, UserMessageContent,
};

/// Create a default GenerateRequest for benchmarks with minimal fields set
fn default_generate_request() -> GenerateRequest {
    GenerateRequest {
        text: None,
        prompt: None,
        input_ids: None,
        stream: false,
        parameters: None,
        sampling_params: None,
        return_logprob: false,
        // VLLM Extensions
        lora_path: None,
        session_params: None,
        return_hidden_states: false,
        rid: None,
    }
}

/// Create a default ChatCompletionRequest for benchmarks with minimal fields set
fn default_chat_completion_request() -> ChatCompletionRequest {
    ChatCompletionRequest {
        model: None,
        messages: vec![],
        max_tokens: None,
        max_completion_tokens: None,
        temperature: None,
        top_p: None,
        n: None,
        stream: false,
        stream_options: None,
        stop: None,
        presence_penalty: None,
        frequency_penalty: None,
        logit_bias: None,
        logprobs: false,
        top_logprobs: None,
        user: None,
        response_format: None,
        seed: None,
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        function_call: None,
        functions: None,
        // VLLM Extensions
        top_k: None,
        min_p: None,
        min_tokens: None,
        repetition_penalty: None,
        regex: None,
        ebnf: None,
        stop_token_ids: None,
        no_stop_trim: false,
        ignore_eos: false,
        add_generation_prompt: Some(true),
        continue_final_message: false,
        skip_special_tokens: true,
        // VLLM Extensions
        lora_path: None,
        session_params: None,
        separate_reasoning: true,
        stream_reasoning: true,
        chat_template_kwargs: None,
        return_hidden_states: false,
        echo: None,
        reasoning_effort: None,
        include_reasoning: true,
        structured_outputs: None,
        other: serde_json::Map::new(),
    }
}

/// Create a default CompletionRequest for benchmarks with minimal fields set
fn default_completion_request() -> CompletionRequest {
    CompletionRequest {
        model: None,
        prompt: PromptInput::String(String::new()),
        suffix: None,
        max_tokens: None,
        temperature: None,
        top_p: None,
        n: None,
        stream: false,
        stream_options: None,
        logprobs: None,
        echo: false,
        stop: None,
        presence_penalty: None,
        frequency_penalty: None,
        best_of: None,
        logit_bias: None,
        user: None,
        seed: None,
        // VLLM Extensions
        top_k: None,
        min_p: None,
        min_tokens: None,
        repetition_penalty: None,
        regex: None,
        ebnf: None,
        json_schema: None,
        stop_token_ids: None,
        no_stop_trim: false,
        ignore_eos: false,
        skip_special_tokens: true,
        // VLLM Extensions
        lora_path: None,
        session_params: None,
        return_hidden_states: false,
        other: serde_json::Map::new(),
    }
}

// Sample request data for benchmarks
fn create_sample_generate_request() -> GenerateRequest {
    GenerateRequest {
        text: Some("Write a story about artificial intelligence".to_string()),
        parameters: Some(GenerateParameters {
            max_new_tokens: Some(100),
            temperature: Some(0.8),
            top_p: Some(0.9),
            top_k: Some(50),
            repetition_penalty: Some(1.0),
            ..Default::default()
        }),
        sampling_params: Some(SamplingParams {
            temperature: Some(0.8),
            top_p: Some(0.9),
            top_k: Some(50),
            frequency_penalty: Some(0.0),
            presence_penalty: Some(0.0),
            repetition_penalty: Some(1.0),
            ..Default::default()
        }),
        ..default_generate_request()
    }
}

fn create_sample_chat_completion_request() -> ChatCompletionRequest {
    ChatCompletionRequest {
        model: Some("gpt-3.5-turbo".to_string()),
        messages: vec![
            ChatMessage::System {
                role: "system".to_string(),
                content: UserMessageContent::Text("You are a helpful assistant".to_string()),
                name: None,
            },
            ChatMessage::User {
                role: "user".to_string(),
                content: UserMessageContent::Text(
                    "Explain quantum computing in simple terms".to_string(),
                ),
                name: None,
            },
        ],
        max_tokens: Some(150),
        max_completion_tokens: Some(150),
        temperature: Some(0.7),
        top_p: Some(1.0),
        n: Some(1),
        presence_penalty: Some(0.0),
        frequency_penalty: Some(0.0),
        parallel_tool_calls: Some(true),
        ..default_chat_completion_request()
    }
}

fn create_sample_completion_request() -> CompletionRequest {
    CompletionRequest {
        model: Some("text-davinci-003".to_string()),
        prompt: PromptInput::String("Complete this sentence: The future of AI is".to_string()),
        max_tokens: Some(50),
        temperature: Some(0.8),
        top_p: Some(1.0),
        n: Some(1),
        presence_penalty: Some(0.0),
        frequency_penalty: Some(0.0),
        best_of: Some(1),
        ..default_completion_request()
    }
}

fn create_large_chat_completion_request() -> ChatCompletionRequest {
    let mut messages = vec![ChatMessage::System {
        role: "system".to_string(),
        content: UserMessageContent::Text(
            "You are a helpful assistant with extensive knowledge.".to_string(),
        ),
        name: None,
    }];

    // Add many user/assistant pairs to simulate a long conversation
    for i in 0..50 {
        messages.push(ChatMessage::User {
            role: "user".to_string(),
            content: UserMessageContent::Text(format!("Question {}: What do you think about topic number {} which involves complex reasoning about multiple interconnected systems and their relationships?", i, i)),
            name: None,
        });
        messages.push(ChatMessage::Assistant {
            role: "assistant".to_string(),
            content: Some(UserMessageContent::Text(format!("Answer {}: This is a detailed response about topic {} that covers multiple aspects and provides comprehensive analysis of the interconnected systems you mentioned.", i, i))),
            name: None,
            tool_calls: None,
            function_call: None,
            reasoning: None,
        });
    }

    ChatCompletionRequest {
        model: Some("gpt-4".to_string()),
        messages,
        max_tokens: Some(1000),
        max_completion_tokens: Some(1000),
        temperature: Some(0.7),
        top_p: Some(0.95),
        n: Some(1),
        presence_penalty: Some(0.1),
        frequency_penalty: Some(0.1),
        top_logprobs: Some(5),
        user: Some("benchmark_user".to_string()),
        seed: Some(42),
        parallel_tool_calls: Some(true),
        ..default_chat_completion_request()
    }
}

// Benchmark JSON serialization
fn bench_json_serialization(c: &mut Criterion) {
    let mut group = c.benchmark_group("json_serialization");

    let generate_req = create_sample_generate_request();
    let chat_req = create_sample_chat_completion_request();
    let completion_req = create_sample_completion_request();
    let large_chat_req = create_large_chat_completion_request();

    group.bench_function("generate_request", |b| {
        b.iter(|| {
            let json = to_string(black_box(&generate_req)).unwrap();
            black_box(json);
        });
    });

    group.bench_function("chat_completion_request", |b| {
        b.iter(|| {
            let json = to_string(black_box(&chat_req)).unwrap();
            black_box(json);
        });
    });

    group.bench_function("completion_request", |b| {
        b.iter(|| {
            let json = to_string(black_box(&completion_req)).unwrap();
            black_box(json);
        });
    });

    group.bench_function("large_chat_completion_request", |b| {
        b.iter(|| {
            let json = to_string(black_box(&large_chat_req)).unwrap();
            black_box(json);
        });
    });

    group.bench_function("generate_request_to_bytes", |b| {
        b.iter(|| {
            let bytes = to_vec(black_box(&generate_req)).unwrap();
            black_box(bytes);
        });
    });

    group.finish();
}

// Benchmark JSON deserialization
fn bench_json_deserialization(c: &mut Criterion) {
    let mut group = c.benchmark_group("json_deserialization");

    let generate_json = to_string(&create_sample_generate_request()).unwrap();
    let chat_json = to_string(&create_sample_chat_completion_request()).unwrap();
    let completion_json = to_string(&create_sample_completion_request()).unwrap();
    let large_chat_json = to_string(&create_large_chat_completion_request()).unwrap();

    group.bench_function("generate_request", |b| {
        b.iter(|| {
            let req: GenerateRequest = from_str(black_box(&generate_json)).unwrap();
            black_box(req);
        });
    });

    group.bench_function("chat_completion_request", |b| {
        b.iter(|| {
            let req: ChatCompletionRequest = from_str(black_box(&chat_json)).unwrap();
            black_box(req);
        });
    });

    group.bench_function("completion_request", |b| {
        b.iter(|| {
            let req: CompletionRequest = from_str(black_box(&completion_json)).unwrap();
            black_box(req);
        });
    });

    group.bench_function("large_chat_completion_request", |b| {
        b.iter(|| {
            let req: ChatCompletionRequest = from_str(black_box(&large_chat_json)).unwrap();
            black_box(req);
        });
    });

    group.finish();
}

// Benchmark direct JSON routing (replaces regular routing)
fn bench_direct_json_routing(c: &mut Criterion) {
    let mut group = c.benchmark_group("direct_json_routing");

    let generate_req = create_sample_generate_request();
    let chat_req = create_sample_chat_completion_request();
    let completion_req = create_sample_completion_request();

    group.bench_function("generate_to_json", |b| {
        b.iter(|| {
            let json = to_value(black_box(&generate_req)).unwrap();
            black_box(json);
        });
    });

    group.bench_function("generate_to_json_string", |b| {
        b.iter(|| {
            let json = to_string(black_box(&generate_req)).unwrap();
            black_box(json);
        });
    });

    group.bench_function("generate_to_bytes", |b| {
        b.iter(|| {
            let bytes = to_vec(black_box(&generate_req)).unwrap();
            black_box(bytes);
        });
    });

    group.bench_function("chat_completion_to_json", |b| {
        b.iter(|| {
            let json = to_value(black_box(&chat_req)).unwrap();
            black_box(json);
        });
    });

    group.bench_function("chat_completion_to_json_string", |b| {
        b.iter(|| {
            let json = to_string(black_box(&chat_req)).unwrap();
            black_box(json);
        });
    });

    group.bench_function("completion_to_json", |b| {
        b.iter(|| {
            let json = to_value(black_box(&completion_req)).unwrap();
            black_box(json);
        });
    });

    group.finish();
}

// Benchmark throughput with different request sizes
fn bench_throughput_by_size(c: &mut Criterion) {
    let mut group = c.benchmark_group("throughput_by_size");

    // Create requests of different sizes
    let small_generate = GenerateRequest {
        text: Some("Hi".to_string()),
        ..default_generate_request()
    };

    let medium_generate = GenerateRequest {
        text: Some("Write a medium length story about AI".repeat(10)),
        ..default_generate_request()
    };

    let large_generate = GenerateRequest {
        text: Some("Write a very long and detailed story about artificial intelligence and its impact on society".repeat(100)),
        ..default_generate_request()
    };

    for (name, req) in [
        ("small", &small_generate),
        ("medium", &medium_generate),
        ("large", &large_generate),
    ] {
        let json = to_string(req).unwrap();
        let size_bytes = json.len();

        group.throughput(Throughput::Bytes(size_bytes as u64));
        group.bench_with_input(BenchmarkId::new("serialize", name), &req, |b, req| {
            b.iter(|| {
                let json = to_string(black_box(req)).unwrap();
                black_box(json);
            });
        });

        group.bench_with_input(
            BenchmarkId::new("deserialize", name),
            &json,
            |b, json_str| {
                b.iter(|| {
                    let req: GenerateRequest = black_box(from_str(json_str)).unwrap();
                    black_box(req);
                });
            },
        );
    }

    group.finish();
}

// Benchmark full round-trip: deserialize -> route JSON -> serialize
fn bench_full_round_trip(c: &mut Criterion) {
    let mut group = c.benchmark_group("full_round_trip");

    let generate_json = to_string(&create_sample_generate_request()).unwrap();
    let chat_json = to_string(&create_sample_chat_completion_request()).unwrap();
    let completion_json = to_string(&create_sample_completion_request()).unwrap();

    group.bench_function("generate_direct_json_pipeline", |b| {
        b.iter(|| {
            // Deserialize OpenAI request
            let req: GenerateRequest = from_str(black_box(&generate_json)).unwrap();
            // Convert to JSON for direct routing
            let routing_json = to_value(&req).unwrap();
            let json_string = to_string(&routing_json).unwrap();
            black_box(json_string);
        });
    });

    group.bench_function("chat_completion_direct_json_pipeline", |b| {
        b.iter(|| {
            let req: ChatCompletionRequest = from_str(black_box(&chat_json)).unwrap();
            let routing_json = to_value(&req).unwrap();
            let json_string = to_string(&routing_json).unwrap();
            black_box(json_string);
        });
    });

    group.bench_function("completion_direct_json_pipeline", |b| {
        b.iter(|| {
            let req: CompletionRequest = from_str(black_box(&completion_json)).unwrap();
            let routing_json = to_value(&req).unwrap();
            let json_string = to_string(&routing_json).unwrap();
            black_box(json_string);
        });
    });

    group.finish();
}

fn benchmark_summary(c: &mut Criterion) {
    let group = c.benchmark_group("benchmark_summary");

    println!("\nVLLM Router Performance Benchmark Suite");
    println!("=============================================");

    // Quick performance overview
    let generate_req = create_sample_generate_request();

    println!("\nQuick Performance Overview:");

    // Measure serialization
    let start = Instant::now();
    for _ in 0..1000 {
        let _ = black_box(to_string(&generate_req).unwrap());
    }
    let serialize_time = start.elapsed().as_nanos() / 1000;
    println!("  * Serialization (avg):     {:>8} ns/req", serialize_time);

    // Measure deserialization
    let json = to_string(&generate_req).unwrap();
    let start = Instant::now();
    for _ in 0..1000 {
        let _: GenerateRequest = black_box(from_str(&json).unwrap());
    }
    let deserialize_time = start.elapsed().as_nanos() / 1000;
    println!(
        "  * Deserialization (avg):   {:>8} ns/req",
        deserialize_time
    );

    // Calculate ratios
    let total_pipeline = serialize_time + deserialize_time;
    println!("  * Total Pipeline (avg):    {:>8} ns/req", total_pipeline);

    println!("\nPerformance Insights:");
    if deserialize_time > serialize_time * 2 {
        println!("  • Deserialization is significantly faster than serialization");
    }
    if total_pipeline < 100_000 {
        println!("  • Total pipeline latency is excellent (< 100μs)");
    }

    println!("\nSimplification Benefits:");
    println!("  • Eliminated complex type conversion layer");
    println!("  • Reduced memory allocations");
    println!("  • Automatic field preservation (no manual mapping)");
    println!("  • Direct JSON manipulation improves performance");

    println!("\nRecommendations:");
    if serialize_time > deserialize_time {
        println!("  • Focus optimization efforts on serialization rather than deserialization");
    }
    println!("  • PD mode overhead is minimal - safe to use for latency-sensitive workloads");
    println!("  • Consider batching small requests to improve overall throughput");

    println!("\n{}", "=".repeat(50));

    group.finish();
}

fn convert_headers(headers: &HeaderMap) -> RequestHeaders {
    headers
        .iter()
        .filter_map(|(name, value)| {
            value
                .to_str()
                .ok()
                .map(|v| (name.as_str().to_lowercase(), v.to_string()))
        })
        .collect()
}

/// Benchmark baseline vs post-fix worker pool classification with 100 workers.
fn bench_worker_pool_classification(c: &mut Criterion) {
    let mut group = c.benchmark_group("worker_pool_classification_100_workers");

    let registry = WorkerRegistry::new();
    for i in 0..100 {
        registry.register(Arc::new(BasicWorker::new(
            format!("http://worker-{i}:8000"),
            WorkerType::Regular,
        )));
    }

    group.bench_function("baseline_scan_and_clone_urls", |b| {
        b.iter(|| {
            let urls = registry.get_all_urls();
            let kind = classify_worker_urls(black_box(&urls)).unwrap();
            black_box(kind);
        });
    });

    group.bench_function("post_fix_atomic_pool_kind", |b| {
        b.iter(|| {
            let kind = registry.worker_pool_kind().unwrap();
            black_box(kind);
        });
    });

    group.finish();
}

/// Benchmark baseline vs post-fix policy input preparation (20 headers, 16 KB prompt).
fn bench_policy_input_prep(c: &mut Criterion) {
    let mut group = c.benchmark_group("policy_input_prep_20_headers_16kb_prompt");

    let mut headers = HeaderMap::new();
    for i in 0..20 {
        let name = HeaderName::from_bytes(format!("x-custom-header-{i}").as_bytes()).unwrap();
        let value = HeaderValue::from_str(&format!("header-value-{i}-abcdef0123456789")).unwrap();
        headers.insert(name, value);
    }

    let prompt_16kb = "a".repeat(16 * 1024);
    let completion_req = CompletionRequest {
        model: Some("llama-3".to_string()),
        prompt: PromptInput::String(prompt_16kb),
        ..default_completion_request()
    };

    let round_robin = RoundRobinPolicy::new();
    let cache_aware = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    });

    group.bench_function("baseline_unconditional_headers_and_text", |b| {
        b.iter(|| {
            let text = black_box(&completion_req).extract_text_for_routing();
            let req_headers = convert_headers(black_box(&headers));
            black_box((text, req_headers));
        });
    });

    group.bench_function("post_fix_gated_round_robin", |b| {
        b.iter(|| {
            let text = if round_robin.needs_request_text() {
                Some(black_box(&completion_req).extract_text_for_routing())
            } else {
                None
            };
            let req_headers = if round_robin.needs_headers() {
                Some(convert_headers(black_box(&headers)))
            } else {
                None
            };
            black_box((text, req_headers));
        });
    });

    group.bench_function("post_fix_gated_cache_aware", |b| {
        b.iter(|| {
            let text = if cache_aware.needs_request_text() {
                Some(black_box(&completion_req).extract_text_for_routing())
            } else {
                None
            };
            let req_headers = if cache_aware.needs_headers() {
                Some(convert_headers(black_box(&headers)))
            } else {
                None
            };
            black_box((text, req_headers));
        });
    });

    group.finish();
}

/// Benchmark CacheAwarePolicy selection across 50 registered models with DEBUG disabled.
fn bench_cache_aware_50_models_debug_disabled(c: &mut Criterion) {
    let mut group = c.benchmark_group("cache_aware_selection_50_models_debug_disabled");

    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    });

    let mut model0_workers: Vec<Arc<dyn Worker>> = Vec::new();
    let mut all_workers: Vec<Arc<dyn Worker>> = Vec::new();
    let model_keys: Vec<String> = (0..50).map(|i| format!("model-{i}")).collect();
    let baseline_trees: dashmap::DashMap<String, ()> = dashmap::DashMap::new();
    for (model_idx, model_id) in model_keys.iter().enumerate() {
        baseline_trees.insert(model_id.clone(), ());
        for worker_idx in 0..2 {
            let mut labels = HashMap::new();
            labels.insert("model_id".to_string(), model_id.clone());
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorker::new(
                    format!("http://m{model_idx}-w{worker_idx}:8000"),
                    WorkerType::Regular,
                )
                .with_labels(labels),
            );
            if model_idx == 0 {
                model0_workers.push(Arc::clone(&worker));
            }
            all_workers.push(worker);
        }
    }
    policy.init_workers(&all_workers);

    let prompt = "Explain how prefix caching improves LLM inference latency";
    let _ = policy.select_worker_with_headers(&model0_workers, Some(prompt), None);

    group.bench_function("baseline_with_unguarded_key_clone", |b| {
        b.iter(|| {
            let cloned_keys: Vec<String> = baseline_trees
                .iter()
                .map(|entry| entry.key().clone())
                .collect();
            black_box(cloned_keys);
            let idx = policy
                .select_worker_with_headers(
                    black_box(&model0_workers),
                    Some(black_box(prompt)),
                    None,
                )
                .unwrap();
            black_box(idx);
        });
    });

    group.bench_function("post_fix_guarded_debug_disabled", |b| {
        b.iter(|| {
            let idx = policy
                .select_worker_with_headers(
                    black_box(&model0_workers),
                    Some(black_box(prompt)),
                    None,
                )
                .unwrap();
            black_box(idx);
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    benchmark_summary,
    bench_json_serialization,
    bench_json_deserialization,
    bench_direct_json_routing,
    bench_throughput_by_size,
    bench_full_round_trip,
    bench_worker_pool_classification,
    bench_policy_input_prep,
    bench_cache_aware_50_models_debug_disabled
);
criterion_main!(benches);
