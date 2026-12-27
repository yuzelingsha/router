use std::sync::Arc;

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use vllm_router_rs::core::{BasicWorker, Worker, WorkerType};
use vllm_router_rs::policies::{
    ConsistentHashPolicy, LoadBalancingPolicy, RendezvousHashPolicy, RequestHeaders,
};

fn make_workers(count: usize) -> Vec<Arc<dyn Worker>> {
    (0..count)
        .map(|i| {
            Arc::new(BasicWorker::new(
                format!("http://worker-{i:03}:8000"),
                WorkerType::Regular,
            )) as Arc<dyn Worker>
        })
        .collect()
}

fn make_headers(session_id: &str) -> RequestHeaders {
    let mut headers = RequestHeaders::new();
    headers.insert("x-session-id".to_string(), session_id.to_string());
    headers
}

fn bench_consistent_hash_policy(c: &mut Criterion) {
    let mut group = c.benchmark_group("consistent_hash_select_worker_with_headers");
    let headers = make_headers("session-bench-0001-steady-state");

    for &worker_count in &[8usize, 32, 128] {
        let workers = make_workers(worker_count);
        let policy = ConsistentHashPolicy::new();
        // Warm up the hash ring so we measure steady-state per-request routing
        let _ = policy.select_worker_with_headers(&workers, None, Some(&headers));

        group.bench_with_input(
            BenchmarkId::from_parameter(worker_count),
            &worker_count,
            |b, _| {
                b.iter(|| {
                    let selected = policy.select_worker_with_headers(
                        black_box(&workers),
                        black_box(None),
                        black_box(Some(&headers)),
                    );
                    black_box(selected);
                });
            },
        );
    }

    group.finish();
}

fn bench_rendezvous_hash_policy(c: &mut Criterion) {
    let mut group = c.benchmark_group("rendezvous_hash_select_worker_with_headers");
    let headers = make_headers("session-bench-0001-steady-state");

    for &worker_count in &[8usize, 32, 128] {
        let workers = make_workers(worker_count);
        let policy = RendezvousHashPolicy::new();

        group.bench_with_input(
            BenchmarkId::from_parameter(worker_count),
            &worker_count,
            |b, _| {
                b.iter(|| {
                    let selected = policy.select_worker_with_headers(
                        black_box(&workers),
                        black_box(None),
                        black_box(Some(&headers)),
                    );
                    black_box(selected);
                });
            },
        );
    }

    group.finish();
}

criterion_group!(
    hash_policies_benches,
    bench_consistent_hash_policy,
    bench_rendezvous_hash_policy
);
criterion_main!(hash_policies_benches);
