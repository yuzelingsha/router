use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use vllm_router_rs::core::{BasicWorker, Worker, WorkerType};
use vllm_router_rs::policies::{
    ConsistentHashPolicy, LoadBalancingPolicy, RendezvousHashPolicy, RequestHeaders,
};

struct CountingAllocator;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn count_allocations<F: FnOnce()>(f: F) -> usize {
    let before = ALLOC_COUNT.load(Ordering::SeqCst);
    f();
    let after = ALLOC_COUNT.load(Ordering::SeqCst);
    after - before
}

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

#[test]
fn test_fbi_hash_and_slices_zero_allocations() {
    let key = "header:x-session-id:session-123:http://worker-001:8000";

    let allocs_single = count_allocations(|| {
        let h = ConsistentHashPolicy::fbi_hash(key);
        assert_ne!(h, 0);
    });
    assert_eq!(
        allocs_single, 0,
        "ConsistentHashPolicy::fbi_hash should perform zero heap allocations"
    );

    let allocs_slices = count_allocations(|| {
        let h = ConsistentHashPolicy::fbi_hash_slices(&[
            b"header:x-session-id:session-123",
            b":",
            b"http://worker-001:8000",
        ]);
        assert_ne!(h, 0);
    });
    assert_eq!(
        allocs_slices, 0,
        "ConsistentHashPolicy::fbi_hash_slices should perform zero heap allocations"
    );
}

#[test]
fn test_policies_steady_state_zero_per_worker_or_hash_allocations() {
    let headers = make_headers("session-alloc-check-42");

    // ConsistentHashPolicy: warm up rings for 8 and 128 workers
    let workers_8 = make_workers(8);
    let workers_128 = make_workers(128);

    let ch_8 = ConsistentHashPolicy::new();
    let ch_128 = ConsistentHashPolicy::new();
    let _ = ch_8.select_worker_with_headers(&workers_8, None, Some(&headers));
    let _ = ch_128.select_worker_with_headers(&workers_128, None, Some(&headers));

    let ch_allocs_8 = count_allocations(|| {
        let idx = ch_8.select_worker_with_headers(&workers_8, None, Some(&headers));
        assert!(idx.is_some());
    });
    let ch_allocs_128 = count_allocations(|| {
        let idx = ch_128.select_worker_with_headers(&workers_128, None, Some(&headers));
        assert!(idx.is_some());
    });

    // Only fixed overhead from extract_hash_key + RouterMetrics labels; zero scaling with worker count
    assert_eq!(
        ch_allocs_8, ch_allocs_128,
        "ConsistentHashPolicy steady-state allocations must not scale with worker count (8: {}, 128: {})",
        ch_allocs_8, ch_allocs_128
    );
    assert!(
        ch_allocs_128 < 16,
        "Expected small constant allocation overhead (extract_hash_key + metrics), got {}",
        ch_allocs_128
    );

    // RendezvousHashPolicy: 8 vs 128 workers
    let rv = RendezvousHashPolicy::new();
    // Warm up any one-time metric/logging static state
    let _ = rv.select_worker_with_headers(&workers_8, None, Some(&headers));
    let _ = rv.select_worker_with_headers(&workers_128, None, Some(&headers));

    let rv_allocs_8 = count_allocations(|| {
        let idx = rv.select_worker_with_headers(&workers_8, None, Some(&headers));
        assert!(idx.is_some());
    });
    let rv_allocs_128 = count_allocations(|| {
        let idx = rv.select_worker_with_headers(&workers_128, None, Some(&headers));
        assert!(idx.is_some());
    });

    assert_eq!(
        rv_allocs_8, rv_allocs_128,
        "RendezvousHashPolicy steady-state allocations must not scale with worker count (8: {}, 128: {})",
        rv_allocs_8, rv_allocs_128
    );
    assert!(
        rv_allocs_128 < 16,
        "Expected small constant allocation overhead (extract_hash_key + metrics), got {}",
        rv_allocs_128
    );
}
