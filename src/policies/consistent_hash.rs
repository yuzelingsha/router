//! Consistent hashing load balancing policy
//!
//! This policy implements consistent hashing to route requests to workers based on
//! session ID or user ID, ensuring that requests from the same user/session are
//! consistently routed to the same worker for better cache locality.

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use tracing::debug;
use tracing::info;

use super::hash_key;
use super::LoadBalancingPolicy;
use super::RequestHeaders;
use crate::core::Worker;
use crate::metrics::RouterMetrics;

/// Number of virtual nodes per physical worker (for better load distribution)
pub const VIRTUAL_NODES_PER_WORKER: u32 = 160;

/// Seed shared by MurmurHash64A and FurcHash (from Facebook's mcrouter/lib/fbi/hash.c)
const FURC_SEED: u32 = 4193360111;
/// Max furc_hash modulus used by fbi_hash
const LARGE_MODULUS: u32 = (1u32 << 23) - 1;
/// Stack-allocated word cache size for furc_hash (16 * 8 = 128 bytes; normal calls read <= 9 words)
const FURC_STACK_CACHE_SIZE: usize = 16;

/// Stack-backed cache of 64-bit hash words for `furc_hash`, falling back to heap
/// only if a rare retry exceeds `FURC_STACK_CACHE_SIZE` words.
struct FurcHashCache {
    stack: [u64; FURC_STACK_CACHE_SIZE],
    heap: Vec<u64>,
    old_ord: i32,
}

impl FurcHashCache {
    #[inline]
    fn new(initial_hash: u64) -> Self {
        let mut stack = [0u64; FURC_STACK_CACHE_SIZE];
        stack[0] = initial_hash;
        Self {
            stack,
            heap: Vec::new(),
            old_ord: 0,
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> u64 {
        if idx < FURC_STACK_CACHE_SIZE {
            self.stack[idx]
        } else {
            self.heap[idx - FURC_STACK_CACHE_SIZE]
        }
    }

    #[inline]
    fn set(&mut self, idx: usize, val: u64) {
        if idx < FURC_STACK_CACHE_SIZE {
            self.stack[idx] = val;
        } else {
            let heap_idx = idx - FURC_STACK_CACHE_SIZE;
            if self.heap.len() <= heap_idx {
                self.heap.resize(heap_idx + 1, 0);
            }
            self.heap[heap_idx] = val;
        }
    }

    #[inline]
    fn get_bit(&mut self, idx: u32) -> bool {
        let ord = (idx >> 6) as i32; // idx / 64

        // Extend hash cache if needed
        if self.old_ord < ord {
            for n in (self.old_ord + 1)..=ord {
                let prev = self.get((n - 1) as usize);
                let hash_value = ConsistentHashPolicy::murmur_rehash_64a(prev);
                self.set(n as usize, hash_value);
            }
            self.old_ord = ord;
        }

        // Extract the bit
        let hash_val = self.get(ord as usize);
        let bit_pos = idx & 0x3f; // idx % 64
        (hash_val >> bit_pos) & 0x1 != 0
    }
}

/// Consistent hashing policy
///
/// Routes requests based on session ID or user ID using consistent hashing,
/// ensuring that requests from the same user/session consistently go to the same worker.
#[derive(Debug)]
pub struct ConsistentHashPolicy {
    /// Hash ring mapping hash values to worker URLs
    hash_ring: RwLock<BTreeMap<u64, String>>,
    /// Current set of workers (for detecting changes)
    current_workers: RwLock<Vec<String>>,
}

impl ConsistentHashPolicy {
    pub fn new() -> Self {
        Self {
            hash_ring: RwLock::new(BTreeMap::new()),
            current_workers: RwLock::new(Vec::new()),
        }
    }

    /// MurmurHash64A implementation from Facebook's mcrouter/lib/fbi/hash.c
    fn murmur_hash_64a(key: &[u8], seed: u32) -> u64 {
        const M: u64 = 0xc6a4a7935bd1e995;
        const R: i32 = 47;

        let mut h = (seed as u64) ^ ((key.len() as u64).wrapping_mul(M));

        // Process 8-byte chunks
        let (chunks, remainder) = key.as_chunks::<8>();

        for &chunk in chunks {
            let mut k = u64::from_le_bytes(chunk);

            k = k.wrapping_mul(M);
            k ^= k >> R;
            k = k.wrapping_mul(M);

            h ^= k;
            h = h.wrapping_mul(M);
        }

        // Process remaining bytes
        match remainder.len() {
            7 => {
                h ^= (remainder[6] as u64) << 48;
                h ^= (remainder[5] as u64) << 40;
                h ^= (remainder[4] as u64) << 32;
                h ^= (remainder[3] as u64) << 24;
                h ^= (remainder[2] as u64) << 16;
                h ^= (remainder[1] as u64) << 8;
                h ^= remainder[0] as u64;
                h = h.wrapping_mul(M);
            }
            6 => {
                h ^= (remainder[5] as u64) << 40;
                h ^= (remainder[4] as u64) << 32;
                h ^= (remainder[3] as u64) << 24;
                h ^= (remainder[2] as u64) << 16;
                h ^= (remainder[1] as u64) << 8;
                h ^= remainder[0] as u64;
                h = h.wrapping_mul(M);
            }
            5 => {
                h ^= (remainder[4] as u64) << 32;
                h ^= (remainder[3] as u64) << 24;
                h ^= (remainder[2] as u64) << 16;
                h ^= (remainder[1] as u64) << 8;
                h ^= remainder[0] as u64;
                h = h.wrapping_mul(M);
            }
            4 => {
                h ^= (remainder[3] as u64) << 24;
                h ^= (remainder[2] as u64) << 16;
                h ^= (remainder[1] as u64) << 8;
                h ^= remainder[0] as u64;
                h = h.wrapping_mul(M);
            }
            3 => {
                h ^= (remainder[2] as u64) << 16;
                h ^= (remainder[1] as u64) << 8;
                h ^= remainder[0] as u64;
                h = h.wrapping_mul(M);
            }
            2 => {
                h ^= (remainder[1] as u64) << 8;
                h ^= remainder[0] as u64;
                h = h.wrapping_mul(M);
            }
            1 => {
                h ^= remainder[0] as u64;
                h = h.wrapping_mul(M);
            }
            _ => {}
        }

        h ^= h >> R;
        h = h.wrapping_mul(M);
        h ^= h >> R;

        h
    }

    /// Streaming MurmurHash64A over a slice of byte slices.
    ///
    /// Produces bit-exact output to `murmur_hash_64a` on the concatenated bytes
    /// without allocating a temporary buffer.
    fn murmur_hash_64a_slices(slices: &[&[u8]], seed: u32) -> u64 {
        const M: u64 = 0xc6a4a7935bd1e995;
        const R: i32 = 47;

        let total_len: usize = slices.iter().map(|s| s.len()).sum();
        let mut h = (seed as u64) ^ ((total_len as u64).wrapping_mul(M));

        let mut tail = [0u8; 8];
        let mut tail_len: usize = 0;

        for &slice in slices {
            let mut bytes = slice;
            if bytes.is_empty() {
                continue;
            }

            if tail_len > 0 {
                let needed = 8 - tail_len;
                if bytes.len() < needed {
                    tail[tail_len..tail_len + bytes.len()].copy_from_slice(bytes);
                    tail_len += bytes.len();
                    continue;
                }
                tail[tail_len..8].copy_from_slice(&bytes[..needed]);
                let mut k = u64::from_le_bytes(tail);
                k = k.wrapping_mul(M);
                k ^= k >> R;
                k = k.wrapping_mul(M);
                h ^= k;
                h = h.wrapping_mul(M);

                bytes = &bytes[needed..];
                tail_len = 0;
            }

            let (chunks, remainder) = bytes.as_chunks::<8>();

            for &chunk in chunks {
                let mut k = u64::from_le_bytes(chunk);
                k = k.wrapping_mul(M);
                k ^= k >> R;
                k = k.wrapping_mul(M);
                h ^= k;
                h = h.wrapping_mul(M);
            }

            if !remainder.is_empty() {
                tail[..remainder.len()].copy_from_slice(remainder);
                tail_len = remainder.len();
            }
        }

        if tail_len > 0 {
            for i in (0..tail_len).rev() {
                h ^= (tail[i] as u64) << (i * 8);
            }
            h = h.wrapping_mul(M);
        }

        h ^= h >> R;
        h = h.wrapping_mul(M);
        h ^= h >> R;

        h
    }

    /// Optimized MurmurHash64A for rehashing uint64_t keys (from hash.c)
    fn murmur_rehash_64a(k: u64) -> u64 {
        const M: u64 = 0xc6a4a7935bd1e995;
        const R: i32 = 47;
        const SEED: u64 = FURC_SEED as u64; // From hash.c

        let mut h = SEED ^ (8u64.wrapping_mul(M)); // sizeof(uint64_t) * M

        let mut k = k;
        k = k.wrapping_mul(M);
        k ^= k >> R;
        k = k.wrapping_mul(M);

        h ^= k;
        h = h.wrapping_mul(M);

        h ^= h >> R;
        h = h.wrapping_mul(M);
        h ^= h >> R;

        h
    }

    /// Core FurcHash bit-generation using a stack-backed hash word cache
    /// with heap fallback if a rare retry exceeds `FURC_STACK_CACHE_SIZE` words.
    fn furc_hash_with_initial(initial_hash: u64, m: u32) -> u32 {
        const MAX_TRIES: u32 = 32;
        const FURC_SHIFT: u32 = 23;

        if m <= 1 {
            return 0;
        }

        let mut cache = FurcHashCache::new(initial_hash);

        // Calculate d = ceil(log2(m))
        let mut d = 0;
        while m > (1u32 << d) {
            d += 1;
        }

        let mut a = d;
        for _try in 0..MAX_TRIES {
            // Generate bits until we find a 1 bit or run out of depth
            while !cache.get_bit(a) {
                if d == 0 {
                    return 0;
                }
                d -= 1;
                a = d;
            }

            a += FURC_SHIFT;
            let mut num = 1u32;

            // Build the number bit by bit
            for _ in 0..d.saturating_sub(1) {
                num = (num << 1) | cache.get_bit(a) as u32;
                a += FURC_SHIFT;
            }

            if num < m {
                return num;
            }
        }

        // Give up and return 0, which is always a legal value
        0
    }

    /// FurcHash implementation from Facebook's mcrouter/lib/fbi/hash.c
    /// This is the actual consistent hash function used by Facebook
    fn furc_hash(key: &str, m: u32) -> u32 {
        if m <= 1 {
            return 0;
        }
        let initial_hash = Self::murmur_hash_64a(key.as_bytes(), FURC_SEED);
        Self::furc_hash_with_initial(initial_hash, m)
    }

    /// Streaming multi-slice FurcHash implementation
    fn furc_hash_slices(slices: &[&[u8]], m: u32) -> u32 {
        if m <= 1 {
            return 0;
        }
        let initial_hash = Self::murmur_hash_64a_slices(slices, FURC_SEED);
        Self::furc_hash_with_initial(initial_hash, m)
    }

    /// Facebook-style hash function using furc_hash for consistent hashing
    pub fn fbi_hash(key: &str) -> u64 {
        // Use furc_hash with a large modulus to get good distribution
        // Then expand to u64 for our hash ring
        let furc_result = Self::furc_hash(key, LARGE_MODULUS);

        // Expand the 23-bit furc result to 64-bit by using MurmurHash
        // This gives us the full 64-bit space while preserving consistency
        Self::murmur_hash_64a(
            &furc_result.to_le_bytes(),
            FURC_SEED, // Same seed as furc_hash
        )
    }

    /// Streaming multi-slice variant of `fbi_hash` that hashes a slice of byte slices
    /// without allocating a concatenated buffer.
    pub fn fbi_hash_slices(slices: &[&[u8]]) -> u64 {
        let furc_result = Self::furc_hash_slices(slices, LARGE_MODULUS);
        Self::murmur_hash_64a(&furc_result.to_le_bytes(), FURC_SEED)
    }

    /// Update the hash ring when workers change
    fn update_hash_ring(&self, workers: &[Arc<dyn Worker>]) {
        // Fast path: check if workers have changed without allocating
        {
            let current = self.current_workers.read().unwrap();
            if current.len() == workers.len()
                && current
                    .iter()
                    .zip(workers.iter())
                    .all(|(url, w)| url.as_str() == w.url())
            {
                return; // No change needed
            }
        }

        let worker_urls: Vec<String> = workers.iter().map(|w| w.url().to_string()).collect();

        // Rebuild hash ring
        let mut new_ring = BTreeMap::new();

        for worker_url in &worker_urls {
            // Create virtual nodes for better distribution
            for i in 0..VIRTUAL_NODES_PER_WORKER {
                let virtual_key = format!("{}:{}", worker_url, i);
                let hash_value = Self::fbi_hash(&virtual_key);
                new_ring.insert(hash_value, worker_url.clone());
            }
        }

        // Update both the ring and current workers
        {
            let mut ring = self.hash_ring.write().unwrap();
            *ring = new_ring;
        }
        {
            let mut current = self.current_workers.write().unwrap();
            *current = worker_urls;
        }

        info!(
            "Updated consistent hash ring with {} workers and {} virtual nodes",
            workers.len(),
            workers.len() as u32 * VIRTUAL_NODES_PER_WORKER
        );
    }

    /// Handle DP-aware routing by extracting DP rank from worker URL without allocating
    fn extract_dp_info<'a>(&self, worker_url: &'a str) -> (&'a str, Option<usize>) {
        if let Some((base_url, rank_str)) = worker_url.split_once('@') {
            if let Ok(dp_rank) = rank_str.parse::<usize>() {
                return (base_url, Some(dp_rank));
            }
        }
        (worker_url, None)
    }
}

impl LoadBalancingPolicy for ConsistentHashPolicy {
    fn select_worker_with_headers(
        &self,
        workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
        headers: Option<&RequestHeaders>,
    ) -> Option<usize> {
        let first_healthy_idx = workers
            .iter()
            .position(|w| w.is_healthy() && w.circuit_breaker().can_execute())?;

        // Update hash ring if needed
        self.update_hash_ring(workers);

        // Extract hash key with priority: headers > body > fallback
        let hash_key = hash_key::extract_hash_key(request_text, headers);

        // DEBUG: Log the request text and extracted hash key
        if let Some(text) = request_text {
            debug!("CONSISTENT_HASH_DEBUG: Request text length: {}", text.len());
        }
        if let Some(hdrs) = headers {
            debug!(
                "CONSISTENT_HASH_DEBUG: Headers available: {:?}",
                hdrs.keys().collect::<Vec<_>>()
            );
        }
        info!("CONSISTENT_HASH_DEBUG: Extracted hash key: {}", hash_key);

        // Find target worker index using consistent hashing without cloning worker URLs
        let hash_value = Self::fbi_hash(&hash_key);
        let lookup_result = {
            let ring = self.hash_ring.read().unwrap();
            if ring.is_empty() {
                None
            } else {
                ring.range(hash_value..)
                    .next()
                    .or_else(|| ring.iter().next())
                    .map(|(_, worker_url)| {
                        let target_worker_url = worker_url.as_str();
                        debug!(
                            "Consistent hash: key='{}' hash={:016x} -> worker='{}'",
                            hash_key, hash_value, target_worker_url
                        );
                        info!(
                            "CONSISTENT_HASH_DEBUG: Hash key '{}' mapped to worker: {}",
                            hash_key, target_worker_url
                        );

                        // Handle DP-aware routing - extract base URL if needed
                        let (base_url, dp_rank) = self.extract_dp_info(target_worker_url);

                        debug!(
                            "CONSISTENT_HASH_DEBUG: Target worker URL: {}, DP rank: {:?}",
                            target_worker_url, dp_rank
                        );

                        // Find the worker index that matches our target
                        let selected_idx = if dp_rank.is_some() {
                            // For DP-aware routing, find exact match including DP rank
                            workers.iter().position(|w| w.url() == target_worker_url)
                        } else {
                            // For regular routing, find by base URL
                            workers.iter().position(|w| {
                                let (worker_base_url, _) = self.extract_dp_info(w.url());
                                worker_base_url == base_url
                            })
                        };

                        if selected_idx.is_none() {
                            debug!(
                                "Target worker '{}' not found in current worker set, falling back",
                                target_worker_url
                            );
                        }

                        selected_idx
                    })
            }
        };

        let selected_idx = match lookup_result {
            Some(idx) => idx,
            None => {
                // Fallback to first healthy worker if hash ring is empty
                let worker_url = workers[first_healthy_idx].url();
                info!(
                    "CONSISTENT_HASH_DEBUG: Hash ring empty, falling back to worker: {}",
                    worker_url
                );
                RouterMetrics::record_processed_request(worker_url);
                RouterMetrics::record_policy_decision(self.name(), worker_url);
                return Some(first_healthy_idx);
            }
        };

        match selected_idx {
            Some(idx) => {
                // Verify the worker is healthy
                if workers[idx].is_healthy() && workers[idx].circuit_breaker().can_execute() {
                    let worker_url = workers[idx].url();
                    debug!(
                        "CONSISTENT_HASH_DEBUG: Selected worker at index {}: {}",
                        idx, worker_url
                    );
                    info!(
                        "Consistent hash routing: key='{}' -> worker='{}' (index={})",
                        hash_key, worker_url, idx
                    );

                    // Increment processed counter
                    workers[idx].increment_processed();
                    RouterMetrics::record_processed_request(worker_url);
                    RouterMetrics::record_policy_decision(self.name(), worker_url);

                    Some(idx)
                } else {
                    // Target worker is unhealthy, fall back to first healthy worker
                    debug!(
                        "Target worker '{}' is unhealthy, falling back to healthy worker",
                        workers[idx].url()
                    );
                    let worker_url = workers[first_healthy_idx].url();

                    workers[first_healthy_idx].increment_processed();
                    RouterMetrics::record_processed_request(worker_url);
                    RouterMetrics::record_policy_decision(self.name(), worker_url);

                    Some(first_healthy_idx)
                }
            }
            None => {
                // Worker not found in current set, fall back to first healthy worker
                let worker_url = workers[first_healthy_idx].url();

                workers[first_healthy_idx].increment_processed();
                RouterMetrics::record_processed_request(worker_url);
                RouterMetrics::record_policy_decision(self.name(), worker_url);

                Some(first_healthy_idx)
            }
        }
    }

    fn name(&self) -> &'static str {
        "consistent_hash"
    }

    fn needs_request_text(&self) -> bool {
        true // We need request text to extract session_id/user_id as fallback
    }

    fn needs_headers(&self) -> bool {
        true // We prefer HTTP headers for routing (x-session-id, etc.)
    }

    fn reset(&self) {
        // Clear the hash ring and force rebuild on next request
        {
            let mut ring = self.hash_ring.write().unwrap();
            ring.clear();
        }
        {
            let mut current = self.current_workers.write().unwrap();
            current.clear();
        }
        info!("Consistent hash policy reset - hash ring cleared");
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn select_worker_pair_with_headers(
        &self,
        prefill_workers: &[Arc<dyn Worker>],
        decode_workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
        headers: Option<&RequestHeaders>,
    ) -> Option<(usize, usize)> {
        // For PD mode, use consistent hashing for both prefill and decode
        // This ensures that the same user's prefill and decode requests
        // go to workers that can share state efficiently

        let prefill_idx =
            self.select_worker_with_headers(prefill_workers, request_text, headers)?;
        let decode_idx = self.select_worker_with_headers(decode_workers, request_text, headers)?;

        Some((prefill_idx, decode_idx))
    }
}

impl Default for ConsistentHashPolicy {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::BasicWorker;
    use crate::core::WorkerType;

    #[test]
    fn test_fbi_hash_consistency() {
        let key = "test_session_123";
        let hash1 = ConsistentHashPolicy::fbi_hash(key);
        let hash2 = ConsistentHashPolicy::fbi_hash(key);
        assert_eq!(hash1, hash2, "Hash function should be deterministic");
    }

    #[test]
    fn test_consistent_hash_selection() {
        let policy = ConsistentHashPolicy::new();
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new(
                "http://worker1:8000".to_string(),
                WorkerType::Regular,
            )),
            Arc::new(BasicWorker::new(
                "http://worker2:8000".to_string(),
                WorkerType::Regular,
            )),
            Arc::new(BasicWorker::new(
                "http://worker3:8000".to_string(),
                WorkerType::Regular,
            )),
        ];

        // Same session should always go to same worker
        let request = r#"{"session_id": "consistent_test"}"#;
        let idx1 = policy.select_worker(&workers, Some(request));
        let idx2 = policy.select_worker(&workers, Some(request));
        let idx3 = policy.select_worker(&workers, Some(request));

        assert_eq!(idx1, idx2);
        assert_eq!(idx2, idx3);
        assert!(idx1.is_some());
    }

    #[test]
    fn test_fbi_hash_reference_vectors() {
        let vectors: &[(&str, u64)] = &[
            ("", 0xc0663e029346e424u64),
            ("a", 0x29d1ab12ec5fea11u64),
            ("123456", 0xa39fb7a9382af9e3u64),
            ("1234567", 0x2291481078afd3dfu64),           // 7 bytes
            ("12345678", 0x6c5f6dd21845cee9u64),          // 8 bytes
            ("123456789", 0xbcd3ad70cd77d49fu64),         // 9 bytes
            ("123456789012345", 0x79e7d84417c7bc2bu64),   // 15 bytes
            ("1234567890123456", 0x8b4af903bfbbe0ccu64),  // 16 bytes
            ("12345678901234567", 0xef19a5325696130eu64), // 17 bytes
            (
                "header:x-session-id:session-123:http://worker-001:8000",
                0x3fb380d48b93f99au64,
            ),
            (
                "a_very_long_key_that_crosses_many_eight_byte_murmur_hash_chunk_boundaries_0123456789abcdefghijklmnopqrstuvwxyz",
                0x352ddd8fbfca3175u64,
            ),
        ];

        for &(key, expected) in vectors {
            assert_eq!(
                ConsistentHashPolicy::fbi_hash(key),
                expected,
                "fbi_hash mismatch for {:?}",
                key
            );
            assert_eq!(
                ConsistentHashPolicy::fbi_hash_slices(&[key.as_bytes()]),
                expected,
                "fbi_hash_slices single-slice mismatch for {:?}",
                key
            );
            // Test every possible 2-way split across the key
            let bytes = key.as_bytes();
            for split in 0..=bytes.len() {
                assert_eq!(
                    ConsistentHashPolicy::fbi_hash_slices(&[&bytes[..split], &bytes[split..]]),
                    expected,
                    "fbi_hash_slices 2-way split at {} mismatch for {:?}",
                    split,
                    key
                );
            }
        }
    }

    #[test]
    fn test_fbi_hash_slices_multi_boundary_splits() {
        // Empty slice list and slices with empty components
        let empty_expected = ConsistentHashPolicy::fbi_hash("");
        assert_eq!(ConsistentHashPolicy::fbi_hash_slices(&[]), empty_expected);
        assert_eq!(
            ConsistentHashPolicy::fbi_hash_slices(&[b"", b"", b""]),
            empty_expected
        );

        // Rendezvous-style 3-part splits across all key lengths 0..=40
        for prefix_len in 0..=20 {
            for suffix_len in 0..=20 {
                let prefix = "p".repeat(prefix_len);
                let suffix = "w".repeat(suffix_len);
                let combined = format!("{}:{}", prefix, suffix);
                let expected = ConsistentHashPolicy::fbi_hash(&combined);
                let actual = ConsistentHashPolicy::fbi_hash_slices(&[
                    prefix.as_bytes(),
                    b":",
                    suffix.as_bytes(),
                ]);
                assert_eq!(
                    actual, expected,
                    "mismatch for prefix_len={}, suffix_len={}",
                    prefix_len, suffix_len
                );
            }
        }

        // Byte-by-byte streaming for a 17-byte key
        let key = "12345678901234567";
        let one_byte_slices: Vec<&[u8]> =
            (0..key.len()).map(|i| &key.as_bytes()[i..i + 1]).collect();
        assert_eq!(
            ConsistentHashPolicy::fbi_hash_slices(&one_byte_slices),
            ConsistentHashPolicy::fbi_hash(key)
        );
    }

    #[test]
    fn test_furc_hash_cache_heap_fallback() {
        let initial = ConsistentHashPolicy::murmur_hash_64a(b"fallback_test_key", FURC_SEED);
        let mut cache = FurcHashCache::new(initial);

        // Reading within stack range (ord < 16) should not allocate heap storage
        let _ = cache.get_bit(15 * 64 + 63);
        assert!(cache.heap.is_empty());

        // Reading beyond stack range (ord >= 16) should seamlessly fall back to heap
        let bit_beyond = cache.get_bit(20 * 64 + 7);
        assert_eq!(cache.heap.len(), 5);

        // Verify the heap-stored word matches repeated murmur_rehash_64a from initial
        let mut expected_word = initial;
        for _ in 0..20 {
            expected_word = ConsistentHashPolicy::murmur_rehash_64a(expected_word);
        }
        assert_eq!(cache.get(20), expected_word);
        assert_eq!(bit_beyond, ((expected_word >> 7) & 1) != 0);
    }

    #[test]
    fn test_extract_dp_info() {
        let policy = ConsistentHashPolicy::new();
        assert_eq!(
            policy.extract_dp_info("http://worker1:8000@0"),
            ("http://worker1:8000", Some(0))
        );
        assert_eq!(
            policy.extract_dp_info("http://worker1:8000@12"),
            ("http://worker1:8000", Some(12))
        );
        assert_eq!(
            policy.extract_dp_info("http://worker1:8000"),
            ("http://worker1:8000", None)
        );
        assert_eq!(
            policy.extract_dp_info("http://worker1:8000@notanumber"),
            ("http://worker1:8000@notanumber", None)
        );
        assert_eq!(
            policy.extract_dp_info("http://a@b@1"),
            ("http://a@b@1", None)
        );
    }

    #[test]
    fn test_consistent_hash_selection_matches_baseline() {
        let reg_workers: Vec<Arc<dyn Worker>> = (1..=6)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://worker{i}:8000"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        let unhealthy_workers: Vec<Arc<dyn Worker>> = (1..=6)
            .map(|i| {
                let w = BasicWorker::new(format!("http://worker{i}:8000"), WorkerType::Regular);
                if i % 2 == 1 {
                    w.set_healthy(false);
                }
                Arc::new(w) as Arc<dyn Worker>
            })
            .collect();
        let dp_workers: Vec<Arc<dyn Worker>> = (0..6)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://worker{}:8000@{}", i / 2 + 1, i),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();

        let policy = ConsistentHashPolicy::new();
        let sessions = [
            "sess-0", "sess-1", "sess-2", "sess-3", "sess-4", "sess-5", "sess-6", "sess-7",
        ];

        let select_all = |pool: &[Arc<dyn Worker>]| -> Vec<Option<usize>> {
            sessions
                .iter()
                .map(|s| {
                    let mut h = RequestHeaders::new();
                    h.insert("x-session-id".to_string(), (*s).to_string());
                    policy.select_worker_with_headers(pool, None, Some(&h))
                })
                .collect()
        };

        assert_eq!(
            select_all(&reg_workers),
            vec![
                Some(4),
                Some(5),
                Some(1),
                Some(2),
                Some(1),
                Some(1),
                Some(1),
                Some(5)
            ]
        );
        assert_eq!(
            select_all(&unhealthy_workers),
            vec![
                Some(1),
                Some(5),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(5)
            ]
        );
        assert_eq!(
            select_all(&dp_workers),
            vec![
                Some(2),
                Some(4),
                Some(4),
                Some(2),
                Some(4),
                Some(0),
                Some(1),
                Some(4)
            ]
        );
    }

    #[test]
    fn test_update_hash_ring_detects_topology_change() {
        let policy = ConsistentHashPolicy::new();
        let workers_v1: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new(
                "http://worker1:8000".to_string(),
                WorkerType::Regular,
            )),
            Arc::new(BasicWorker::new(
                "http://worker2:8000".to_string(),
                WorkerType::Regular,
            )),
        ];
        policy.update_hash_ring(&workers_v1);
        assert_eq!(
            *policy.current_workers.read().unwrap(),
            vec!["http://worker1:8000", "http://worker2:8000"]
        );

        // Same topology should be a no-op
        policy.update_hash_ring(&workers_v1);
        assert_eq!(policy.current_workers.read().unwrap().len(), 2);

        // Adding a worker should rebuild the ring
        let workers_v2: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new(
                "http://worker1:8000".to_string(),
                WorkerType::Regular,
            )),
            Arc::new(BasicWorker::new(
                "http://worker2:8000".to_string(),
                WorkerType::Regular,
            )),
            Arc::new(BasicWorker::new(
                "http://worker3:8000".to_string(),
                WorkerType::Regular,
            )),
        ];
        policy.update_hash_ring(&workers_v2);
        assert_eq!(
            *policy.current_workers.read().unwrap(),
            vec![
                "http://worker1:8000",
                "http://worker2:8000",
                "http://worker3:8000"
            ]
        );
    }
}
