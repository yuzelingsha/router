// vLLM Service Discovery Implementation
// This module implements service discovery for vLLM P2P NCCL and MoRI-IO
// connector coordination

pub use crate::config::MoriIOTransferMode;
use crate::config::{KvConnector, VllmDiscoveryConfig};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::broadcast;
use tracing::{debug, info, warn};

/// Default ping timeout in seconds
const DEFAULT_PING_SECONDS: u64 = 5;

/// Domain separator for HMAC-SHA256 registration authentication
const HMAC_DOMAIN_SEPARATOR: &[u8] = b"vllm-discovery-v1\0";

/// Maximum tracked nonces in the replay cache to bound memory usage
const MAX_REPLAY_CACHE_ENTRIES: usize = 65_536;

/// Maximum nonce length in bytes
const MAX_NONCE_LEN: usize = 256;

/// Compute RFC 2104 HMAC-SHA256 using `sha2::Sha256`.
fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    const BLOCK_SIZE: usize = 64;
    let mut block_key = [0u8; BLOCK_SIZE];
    if key.len() > BLOCK_SIZE {
        let hashed = Sha256::digest(key);
        block_key[..32].copy_from_slice(&hashed);
    } else {
        block_key[..key.len()].copy_from_slice(key);
    }

    let mut o_key_pad = [0x5cu8; BLOCK_SIZE];
    let mut i_key_pad = [0x36u8; BLOCK_SIZE];
    for i in 0..BLOCK_SIZE {
        o_key_pad[i] ^= block_key[i];
        i_key_pad[i] ^= block_key[i];
    }

    let mut inner = Sha256::new();
    inner.update(i_key_pad);
    inner.update(data);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(o_key_pad);
    outer.update(inner_hash);
    outer.finalize().into()
}

/// Constant-time byte slice equality check.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn decode_hex_32(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let bytes = hex.as_bytes();
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = (bytes[i * 2] as char).to_digit(16)?;
        let lo = (bytes[i * 2 + 1] as char).to_digit(16)?;
        out[i] = ((hi << 4) | lo) as u8;
    }
    Some(out)
}

/// Authenticated MessagePack envelope wrapping a worker registration payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuthenticatedRegistrationEnvelope {
    /// Unix timestamp in seconds when the registration was signed.
    pub timestamp: u64,
    /// Unique nonce to prevent replay attacks within the configured window.
    pub nonce: String,
    /// Raw MessagePack-encoded registration payload (`ServiceRegistration` or `MoriIOServiceRegistration`).
    pub payload: Vec<u8>,
    /// Hex-encoded HMAC-SHA256 digest over domain separator, timestamp, nonce, and payload.
    pub signature: String,
}

/// Compute the canonical HMAC-SHA256 tag for a registration envelope.
pub fn compute_registration_hmac(
    secret: &[u8],
    timestamp: u64,
    nonce: &str,
    payload: &[u8],
) -> [u8; 32] {
    let mut mac_input =
        Vec::with_capacity(HMAC_DOMAIN_SEPARATOR.len() + 8 + 8 + nonce.len() + 8 + payload.len());
    mac_input.extend_from_slice(HMAC_DOMAIN_SEPARATOR);
    mac_input.extend_from_slice(&timestamp.to_be_bytes());
    mac_input.extend_from_slice(&(nonce.len() as u64).to_be_bytes());
    mac_input.extend_from_slice(nonce.as_bytes());
    mac_input.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    mac_input.extend_from_slice(payload);
    hmac_sha256(secret, &mac_input)
}

/// Sign a raw registration payload into an `AuthenticatedRegistrationEnvelope`.
pub fn sign_registration_envelope(
    payload: Vec<u8>,
    secret: &[u8],
    timestamp: u64,
    nonce: String,
) -> AuthenticatedRegistrationEnvelope {
    let mac = compute_registration_hmac(secret, timestamp, &nonce, &payload);
    AuthenticatedRegistrationEnvelope {
        timestamp,
        nonce,
        payload,
        signature: encode_hex(&mac),
    }
}

/// Tracks seen nonces within the replay window to prevent replay attacks.
#[derive(Debug, Default)]
struct ReplayGuard {
    seen_nonces: HashMap<String, u64>,
}

impl ReplayGuard {
    fn check_and_record(&mut self, nonce: &str, now: u64, window_secs: u64) -> bool {
        self.seen_nonces
            .retain(|_, &mut expires_at| expires_at > now);

        if self.seen_nonces.contains_key(nonce) {
            return false;
        }

        if self.seen_nonces.len() >= MAX_REPLAY_CACHE_ENTRIES {
            return false;
        }

        self.seen_nonces
            .insert(nonce.to_string(), now.saturating_add(window_secs));
        true
    }
}

/// Parsed host representation from a strict `host:port` or MoRI-IO address.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ParsedHost {
    Ip(IpAddr),
    Hostname(String),
}

/// Single entry in the worker address allowlist.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AllowedWorkerEntry {
    Ipv4Cidr { network: u32, mask: u32 },
    Ipv6Cidr { network: u128, mask: u128 },
    Hostname(String),
}

fn ipv4_prefix_mask(prefix_len: u8) -> u32 {
    if prefix_len == 0 {
        0
    } else {
        u32::MAX << (32 - prefix_len)
    }
}

fn ipv6_prefix_mask(prefix_len: u8) -> u128 {
    if prefix_len == 0 {
        0
    } else {
        u128::MAX << (128 - prefix_len)
    }
}

fn is_valid_hostname(host: &str) -> bool {
    if host.is_empty() || host.len() > 253 {
        return false;
    }
    if host.starts_with('.') || host.ends_with('.') {
        return false;
    }
    let mut has_alpha_or_hyphen = false;
    for label in host.split('.') {
        if label.is_empty() || label.len() > 63 {
            return false;
        }
        if label.starts_with('-') || label.ends_with('-') {
            return false;
        }
        for b in label.bytes() {
            if b.is_ascii_alphabetic() || b == b'-' {
                has_alpha_or_hyphen = true;
            } else if !b.is_ascii_digit() {
                return false;
            }
        }
    }
    // Reject all-numeric dot-separated strings that aren't valid IPv4 addresses
    has_alpha_or_hyphen
}

/// Parse an allowlist entry into a CIDR range, exact IP, or exact hostname.
pub fn parse_allowed_worker_entry(raw: &str) -> Result<AllowedWorkerEntry, String> {
    if raw.is_empty() || raw.trim() != raw {
        return Err(
            "Allowlist entry cannot be empty or contain leading/trailing whitespace".into(),
        );
    }
    if raw.contains("://")
        || raw.contains('?')
        || raw.contains('#')
        || raw.contains('@')
        || raw.contains('\\')
    {
        return Err(format!(
            "Allowlist entry '{}' contains disallowed URL characters",
            raw
        ));
    }

    if let Some((ip_str, prefix_str)) = raw.split_once('/') {
        let prefix_len: u8 = prefix_str
            .parse()
            .map_err(|_| format!("Invalid CIDR prefix length in '{}'", raw))?;
        let ip: IpAddr = ip_str
            .parse()
            .map_err(|_| format!("Invalid IP address in CIDR '{}'", raw))?;
        match ip {
            IpAddr::V4(v4) => {
                if prefix_len > 32 {
                    return Err(format!("IPv4 CIDR prefix length out of range in '{}'", raw));
                }
                let mask = ipv4_prefix_mask(prefix_len);
                Ok(AllowedWorkerEntry::Ipv4Cidr {
                    network: u32::from(v4) & mask,
                    mask,
                })
            }
            IpAddr::V6(v6) => {
                if prefix_len > 128 {
                    return Err(format!("IPv6 CIDR prefix length out of range in '{}'", raw));
                }
                let mask = ipv6_prefix_mask(prefix_len);
                Ok(AllowedWorkerEntry::Ipv6Cidr {
                    network: u128::from(v6) & mask,
                    mask,
                })
            }
        }
    } else if let Ok(ip) = raw.parse::<IpAddr>() {
        match ip {
            IpAddr::V4(v4) => Ok(AllowedWorkerEntry::Ipv4Cidr {
                network: u32::from(v4),
                mask: u32::MAX,
            }),
            IpAddr::V6(v6) => Ok(AllowedWorkerEntry::Ipv6Cidr {
                network: u128::from(v6),
                mask: u128::MAX,
            }),
        }
    } else if is_valid_hostname(raw) {
        Ok(AllowedWorkerEntry::Hostname(raw.to_ascii_lowercase()))
    } else {
        Err(format!(
            "Invalid worker allowlist entry '{}': expected CIDR, IP address, or valid hostname",
            raw
        ))
    }
}

impl AllowedWorkerEntry {
    fn matches(&self, host: &ParsedHost) -> bool {
        match (self, host) {
            (AllowedWorkerEntry::Ipv4Cidr { network, mask }, ParsedHost::Ip(IpAddr::V4(v4))) => {
                (u32::from(*v4) & *mask) == *network
            }
            (AllowedWorkerEntry::Ipv4Cidr { network, mask }, ParsedHost::Ip(IpAddr::V6(v6))) => v6
                .to_ipv4_mapped()
                .is_some_and(|v4| (u32::from(v4) & *mask) == *network),
            (AllowedWorkerEntry::Ipv6Cidr { network, mask }, ParsedHost::Ip(IpAddr::V6(v6))) => {
                (u128::from(*v6) & *mask) == *network
            }
            (AllowedWorkerEntry::Hostname(allowed), ParsedHost::Hostname(actual)) => {
                allowed.eq_ignore_ascii_case(actual)
            }
            _ => false,
        }
    }
}

/// Returns true if an IP address falls in link-local/metadata ranges (`169.254.0.0/16`,
/// `fe80::/10`, or IPv4-mapped IPv6 equivalents) or is unspecified (`0.0.0.0` / `::`).
fn is_blocked_worker_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_link_local() || v4.is_unspecified(),
        IpAddr::V6(v6) => {
            let is_link_local_v6 = (v6.segments()[0] & 0xffc0) == 0xfe80;
            let is_blocked_mapped_v4 = v6
                .to_ipv4_mapped()
                .is_some_and(|v4| v4.is_link_local() || v4.is_unspecified());
            is_link_local_v6 || v6.is_unspecified() || is_blocked_mapped_v4
        }
    }
}

fn is_blocked_worker_hostname(host: &str) -> bool {
    host.eq_ignore_ascii_case("metadata.google.internal")
        || host.eq_ignore_ascii_case("metadata.goog")
}

/// Strict `host:port` parser supporting IPv4, bracketed IPv6 (`[::1]:8000`), and DNS hostnames.
/// Rejects schemes, paths, userinfo, query strings, fragments, whitespace, control characters,
/// and port 0.
fn parse_strict_host_port(addr: &str) -> Result<(ParsedHost, u16), String> {
    if addr.is_empty() {
        return Err("Address cannot be empty".into());
    }
    if addr
        .bytes()
        .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
    {
        return Err(format!(
            "Address '{}' contains whitespace or control characters",
            addr
        ));
    }
    if addr.contains("://")
        || addr.contains('/')
        || addr.contains('?')
        || addr.contains('#')
        || addr.contains('@')
        || addr.contains('\\')
    {
        return Err(format!(
            "Address '{}' must be a strict host:port without scheme, userinfo, path, query, or fragment",
            addr
        ));
    }

    // Try standard SocketAddr first (handles IPv4 `1.2.3.4:8000` and bracketed IPv6 `[::1]:8000`).
    if let Ok(sock) = addr.parse::<SocketAddr>() {
        if sock.port() == 0 {
            return Err(format!("Address '{}' must use a non-zero port", addr));
        }
        return Ok((ParsedHost::Ip(sock.ip()), sock.port()));
    }

    // If it starts with '[', it must have been a valid bracketed IPv6 SocketAddr above.
    if addr.starts_with('[') || addr.contains('[') || addr.contains(']') {
        return Err(format!("Invalid bracketed IPv6 host:port '{}'", addr));
    }

    // Otherwise split on a single ':' for hostname:port.
    let (host_str, port_str) = addr
        .split_once(':')
        .ok_or_else(|| format!("Address '{}' must be in host:port format", addr))?;
    if port_str.contains(':') {
        return Err(format!(
            "Address '{}' contains multiple colons (IPv6 addresses must be bracketed)",
            addr
        ));
    }
    let port: u16 = port_str
        .parse()
        .map_err(|_| format!("Invalid port '{}' in address '{}'", port_str, addr))?;
    if port == 0 {
        return Err(format!("Address '{}' must use a non-zero port", addr));
    }

    if let Ok(ip) = host_str.parse::<Ipv4Addr>() {
        return Ok((ParsedHost::Ip(IpAddr::V4(ip)), port));
    }
    if is_valid_hostname(host_str) {
        return Ok((ParsedHost::Hostname(host_str.to_ascii_lowercase()), port));
    }

    Err(format!("Invalid host '{}' in address '{}'", host_str, addr))
}

/// Check whether a discovery bind address (`host:port`) targets a loopback interface.
/// Returns an error if the bind address itself is not a valid `host:port`.
pub fn is_loopback_bind_address(addr: &str) -> Result<bool, String> {
    let (host, _port) = parse_strict_host_port(addr)?;
    Ok(match host {
        ParsedHost::Ip(IpAddr::V4(v4)) => v4.is_loopback(),
        ParsedHost::Ip(IpAddr::V6(v6)) => v6.is_loopback(),
        ParsedHost::Hostname(h) => h.eq_ignore_ascii_case("localhost"),
    })
}

/// Policy for validating registered worker addresses.
#[derive(Debug, Clone, Default)]
pub struct DiscoveryAddressPolicy {
    allowed_workers: Vec<AllowedWorkerEntry>,
}

impl DiscoveryAddressPolicy {
    pub fn from_allowlist(entries: &[String]) -> Result<Self, String> {
        let mut parsed = Vec::with_capacity(entries.len());
        for entry in entries {
            parsed.push(parse_allowed_worker_entry(entry)?);
        }
        Ok(Self {
            allowed_workers: parsed,
        })
    }

    fn validate_host(&self, host: &ParsedHost, raw_addr: &str) -> Result<(), String> {
        match host {
            ParsedHost::Ip(ip) => {
                if is_blocked_worker_ip(*ip) {
                    return Err(format!(
                        "Address '{}' targets a blocked link-local, metadata, or unspecified IP range",
                        raw_addr
                    ));
                }
            }
            ParsedHost::Hostname(h) => {
                if is_blocked_worker_hostname(h) {
                    return Err(format!(
                        "Address '{}' targets a blocked metadata hostname",
                        raw_addr
                    ));
                }
            }
        }

        if !self.allowed_workers.is_empty()
            && !self.allowed_workers.iter().any(|entry| entry.matches(host))
        {
            return Err(format!(
                "Address '{}' is not permitted by the configured worker allowlist",
                raw_addr
            ));
        }

        Ok(())
    }

    /// Validate a worker `http_address` as strict `host:port` against blocklist and allowlist.
    pub fn validate_http_address(&self, addr: &str) -> Result<(), String> {
        let (host, _port) = parse_strict_host_port(addr)?;
        self.validate_host(&host, addr)
    }

    /// Validate a worker `zmq_address` as strict `host:port`, or for MoRI-IO also allow
    /// structured `host:<host>,handshake:<port>,notify:<port>` strings.
    pub fn validate_zmq_address(
        &self,
        addr: &str,
        kv_connector: KvConnector,
    ) -> Result<(), String> {
        if matches!(kv_connector, KvConnector::MoriIO) && addr.starts_with("host:") {
            return self.validate_moriio_zmq_address(addr);
        }
        let (host, _port) = parse_strict_host_port(addr)?;
        self.validate_host(&host, addr)
    }

    fn validate_moriio_zmq_address(&self, addr: &str) -> Result<(), String> {
        if addr
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
        {
            return Err(format!(
                "MoRI-IO zmq_address '{}' contains whitespace or control characters",
                addr
            ));
        }
        if addr.contains("://")
            || addr.contains('/')
            || addr.contains('?')
            || addr.contains('#')
            || addr.contains('@')
            || addr.contains('\\')
        {
            return Err(format!(
                "MoRI-IO zmq_address '{}' contains disallowed URL characters",
                addr
            ));
        }

        let mut host_val: Option<&str> = None;
        let mut handshake_port: Option<u16> = None;
        let mut notify_port: Option<u16> = None;

        for part in addr.split(',') {
            let (key, val) = part.split_once(':').ok_or_else(|| {
                format!(
                    "Malformed key:value segment '{}' in MoRI-IO zmq_address '{}'",
                    part, addr
                )
            })?;
            match key {
                "host" => {
                    if host_val.is_some() || val.is_empty() {
                        return Err(format!(
                            "Duplicate or empty 'host' field in MoRI-IO zmq_address '{}'",
                            addr
                        ));
                    }
                    host_val = Some(val);
                }
                "handshake" => {
                    if handshake_port.is_some() {
                        return Err(format!(
                            "Duplicate 'handshake' field in MoRI-IO zmq_address '{}'",
                            addr
                        ));
                    }
                    let port: u16 = val.parse().map_err(|_| {
                        format!(
                            "Invalid handshake port '{}' in MoRI-IO zmq_address '{}'",
                            val, addr
                        )
                    })?;
                    if port == 0 {
                        return Err(format!(
                            "Handshake port must be non-zero in MoRI-IO zmq_address '{}'",
                            addr
                        ));
                    }
                    handshake_port = Some(port);
                }
                "notify" => {
                    if notify_port.is_some() {
                        return Err(format!(
                            "Duplicate 'notify' field in MoRI-IO zmq_address '{}'",
                            addr
                        ));
                    }
                    let port: u16 = val.parse().map_err(|_| {
                        format!(
                            "Invalid notify port '{}' in MoRI-IO zmq_address '{}'",
                            val, addr
                        )
                    })?;
                    if port == 0 {
                        return Err(format!(
                            "Notify port must be non-zero in MoRI-IO zmq_address '{}'",
                            addr
                        ));
                    }
                    notify_port = Some(port);
                }
                other => {
                    return Err(format!(
                        "Unknown field '{}' in MoRI-IO zmq_address '{}'",
                        other, addr
                    ));
                }
            }
        }

        let raw_host = host_val
            .ok_or_else(|| format!("Missing 'host' field in MoRI-IO zmq_address '{}'", addr))?;
        if handshake_port.is_none() || notify_port.is_none() {
            return Err(format!(
                "MoRI-IO zmq_address '{}' must include host, handshake, and notify fields",
                addr
            ));
        }

        let parsed_host = if raw_host.starts_with('[') && raw_host.ends_with(']') {
            let inner = &raw_host[1..raw_host.len() - 1];
            let v6: Ipv6Addr = inner.parse().map_err(|_| {
                format!(
                    "Invalid bracketed IPv6 host '{}' in MoRI-IO zmq_address '{}'",
                    raw_host, addr
                )
            })?;
            ParsedHost::Ip(IpAddr::V6(v6))
        } else if let Ok(ip) = raw_host.parse::<IpAddr>() {
            ParsedHost::Ip(ip)
        } else if is_valid_hostname(raw_host) {
            ParsedHost::Hostname(raw_host.to_ascii_lowercase())
        } else {
            return Err(format!(
                "Invalid host '{}' in MoRI-IO zmq_address '{}'",
                raw_host, addr
            ));
        };

        self.validate_host(&parsed_host, addr)
    }
}

/// Service type for registration
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ServiceType {
    Prefill,
    Decode,
}

impl std::fmt::Display for ServiceType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ServiceType::Prefill => write!(f, "P"),
            ServiceType::Decode => write!(f, "D"),
        }
    }
}

/// Service registration data
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServiceRegistration {
    #[serde(rename = "type")]
    pub service_type: String, // "P" or "D"
    pub http_address: String,
    pub zmq_address: String,
}

/// MoRI-IO-specific service registration data.
#[derive(Debug, Clone, Deserialize)]
pub struct MoriIOServiceRegistration {
    #[serde(flatten)]
    pub base: ServiceRegistration,
    pub transfer_mode: String, // "READ" or "WRITE"
    #[serde(default = "default_one")]
    pub tp_size: usize,
    #[serde(default = "default_one")]
    pub dp_size: usize,
}

fn default_one() -> usize {
    1
}

impl MoriIOServiceRegistration {
    pub fn parsed_transfer_mode(&self) -> Option<MoriIOTransferMode> {
        match self.transfer_mode.as_str() {
            "READ" => Some(MoriIOTransferMode::Read),
            "WRITE" => Some(MoriIOTransferMode::Write),
            _ => None,
        }
    }
}

/// Service instance with expiration timestamp
#[derive(Debug, Clone)]
pub struct ServiceInstance {
    pub zmq_address: String,
    pub expires_at: u64, // Unix timestamp
    pub tp_size: usize,
    pub dp_size: usize,
}

/// Service registry maintaining prefill and decode instances
#[derive(Debug)]
pub struct ServiceRegistry {
    prefill_instances: Arc<Mutex<HashMap<String, ServiceInstance>>>,
    decode_instances: Arc<Mutex<HashMap<String, ServiceInstance>>>,
    shutdown_tx: Option<broadcast::Sender<()>>,
    /// Set statically from config or on first authenticated MoRI-IO registration;
    /// subsequent mismatches are rejected.
    pub moriio_transfer_mode: Arc<OnceLock<MoriIOTransferMode>>,
    /// Optional shared secret for HMAC-SHA256 registration authentication.
    auth_secret: Option<Arc<Vec<u8>>>,
    /// Allowed clock skew and replay window in seconds for signed envelopes.
    replay_window_secs: u64,
    /// Nonce replay tracker.
    replay_guard: Arc<Mutex<ReplayGuard>>,
    /// Address validation and worker allowlist policy.
    address_policy: Arc<DiscoveryAddressPolicy>,
}

/// Deserialize a registration message according to the active KV connector.
/// Returns the parsed `ServiceRegistration` and, for MoRI-IO, the validated transfer mode.
/// Returns `None` if the message should be dropped (parse error, unknown mode, or
/// transfer-mode mismatch). The caller is responsible for committing the transfer mode
/// to the `OnceLock` only after the service type and addresses have been validated.
fn parse_registration(
    message_data: &[u8],
    remote_address: &[u8],
    kv_connector: KvConnector,
    stored_transfer_mode: Option<MoriIOTransferMode>,
) -> Option<(
    ServiceRegistration,
    Option<MoriIOTransferMode>,
    usize,
    usize,
)> {
    if matches!(kv_connector, KvConnector::MoriIO) {
        let reg: MoriIOServiceRegistration = match rmp_serde::from_slice(message_data) {
            Ok(r) => r,
            Err(e) => {
                warn!("Failed to parse MoRI-IO service registration: {}", e);
                return None;
            }
        };
        let mode = match reg.parsed_transfer_mode() {
            Some(m) => m,
            None => {
                warn!(
                    "Unknown MoRI-IO transfer_mode '{}' from {}; skipping",
                    reg.transfer_mode,
                    String::from_utf8_lossy(remote_address)
                );
                return None;
            }
        };
        // Check for mismatch against already-committed mode without committing yet.
        if let Some(stored) = stored_transfer_mode {
            if stored != mode {
                warn!(
                    "MoRI-IO transfer_mode mismatch: expected {:?}, got {:?} from {}; skipping",
                    stored,
                    mode,
                    String::from_utf8_lossy(remote_address)
                );
                return None;
            }
        }
        Some((reg.base, Some(mode), reg.tp_size, reg.dp_size))
    } else {
        match rmp_serde::from_slice(message_data) {
            Ok(data) => Some((data, None, 1, 1)),
            Err(e) => {
                warn!("Failed to parse service registration: {}", e);
                None
            }
        }
    }
}

/// Authenticate a ZMQ registration frame if a shared secret is configured.
/// Returns the inner registration payload bytes on success, or `None` if the frame
/// fails authentication, is expired/future-dated, or is a replayed nonce.
fn authenticate_frame<'a>(
    message_data: &'a [u8],
    remote_address: &[u8],
    auth_secret: Option<&[u8]>,
    replay_window_secs: u64,
    replay_guard: &Arc<Mutex<ReplayGuard>>,
    now: u64,
) -> Option<std::borrow::Cow<'a, [u8]>> {
    let Some(secret) = auth_secret else {
        return Some(std::borrow::Cow::Borrowed(message_data));
    };

    let remote_str = String::from_utf8_lossy(remote_address);
    let envelope: AuthenticatedRegistrationEnvelope = match rmp_serde::from_slice(message_data) {
        Ok(env) => env,
        Err(_) => {
            warn!(
                "Rejected unauthenticated or malformed discovery registration frame from {}",
                remote_str
            );
            return None;
        }
    };

    if envelope.nonce.is_empty() || envelope.nonce.len() > MAX_NONCE_LEN {
        warn!(
            "Rejected discovery registration with invalid nonce length from {}",
            remote_str
        );
        return None;
    }

    if now.abs_diff(envelope.timestamp) > replay_window_secs {
        warn!(
            "Rejected discovery registration outside replay window (ts={}, now={}, window={}s) from {}",
            envelope.timestamp, now, replay_window_secs, remote_str
        );
        return None;
    }

    let provided_mac = match decode_hex_32(&envelope.signature) {
        Some(mac) => mac,
        None => {
            warn!(
                "Rejected discovery registration with malformed HMAC signature from {}",
                remote_str
            );
            return None;
        }
    };

    let expected_mac = compute_registration_hmac(
        secret,
        envelope.timestamp,
        &envelope.nonce,
        &envelope.payload,
    );
    if !constant_time_eq(&provided_mac, &expected_mac) {
        warn!(
            "Rejected discovery registration with invalid HMAC signature from {}",
            remote_str
        );
        return None;
    }

    let mut guard = replay_guard.lock().unwrap();
    if !guard.check_and_record(&envelope.nonce, now, replay_window_secs) {
        warn!(
            "Rejected replayed discovery registration nonce '{}' from {}",
            envelope.nonce, remote_str
        );
        return None;
    }

    Some(std::borrow::Cow::Owned(envelope.payload))
}

impl Default for ServiceRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ServiceRegistry {
    /// Create a new service registry with default security settings (no auth secret,
    /// link-local/metadata addresses blocked).
    pub fn new() -> Self {
        Self::with_config(VllmDiscoveryConfig::default())
            .expect("default VllmDiscoveryConfig must be valid")
    }

    /// Create a new service registry configured with authentication, worker address
    /// allowlist, and optional static MoRI-IO transfer mode.
    pub fn with_config(config: VllmDiscoveryConfig) -> Result<Self, String> {
        let address_policy = DiscoveryAddressPolicy::from_allowlist(&config.allowed_workers)?;
        let auth_secret = match config.auth_secret {
            Some(s) if !s.trim().is_empty() => Some(Arc::new(s.into_bytes())),
            Some(_) => {
                return Err("vLLM discovery auth_secret cannot be empty or whitespace".into())
            }
            None => None,
        };
        if config.replay_window_secs == 0 {
            return Err("vLLM discovery replay_window_secs must be > 0".into());
        }

        let moriio_transfer_mode = Arc::new(OnceLock::new());
        if let Some(mode) = config.moriio_transfer_mode {
            let _ = moriio_transfer_mode.set(mode);
            info!("MoRI-IO transfer mode statically configured to {:?}", mode);
        }

        Ok(Self {
            prefill_instances: Arc::new(Mutex::new(HashMap::new())),
            decode_instances: Arc::new(Mutex::new(HashMap::new())),
            shutdown_tx: None,
            moriio_transfer_mode,
            auth_secret,
            replay_window_secs: config.replay_window_secs,
            replay_guard: Arc::new(Mutex::new(ReplayGuard::default())),
            address_policy: Arc::new(address_policy),
        })
    }

    /// Start the ZMQ service discovery listener
    pub async fn start_listener(
        &mut self,
        bind_address: &str,
        kv_connector: KvConnector,
    ) -> Result<(), String> {
        info!(
            "Starting vLLM service discovery listener on {}",
            bind_address
        );
        if self.auth_secret.is_none() {
            warn!(
                "vLLM ZMQ service discovery on {} is running WITHOUT authentication; \
                 configure --vllm-discovery-auth-secret for non-local deployments",
                bind_address
            );
        }

        let (shutdown_tx, mut shutdown_rx) = broadcast::channel(1);
        self.shutdown_tx = Some(shutdown_tx);

        let prefill_instances = Arc::clone(&self.prefill_instances);
        let decode_instances = Arc::clone(&self.decode_instances);
        let moriio_transfer_mode = Arc::clone(&self.moriio_transfer_mode);
        let auth_secret = self.auth_secret.clone();
        let replay_window_secs = self.replay_window_secs;
        let replay_guard = Arc::clone(&self.replay_guard);
        let address_policy = Arc::clone(&self.address_policy);
        let bind_addr = bind_address.to_string();

        tokio::spawn(async move {
            // Initialize ZMQ context and socket
            let context = zmq::Context::new();
            let router_socket = context.socket(zmq::ROUTER).unwrap();

            if let Err(e) = router_socket.bind(&format!("tcp://{}", bind_addr)) {
                warn!("Failed to bind ZMQ socket to {}: {}", bind_addr, e);
                return;
            }

            info!("ZMQ service discovery bound to tcp://{}", bind_addr);

            // Set non-blocking mode for graceful shutdown
            router_socket.set_rcvtimeo(1000).unwrap(); // 1 second timeout

            loop {
                // Check for shutdown signal
                if shutdown_rx.try_recv().is_ok() {
                    info!("Service discovery shutting down");
                    break;
                }

                // Try to receive a message
                match router_socket.recv_multipart(zmq::DONTWAIT) {
                    Ok(message_parts) => {
                        if message_parts.len() >= 2 {
                            let remote_address = message_parts[0].clone();
                            let message_data = &message_parts[1];

                            Self::handle_registration_message(
                                message_data,
                                &remote_address,
                                &prefill_instances,
                                &decode_instances,
                                kv_connector,
                                &moriio_transfer_mode,
                                auth_secret.as_deref().map(Vec::as_slice),
                                replay_window_secs,
                                &replay_guard,
                                &address_policy,
                            )
                            .await;
                        }
                    }
                    Err(zmq::Error::EAGAIN) => {
                        // No message available, continue
                        tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;
                    }
                    Err(e) => {
                        warn!("ZMQ receive error: {}", e);
                        tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;
                    }
                }

                // Clean up expired instances periodically
                Self::cleanup_expired_instances(&prefill_instances, &decode_instances).await;
            }
        });

        Ok(())
    }

    /// Handle incoming service registration message
    #[allow(clippy::too_many_arguments)]
    async fn handle_registration_message(
        message_data: &[u8],
        remote_address: &[u8],
        prefill_instances: &Arc<Mutex<HashMap<String, ServiceInstance>>>,
        decode_instances: &Arc<Mutex<HashMap<String, ServiceInstance>>>,
        kv_connector: KvConnector,
        moriio_transfer_mode: &Arc<OnceLock<MoriIOTransferMode>>,
        auth_secret: Option<&[u8]>,
        replay_window_secs: u64,
        replay_guard: &Arc<Mutex<ReplayGuard>>,
        address_policy: &DiscoveryAddressPolicy,
    ) {
        let current_time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();

        // 1. Authenticate envelope BEFORE parsing registration or touching transfer mode.
        let payload = match authenticate_frame(
            message_data,
            remote_address,
            auth_secret,
            replay_window_secs,
            replay_guard,
            current_time,
        ) {
            Some(payload) => payload,
            None => return,
        };

        // 2. Deserialize registration payload.
        let (data, parsed_mode, tp_size, dp_size) = match parse_registration(
            &payload,
            remote_address,
            kv_connector,
            moriio_transfer_mode.get().copied(),
        ) {
            Some(parsed) => parsed,
            None => return,
        };

        let remote_addr_str = String::from_utf8_lossy(remote_address);

        // 3. Validate service type before address validation or state mutation.
        if !matches!(data.service_type.as_str(), "P" | "D") {
            warn!(
                "Unknown service type '{}' from {}",
                data.service_type, remote_addr_str
            );
            return;
        }

        // 4. Strictly validate http_address and zmq_address before committing transfer mode
        //    or inserting into the registry.
        if let Err(reason) = address_policy.validate_http_address(&data.http_address) {
            warn!(
                "Rejected registration with invalid http_address '{}' from {}: {}",
                data.http_address, remote_addr_str, reason
            );
            return;
        }
        if let Err(reason) = address_policy.validate_zmq_address(&data.zmq_address, kv_connector) {
            warn!(
                "Rejected registration with invalid zmq_address '{}' from {}: {}",
                data.zmq_address, remote_addr_str, reason
            );
            return;
        }

        // 5. Commit transfer mode only after authentication, service type, and addresses pass.
        if let Some(mode) = parsed_mode {
            if moriio_transfer_mode.set(mode).is_ok() {
                info!("MoRI-IO transfer mode set to {:?}", mode);
            }
        }

        let instance = ServiceInstance {
            zmq_address: data.zmq_address.clone(),
            expires_at: current_time + DEFAULT_PING_SECONDS,
            tp_size,
            dp_size,
        };

        match data.service_type.as_str() {
            "P" => {
                let mut prefill = prefill_instances.lock().unwrap();
                let is_new = !prefill.contains_key(&data.http_address);
                prefill.insert(data.http_address.clone(), instance);

                if is_new {
                    info!(
                        "🔵Add Prefill [HTTP:{}, ZMQ:{}]",
                        data.http_address, data.zmq_address
                    );
                } else {
                    debug!(
                        "🔄Update Prefill [HTTP:{}, ZMQ:{}]",
                        data.http_address, data.zmq_address
                    );
                }
            }
            "D" => {
                let mut decode = decode_instances.lock().unwrap();
                let is_new = !decode.contains_key(&data.http_address);
                decode.insert(data.http_address.clone(), instance);

                if is_new {
                    info!(
                        "🔵Add Decode [HTTP:{}, ZMQ:{}]",
                        data.http_address, data.zmq_address
                    );
                } else {
                    debug!(
                        "🔄Update Decode [HTTP:{}, ZMQ:{}]",
                        data.http_address, data.zmq_address
                    );
                }
            }
            _ => unreachable!("service_type already validated above"),
        }
    }

    /// Clean up expired service instances
    async fn cleanup_expired_instances(
        prefill_instances: &Arc<Mutex<HashMap<String, ServiceInstance>>>,
        decode_instances: &Arc<Mutex<HashMap<String, ServiceInstance>>>,
    ) {
        let current_time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();

        // Clean prefill instances
        {
            let mut prefill = prefill_instances.lock().unwrap();
            let expired_keys: Vec<_> = prefill
                .iter()
                .filter(|(_, instance)| instance.expires_at <= current_time)
                .map(|(key, _)| key.clone())
                .collect();

            for key in expired_keys {
                if let Some(instance) = prefill.remove(&key) {
                    info!(
                        "🔴Remove Prefill [HTTP:{}, ZMQ:{}, expired]",
                        key, instance.zmq_address
                    );
                }
            }
        }

        // Clean decode instances
        {
            let mut decode = decode_instances.lock().unwrap();
            let expired_keys: Vec<_> = decode
                .iter()
                .filter(|(_, instance)| instance.expires_at <= current_time)
                .map(|(key, _)| key.clone())
                .collect();

            for key in expired_keys {
                if let Some(instance) = decode.remove(&key) {
                    info!(
                        "🔴Remove Decode [HTTP:{}, ZMQ:{}, expired]",
                        key, instance.zmq_address
                    );
                }
            }
        }
    }

    /// Register a service manually (fallback mode)
    pub fn register_service(
        &self,
        http_address: String,
        zmq_address: String,
        service_type: ServiceType,
    ) {
        let current_time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();

        let instance = ServiceInstance {
            zmq_address: zmq_address.clone(),
            expires_at: current_time + DEFAULT_PING_SECONDS,
            tp_size: 1,
            dp_size: 1,
        };

        match service_type {
            ServiceType::Prefill => {
                let mut prefill = self.prefill_instances.lock().unwrap();
                prefill.insert(http_address.clone(), instance);
                info!(
                    "🔵Manual register Prefill [HTTP:{}, ZMQ:{}]",
                    http_address, zmq_address
                );
            }
            ServiceType::Decode => {
                let mut decode = self.decode_instances.lock().unwrap();
                decode.insert(http_address.clone(), instance);
                info!(
                    "🔵Manual register Decode [HTTP:{}, ZMQ:{}]",
                    http_address, zmq_address
                );
            }
        }
    }

    /// Get tp_size and dp_size for a given HTTP address (from registration payload).
    pub fn get_tp_dp_size(&self, http_address: &str, service_type: ServiceType) -> (usize, usize) {
        let instances = match service_type {
            ServiceType::Prefill => &self.prefill_instances,
            ServiceType::Decode => &self.decode_instances,
        };
        let guard = instances.lock().unwrap();
        guard
            .get(http_address)
            .map(|i| (i.tp_size, i.dp_size))
            .unwrap_or((1, 1))
    }

    /// Get ZMQ address for a given HTTP address
    pub fn get_zmq_address(&self, http_address: &str, service_type: ServiceType) -> Option<String> {
        let instances = match service_type {
            ServiceType::Prefill => &self.prefill_instances,
            ServiceType::Decode => &self.decode_instances,
        };

        let guard = instances.lock().unwrap();
        guard
            .get(http_address)
            .map(|instance| instance.zmq_address.clone())
    }

    /// Get all available prefill instances as `(http_address, zmq_address)`.
    pub fn get_prefill_instances(&self) -> Vec<(String, String)> {
        let guard = self.prefill_instances.lock().unwrap();
        guard
            .iter()
            .map(|(http, instance)| (http.clone(), instance.zmq_address.clone()))
            .collect()
    }

    /// Get all available decode instances as `(http_address, zmq_address)`.
    pub fn get_decode_instances(&self) -> Vec<(String, String)> {
        let guard = self.decode_instances.lock().unwrap();
        guard
            .iter()
            .map(|(http, instance)| (http.clone(), instance.zmq_address.clone()))
            .collect()
    }

    /// Get instance count for debugging
    pub fn get_instance_counts(&self) -> (usize, usize) {
        let prefill_count = self.prefill_instances.lock().unwrap().len();
        let decode_count = self.decode_instances.lock().unwrap().len();
        (prefill_count, decode_count)
    }

    /// Shutdown the service discovery
    pub fn shutdown(&self) {
        if let Some(ref tx) = self.shutdown_tx {
            let _ = tx.send(());
        }
    }
}

impl Drop for ServiceRegistry {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_moriio_msgpack(service_type: &str, transfer_mode: &str) -> Vec<u8> {
        // rmp_serde::to_vec_named produces msgpack — suitable for our deserializer.
        rmp_serde::to_vec_named(&serde_json::json!({
            "type": service_type,
            "http_address": "1.2.3.4:8000",
            "zmq_address": "host:1.2.3.4,handshake:6301,notify:61005",
            "transfer_mode": transfer_mode,
        }))
        .unwrap()
    }

    #[test]
    fn test_moriio_service_registration_deserializes_read() {
        let bytes = make_moriio_msgpack("P", "READ");
        let reg: MoriIOServiceRegistration = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(reg.base.service_type, "P");
        assert_eq!(reg.base.http_address, "1.2.3.4:8000");
        assert_eq!(reg.parsed_transfer_mode(), Some(MoriIOTransferMode::Read));
    }

    #[test]
    fn test_moriio_service_registration_deserializes_write() {
        let bytes = make_moriio_msgpack("D", "WRITE");
        let reg: MoriIOServiceRegistration = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(reg.base.service_type, "D");
        assert_eq!(reg.parsed_transfer_mode(), Some(MoriIOTransferMode::Write));
    }

    #[test]
    fn test_moriio_transfer_mode_mismatch_rejected() {
        let bytes = make_moriio_msgpack("P", "WRITE");
        // Stored mode is READ; incoming is WRITE — should be rejected.
        let result = parse_registration(
            &bytes,
            b"peer",
            KvConnector::MoriIO,
            Some(MoriIOTransferMode::Read),
        );
        assert!(result.is_none());
    }

    #[test]
    fn test_moriio_transfer_mode_consistent_registration_accepted() {
        let bytes = make_moriio_msgpack("P", "WRITE");
        // Stored mode matches incoming mode — should be accepted.
        let result = parse_registration(
            &bytes,
            b"peer",
            KvConnector::MoriIO,
            Some(MoriIOTransferMode::Write),
        );
        assert!(result.is_some());
        let (_, mode, _, _) = result.unwrap();
        assert_eq!(mode, Some(MoriIOTransferMode::Write));
    }

    fn make_registration_msgpack(
        service_type: &str,
        http_address: &str,
        zmq_address: &str,
    ) -> Vec<u8> {
        rmp_serde::to_vec_named(&serde_json::json!({
            "type": service_type,
            "http_address": http_address,
            "zmq_address": zmq_address,
        }))
        .unwrap()
    }

    fn make_moriio_msgpack_with_addrs(
        service_type: &str,
        http_address: &str,
        zmq_address: &str,
        transfer_mode: &str,
    ) -> Vec<u8> {
        rmp_serde::to_vec_named(&serde_json::json!({
            "type": service_type,
            "http_address": http_address,
            "zmq_address": zmq_address,
            "transfer_mode": transfer_mode,
        }))
        .unwrap()
    }

    fn now_secs() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
    }

    fn make_signed_frame(payload: Vec<u8>, secret: &[u8], timestamp: u64, nonce: &str) -> Vec<u8> {
        let env = sign_registration_envelope(payload, secret, timestamp, nonce.to_string());
        rmp_serde::to_vec_named(&env).unwrap()
    }

    #[tokio::test]
    async fn test_unauthenticated_registration_rejected_and_does_not_lock_moriio_mode() {
        let config = VllmDiscoveryConfig {
            auth_secret: Some("super-secret-key".to_string()),
            replay_window_secs: 60,
            allowed_workers: vec!["10.0.0.0/8".to_string()],
            allow_insecure: false,
            moriio_transfer_mode: None,
        };
        let registry = ServiceRegistry::with_config(config).unwrap();

        // Raw unauthenticated MoRI-IO registration attempting to lock WRITE mode.
        let raw_payload = make_moriio_msgpack_with_addrs(
            "P",
            "10.0.0.5:8000",
            "host:10.0.0.5,handshake:6301,notify:61005",
            "WRITE",
        );

        ServiceRegistry::handle_registration_message(
            &raw_payload,
            b"attacker",
            &registry.prefill_instances,
            &registry.decode_instances,
            KvConnector::MoriIO,
            &registry.moriio_transfer_mode,
            registry.auth_secret.as_deref().map(Vec::as_slice),
            registry.replay_window_secs,
            &registry.replay_guard,
            &registry.address_policy,
        )
        .await;

        assert_eq!(registry.get_instance_counts(), (0, 0));
        assert_eq!(registry.moriio_transfer_mode.get(), None);
    }

    #[tokio::test]
    async fn test_invalid_signature_expired_and_replayed_envelopes_rejected() {
        let secret = b"cluster-shared-secret";
        let config = VllmDiscoveryConfig {
            auth_secret: Some(String::from_utf8_lossy(secret).to_string()),
            replay_window_secs: 60,
            allowed_workers: vec!["10.0.0.0/8".to_string()],
            allow_insecure: false,
            moriio_transfer_mode: None,
        };
        let registry = ServiceRegistry::with_config(config).unwrap();
        let payload = make_registration_msgpack("P", "10.0.1.2:8000", "10.0.1.2:5555");
        let now = now_secs();

        // 1. Wrong secret / invalid signature
        let bad_sig_frame = make_signed_frame(payload.clone(), b"wrong-secret", now, "nonce-bad");
        ServiceRegistry::handle_registration_message(
            &bad_sig_frame,
            b"peer",
            &registry.prefill_instances,
            &registry.decode_instances,
            KvConnector::Nixl,
            &registry.moriio_transfer_mode,
            registry.auth_secret.as_deref().map(Vec::as_slice),
            registry.replay_window_secs,
            &registry.replay_guard,
            &registry.address_policy,
        )
        .await;
        assert_eq!(registry.get_instance_counts(), (0, 0));

        // 2. Expired timestamp (older than replay window)
        let expired_frame = make_signed_frame(
            payload.clone(),
            secret,
            now.saturating_sub(120),
            "nonce-exp",
        );
        ServiceRegistry::handle_registration_message(
            &expired_frame,
            b"peer",
            &registry.prefill_instances,
            &registry.decode_instances,
            KvConnector::Nixl,
            &registry.moriio_transfer_mode,
            registry.auth_secret.as_deref().map(Vec::as_slice),
            registry.replay_window_secs,
            &registry.replay_guard,
            &registry.address_policy,
        )
        .await;
        assert_eq!(registry.get_instance_counts(), (0, 0));

        // 3. Future-skewed timestamp
        let future_frame = make_signed_frame(payload.clone(), secret, now + 120, "nonce-future");
        ServiceRegistry::handle_registration_message(
            &future_frame,
            b"peer",
            &registry.prefill_instances,
            &registry.decode_instances,
            KvConnector::Nixl,
            &registry.moriio_transfer_mode,
            registry.auth_secret.as_deref().map(Vec::as_slice),
            registry.replay_window_secs,
            &registry.replay_guard,
            &registry.address_policy,
        )
        .await;
        assert_eq!(registry.get_instance_counts(), (0, 0));

        // 4. Valid signed frame is accepted
        let valid_frame = make_signed_frame(payload, secret, now, "nonce-valid-1");
        ServiceRegistry::handle_registration_message(
            &valid_frame,
            b"peer",
            &registry.prefill_instances,
            &registry.decode_instances,
            KvConnector::Nixl,
            &registry.moriio_transfer_mode,
            registry.auth_secret.as_deref().map(Vec::as_slice),
            registry.replay_window_secs,
            &registry.replay_guard,
            &registry.address_policy,
        )
        .await;
        assert_eq!(registry.get_instance_counts(), (1, 0));

        // 5. Replaying the exact same frame/nonce is rejected
        registry.prefill_instances.lock().unwrap().clear();
        ServiceRegistry::handle_registration_message(
            &valid_frame,
            b"peer",
            &registry.prefill_instances,
            &registry.decode_instances,
            KvConnector::Nixl,
            &registry.moriio_transfer_mode,
            registry.auth_secret.as_deref().map(Vec::as_slice),
            registry.replay_window_secs,
            &registry.replay_guard,
            &registry.address_policy,
        )
        .await;
        assert_eq!(registry.get_instance_counts(), (0, 0));
    }

    #[test]
    fn test_address_validation_blocks_ssrf_and_allows_valid_endpoints() {
        let policy = DiscoveryAddressPolicy::from_allowlist(&[
            "10.0.0.0/8".to_string(),
            "::1".to_string(),
            "fd00::/8".to_string(),
            "worker-1.internal".to_string(),
        ])
        .unwrap();

        // Legitimate addresses pass
        assert!(policy.validate_http_address("10.1.2.3:8000").is_ok());
        assert!(policy.validate_http_address("[::1]:8000").is_ok());
        assert!(policy.validate_http_address("[fd00::42]:8000").is_ok());
        assert!(policy
            .validate_http_address("worker-1.internal:8000")
            .is_ok());
        assert!(policy
            .validate_zmq_address("10.1.2.3:5555", KvConnector::Nixl)
            .is_ok());
        assert!(policy
            .validate_zmq_address(
                "host:10.1.2.3,handshake:6301,notify:61005",
                KvConnector::MoriIO
            )
            .is_ok());
        assert!(policy
            .validate_zmq_address(
                "host:[::1],handshake:6301,notify:61005",
                KvConnector::MoriIO
            )
            .is_ok());

        // Metadata / link-local ranges are always rejected even with default (empty) allowlist
        let open_policy = DiscoveryAddressPolicy::default();
        assert!(open_policy
            .validate_http_address("169.254.169.254:80")
            .is_err());
        assert!(open_policy.validate_http_address("[fe80::1]:8000").is_err());
        assert!(open_policy
            .validate_http_address("[::ffff:169.254.169.254]:80")
            .is_err());
        assert!(open_policy.validate_http_address("0.0.0.0:8000").is_err());
        assert!(open_policy.validate_http_address("[::]:8000").is_err());
        assert!(open_policy
            .validate_http_address("metadata.google.internal:80")
            .is_err());
        assert!(open_policy
            .validate_zmq_address(
                "host:169.254.169.254,handshake:6301,notify:61005",
                KvConnector::MoriIO
            )
            .is_err());

        // Embedded paths, schemes, userinfo, query strings, fragments rejected
        assert!(policy.validate_http_address("10.1.2.3:8000/admin").is_err());
        assert!(policy
            .validate_http_address("http://10.1.2.3:8000")
            .is_err());
        assert!(policy.validate_http_address("user@10.1.2.3:8000").is_err());
        assert!(policy
            .validate_http_address("10.1.2.3:8000?foo=bar")
            .is_err());
        assert!(policy.validate_http_address("10.1.2.3:8000#frag").is_err());
        assert!(policy.validate_http_address("10.1.2.3:0").is_err());

        // Outside configured allowlist rejected
        assert!(policy.validate_http_address("192.168.1.5:8000").is_err());
        assert!(policy
            .validate_http_address("evil.example.com:8000")
            .is_err());
        assert!(policy
            .validate_zmq_address(
                "host:192.168.1.5,handshake:6301,notify:61005",
                KvConnector::MoriIO
            )
            .is_err());
    }

    #[tokio::test]
    async fn test_invalid_address_and_static_mode_protect_moriio_transfer_mode() {
        let secret = b"moriio-secret";
        let now = now_secs();

        // Case 1: Authenticated registration with disallowed address must NOT lock mode
        let registry = ServiceRegistry::with_config(VllmDiscoveryConfig {
            auth_secret: Some("moriio-secret".to_string()),
            replay_window_secs: 60,
            allowed_workers: vec!["10.0.0.0/8".to_string()],
            allow_insecure: false,
            moriio_transfer_mode: None,
        })
        .unwrap();

        let bad_addr_payload = make_moriio_msgpack_with_addrs(
            "P",
            "169.254.169.254:80",
            "host:10.0.0.5,handshake:6301,notify:61005",
            "WRITE",
        );
        let bad_addr_frame = make_signed_frame(bad_addr_payload, secret, now, "nonce-bad-addr");
        ServiceRegistry::handle_registration_message(
            &bad_addr_frame,
            b"peer",
            &registry.prefill_instances,
            &registry.decode_instances,
            KvConnector::MoriIO,
            &registry.moriio_transfer_mode,
            registry.auth_secret.as_deref().map(Vec::as_slice),
            registry.replay_window_secs,
            &registry.replay_guard,
            &registry.address_policy,
        )
        .await;
        assert_eq!(registry.get_instance_counts(), (0, 0));
        assert_eq!(registry.moriio_transfer_mode.get(), None);

        // Case 2: Statically configured MoRI-IO transfer mode cannot be overridden
        let static_registry = ServiceRegistry::with_config(VllmDiscoveryConfig {
            auth_secret: Some("moriio-secret".to_string()),
            replay_window_secs: 60,
            allowed_workers: vec!["10.0.0.0/8".to_string()],
            allow_insecure: false,
            moriio_transfer_mode: Some(MoriIOTransferMode::Read),
        })
        .unwrap();

        assert_eq!(
            static_registry.moriio_transfer_mode.get().copied(),
            Some(MoriIOTransferMode::Read)
        );

        let conflicting_payload = make_moriio_msgpack_with_addrs(
            "P",
            "10.0.0.5:8000",
            "host:10.0.0.5,handshake:6301,notify:61005",
            "WRITE",
        );
        let conflicting_frame =
            make_signed_frame(conflicting_payload, secret, now, "nonce-conflict");
        ServiceRegistry::handle_registration_message(
            &conflicting_frame,
            b"peer",
            &static_registry.prefill_instances,
            &static_registry.decode_instances,
            KvConnector::MoriIO,
            &static_registry.moriio_transfer_mode,
            static_registry.auth_secret.as_deref().map(Vec::as_slice),
            static_registry.replay_window_secs,
            &static_registry.replay_guard,
            &static_registry.address_policy,
        )
        .await;
        assert_eq!(static_registry.get_instance_counts(), (0, 0));
        assert_eq!(
            static_registry.moriio_transfer_mode.get().copied(),
            Some(MoriIOTransferMode::Read)
        );
    }

    #[tokio::test]
    async fn test_zmq_listener_enforces_hmac_authentication_end_to_end() {
        let port = portpicker::pick_unused_port().expect("free port available");
        let bind_addr = format!("127.0.0.1:{}", port);
        let secret = b"e2e-zmq-secret";

        let mut registry = ServiceRegistry::with_config(VllmDiscoveryConfig {
            auth_secret: Some("e2e-zmq-secret".to_string()),
            replay_window_secs: 60,
            allowed_workers: vec!["10.0.0.0/8".to_string(), "::1".to_string()],
            allow_insecure: false,
            moriio_transfer_mode: None,
        })
        .unwrap();
        registry
            .start_listener(&bind_addr, KvConnector::Nixl)
            .await
            .unwrap();

        // Give the ZMQ ROUTER socket a brief moment to bind
        tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;

        let client_ctx = zmq::Context::new();
        let dealer = client_ctx.socket(zmq::DEALER).unwrap();
        dealer.connect(&format!("tcp://{}", bind_addr)).unwrap();

        // 1. Send unauthenticated registration — must be dropped
        let unauth = make_registration_msgpack("P", "10.0.0.1:8000", "10.0.0.1:5555");
        dealer.send(unauth, 0).unwrap();
        tokio::time::sleep(tokio::time::Duration::from_millis(60)).await;
        assert_eq!(registry.get_instance_counts(), (0, 0));

        // 2. Send authenticated registration with IPv6 bracketed address — must be accepted
        let valid_payload = make_registration_msgpack("D", "[::1]:8001", "[::1]:5556");
        let signed = make_signed_frame(valid_payload, secret, now_secs(), "e2e-nonce-1");
        dealer.send(signed, 0).unwrap();

        let mut accepted = false;
        for _ in 0..30 {
            if registry.get_instance_counts() == (0, 1) {
                accepted = true;
                break;
            }
            tokio::time::sleep(tokio::time::Duration::from_millis(20)).await;
        }
        assert!(
            accepted,
            "Authenticated ZMQ registration should be accepted"
        );
        assert_eq!(
            registry.get_zmq_address("[::1]:8001", ServiceType::Decode),
            Some("[::1]:5556".to_string())
        );

        registry.shutdown();
    }
}
