use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use sha2::{Digest, Sha256};
use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

/// Constant-time comparison for bearer tokens using SHA-256 digests.
///
/// Hashing both inputs normalizes length to 32 bytes so neither token length
/// nor token content leaks via early-exit timing differences.
pub fn constant_time_token_eq(provided: &[u8], expected: &[u8]) -> bool {
    let provided_hash = Sha256::digest(provided);
    let expected_hash = Sha256::digest(expected);
    let mut diff: u8 = 0;
    for (a, b) in provided_hash.iter().zip(expected_hash.iter()) {
        diff |= a ^ b;
    }
    std::hint::black_box(diff) == 0
}

/// Parsed worker URL components after syntax validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedWorkerUrl {
    pub scheme: String,
    pub host: String,
    pub port: u16,
    pub literal_ip: Option<IpAddr>,
}

/// A single entry in the worker host/IP/CIDR allowlist.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostAllowlistEntry {
    /// Exact hostname match (lowercased, trailing dot removed).
    ExactHost(String),
    /// Domain suffix match (e.g. `*.cluster.local` or `.cluster.local`).
    /// Stored without leading `*` or `.` (e.g. `cluster.local`), matching `foo.cluster.local`.
    SuffixHost(String),
    /// Exact IP address match (IPv4-mapped IPv6 normalized to IPv4).
    ExactIp(IpAddr),
    /// IPv4 CIDR block.
    Ipv4Cidr { network: u32, mask: u32 },
    /// IPv6 CIDR block.
    Ipv6Cidr { network: u128, mask: u128 },
}

impl HostAllowlistEntry {
    /// Parse a host, wildcard suffix, IP address, or CIDR entry.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("Allowlist entry cannot be empty".to_string());
        }

        // Check CIDR notation (ip/prefix_len)
        if let Some((ip_str, prefix_str)) = trimmed.split_once('/') {
            let ip: IpAddr = ip_str
                .trim_matches(|c| c == '[' || c == ']')
                .parse()
                .map_err(|_| format!("Invalid IP address in CIDR entry '{trimmed}'"))?;
            let prefix: u32 = prefix_str
                .parse()
                .map_err(|_| format!("Invalid prefix length in CIDR entry '{trimmed}'"))?;
            return match ip {
                IpAddr::V4(v4) => {
                    if prefix > 32 {
                        return Err(format!(
                            "IPv4 CIDR prefix length must be <= 32 in '{trimmed}'"
                        ));
                    }
                    let mask = if prefix == 0 {
                        0
                    } else {
                        u32::MAX.checked_shl(32 - prefix).unwrap_or(0)
                    };
                    let network = u32::from(v4) & mask;
                    Ok(Self::Ipv4Cidr { network, mask })
                }
                IpAddr::V6(v6) => {
                    if prefix > 128 {
                        return Err(format!(
                            "IPv6 CIDR prefix length must be <= 128 in '{trimmed}'"
                        ));
                    }
                    let mask = if prefix == 0 {
                        0
                    } else {
                        u128::MAX.checked_shl(128 - prefix).unwrap_or(0)
                    };
                    let network = u128::from(v6) & mask;
                    Ok(Self::Ipv6Cidr { network, mask })
                }
            };
        }

        // Check exact IP literal (optionally bracketed for IPv6)
        let unbracketed = trimmed.trim_matches(|c| c == '[' || c == ']');
        if let Ok(ip) = unbracketed.parse::<IpAddr>() {
            return Ok(Self::ExactIp(normalize_ip(ip)));
        }

        // Hostname or wildcard suffix
        let lower = trimmed.to_ascii_lowercase();
        let lower = lower.trim_end_matches('.');
        if lower.is_empty() {
            return Err(format!("Invalid host allowlist entry '{trimmed}'"));
        }

        if let Some(suffix) = lower.strip_prefix("*.").or_else(|| lower.strip_prefix('.')) {
            if suffix.is_empty() || suffix.contains('*') || suffix.contains(char::is_whitespace) {
                return Err(format!("Invalid wildcard host allowlist entry '{trimmed}'"));
            }
            return Ok(Self::SuffixHost(suffix.to_string()));
        }

        if lower.contains('*')
            || lower.contains(char::is_whitespace)
            || lower.contains(':')
            || lower.contains('/')
        {
            return Err(format!("Invalid host allowlist entry '{trimmed}'"));
        }

        Ok(Self::ExactHost(lower.to_string()))
    }

    pub fn is_ip_or_cidr(&self) -> bool {
        matches!(
            self,
            Self::ExactIp(_) | Self::Ipv4Cidr { .. } | Self::Ipv6Cidr { .. }
        )
    }

    pub fn matches_host(&self, host: &str) -> bool {
        let normalized = normalize_host(host);
        match self {
            Self::ExactHost(h) => normalized == *h,
            Self::SuffixHost(suffix) => {
                normalized.len() > suffix.len()
                    && normalized.ends_with(suffix.as_str())
                    && normalized.as_bytes()[normalized.len() - suffix.len() - 1] == b'.'
            }
            Self::ExactIp(_) | Self::Ipv4Cidr { .. } | Self::Ipv6Cidr { .. } => false,
        }
    }

    pub fn matches_ip(&self, ip: IpAddr) -> bool {
        let ip = normalize_ip(ip);
        match (self, ip) {
            (Self::ExactIp(allowed), candidate) => *allowed == candidate,
            (Self::Ipv4Cidr { network, mask }, IpAddr::V4(v4)) => {
                (u32::from(v4) & *mask) == *network
            }
            (Self::Ipv6Cidr { network, mask }, IpAddr::V6(v6)) => {
                (u128::from(v6) & *mask) == *network
            }
            _ => false,
        }
    }
}

/// Policy governing which worker URLs and resolved IP addresses are permitted.
#[derive(Debug, Clone, Default)]
pub struct WorkerUrlPolicy {
    allowed_hosts: Vec<HostAllowlistEntry>,
    allow_private_ips: bool,
    allow_loopback_ips: bool,
    /// Hostnames explicitly configured at startup (e.g. static `--worker-urls`
    /// or `--api-key-validation-urls`) that remain allowed for connection-time
    /// DNS resolution while still blocking link-local and unspecified IPs.
    trusted_static_hosts: Vec<String>,
}

impl WorkerUrlPolicy {
    pub fn from_config(
        allowed_worker_hosts: &[String],
        allow_private_ips: bool,
        allow_loopback_ips: bool,
    ) -> Result<Self, String> {
        let mut parsed = Vec::with_capacity(allowed_worker_hosts.len());
        for entry in allowed_worker_hosts {
            parsed.push(HostAllowlistEntry::parse(entry)?);
        }
        Ok(Self {
            allowed_hosts: parsed,
            allow_private_ips,
            allow_loopback_ips,
            trusted_static_hosts: Vec::new(),
        })
    }

    pub fn with_trusted_static_urls(mut self, urls: &[String]) -> Self {
        for raw in urls {
            if let Ok(parsed) = validate_worker_url_syntax(raw) {
                let host = normalize_host(&parsed.host);
                if !self.trusted_static_hosts.contains(&host) {
                    self.trusted_static_hosts.push(host);
                }
            } else if let Ok(url) = ::url::Url::parse(raw) {
                if let Some(host) = url.host_str() {
                    let host = normalize_host(host);
                    if !self.trusted_static_hosts.contains(&host) {
                        self.trusted_static_hosts.push(host);
                    }
                }
            }
        }
        self
    }

    fn is_trusted_static_host(&self, host: &str) -> bool {
        let normalized = normalize_host(host);
        self.trusted_static_hosts.iter().any(|h| h == &normalized)
    }

    fn ip_explicitly_allowlisted(&self, ip: IpAddr) -> bool {
        self.allowed_hosts.iter().any(|entry| entry.matches_ip(ip))
    }

    fn host_explicitly_allowlisted(&self, host: &str) -> bool {
        self.allowed_hosts
            .iter()
            .any(|entry| entry.matches_host(host))
    }

    fn has_any_ip_or_cidr_allowlist(&self) -> bool {
        self.allowed_hosts.iter().any(|e| e.is_ip_or_cidr())
    }

    /// Validate a single IP address against blocked ranges and explicit allowlists.
    pub fn validate_ip(&self, ip: IpAddr) -> Result<(), String> {
        let ip = normalize_ip(ip);

        // Always block unspecified, multicast, and broadcast addresses.
        if is_unspecified_ip(ip) {
            return Err(format!(
                "Worker IP {ip} is blocked (unspecified address range)"
            ));
        }
        if ip.is_multicast() || is_broadcast_ip(ip) {
            return Err(format!(
                "Worker IP {ip} is blocked (multicast/broadcast address)"
            ));
        }

        // Always block link-local (including cloud metadata 169.254.169.254 and fe80::/10).
        if is_link_local_ip(ip) {
            return Err(format!(
                "Worker IP {ip} is blocked (link-local address range)"
            ));
        }

        // Block loopback unless explicitly allowed via flag or explicit IP/CIDR allowlist.
        if ip.is_loopback() && !self.allow_loopback_ips && !self.ip_explicitly_allowlisted(ip) {
            return Err(format!(
                "Worker IP {ip} is blocked (loopback address range)"
            ));
        }

        // Block private / RFC1918 / CGNAT / ULA unless explicitly allowed via flag or IP/CIDR allowlist.
        if is_private_or_cgnat_ip(ip)
            && !self.allow_private_ips
            && !self.ip_explicitly_allowlisted(ip)
        {
            return Err(format!("Worker IP {ip} is blocked (private address range)"));
        }

        Ok(())
    }

    /// Validate a host and its resolved IP addresses against the policy.
    pub fn validate_host_and_ips(&self, host: &str, ips: &[IpAddr]) -> Result<(), String> {
        if ips.is_empty() {
            return Err(format!(
                "Worker host '{host}' did not resolve to any IP address"
            ));
        }

        // Trusted static startup hosts still block link-local/unspecified/multicast/broadcast
        // to protect against DNS rebinding to metadata services, while preserving backward
        // compatibility for static private/loopback startup workers.
        if self.is_trusted_static_host(host) {
            for &ip in ips {
                let ip = normalize_ip(ip);
                if is_unspecified_ip(ip)
                    || is_link_local_ip(ip)
                    || ip.is_multicast()
                    || is_broadcast_ip(ip)
                {
                    return Err(format!(
                        "Resolved IP {ip} for host '{host}' is in a forbidden address range"
                    ));
                }
            }
            return Ok(());
        }

        // Enforce host/CIDR allowlist when configured.
        if !self.allowed_hosts.is_empty() {
            let host_allowed = self.host_explicitly_allowlisted(host);
            let all_ips_allowed = ips.iter().all(|&ip| self.ip_explicitly_allowlisted(ip));
            if !host_allowed && !all_ips_allowed {
                return Err(format!(
                    "Worker host '{host}' is not in the configured worker allowlist"
                ));
            }
        }

        // Validate every resolved IP against blocked ranges.
        for &ip in ips {
            self.validate_ip(ip)?;
        }

        Ok(())
    }

    /// Validate a worker URL syntactically, check hostname allowlist, resolve DNS if needed,
    /// and validate all resolved IP addresses before any outbound probe occurs.
    pub async fn validate_worker_url(&self, raw_url: &str) -> Result<Vec<SocketAddr>, String> {
        let parsed = validate_worker_url_syntax(raw_url)?;

        // Fast-path: if host is an IP literal, validate directly without DNS lookup.
        if let Some(ip) = parsed.literal_ip {
            self.validate_host_and_ips(&parsed.host, &[ip])?;
            return Ok(vec![SocketAddr::new(normalize_ip(ip), parsed.port)]);
        }

        // Fast-path: if allowlist is configured with ONLY hostnames (no IP/CIDR entries),
        // reject non-allowlisted hostnames before performing any DNS lookup.
        if !self.allowed_hosts.is_empty()
            && !self.is_trusted_static_host(&parsed.host)
            && !self.host_explicitly_allowlisted(&parsed.host)
            && !self.has_any_ip_or_cidr_allowlist()
        {
            return Err(format!(
                "Worker host '{}' is not in the configured worker allowlist",
                parsed.host
            ));
        }

        // Resolve hostname and validate every returned IP.
        let addrs: Vec<SocketAddr> = tokio::net::lookup_host((parsed.host.as_str(), parsed.port))
            .await
            .map_err(|e| format!("Failed to resolve worker host '{}': {e}", parsed.host))?
            .collect();

        let ips: Vec<IpAddr> = addrs.iter().map(SocketAddr::ip).collect();
        self.validate_host_and_ips(&parsed.host, &ips)?;

        Ok(addrs)
    }
}

/// Strip optional `@dp_rank` suffix and validate worker URL syntax.
pub fn validate_worker_url_syntax(raw_url: &str) -> Result<ParsedWorkerUrl, String> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() {
        return Err("Worker URL cannot be empty".to_string());
    }

    let scheme_ok = trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.starts_with("grpc://");
    if !scheme_ok {
        return Err("Worker URL must start with http://, https://, or grpc://".to_string());
    }

    // Strip optional `@dp_rank` suffix (`http://host:port@0` or `grpc://host:port@0`).
    let to_parse = trimmed
        .rsplit_once('@')
        .and_then(|(prefix, rank)| rank.parse::<u32>().ok().map(|_| prefix))
        .unwrap_or(trimmed);

    let parsed =
        ::url::Url::parse(to_parse).map_err(|e| format!("Invalid worker URL format: {e}"))?;

    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err("Worker URL must not contain userinfo credentials".to_string());
    }

    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err("Worker URL must not contain query parameters or fragments".to_string());
    }

    let host = parsed
        .host_str()
        .filter(|h| !h.is_empty())
        .ok_or_else(|| "Worker URL must have a valid host".to_string())?
        .to_string();

    let port = parsed
        .port_or_known_default()
        .unwrap_or(match parsed.scheme() {
            "https" => 443,
            "grpc" => 50051,
            _ => 80,
        });

    let literal_ip = match parsed.host() {
        Some(::url::Host::Ipv4(v4)) => Some(IpAddr::V4(v4)),
        Some(::url::Host::Ipv6(v6)) => Some(IpAddr::V6(v6)),
        _ => host
            .trim_matches(|c| c == '[' || c == ']')
            .parse::<IpAddr>()
            .ok(),
    };

    Ok(ParsedWorkerUrl {
        scheme: parsed.scheme().to_string(),
        host,
        port,
        literal_ip,
    })
}

/// Custom `reqwest::dns::Resolve` implementation that validates resolved IPs
/// against `WorkerUrlPolicy` at connection time to prevent DNS rebinding.
#[derive(Debug, Clone)]
pub struct ValidatingDnsResolver {
    policy: WorkerUrlPolicy,
}

impl ValidatingDnsResolver {
    pub fn new(policy: WorkerUrlPolicy) -> Self {
        Self { policy }
    }
}

impl Resolve for ValidatingDnsResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let policy = self.policy.clone();
        let host = name.as_str().to_string();
        Box::pin(async move {
            let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host.as_str(), 0))
                .await
                .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { Box::new(e) })?
                .collect();

            let ips: Vec<IpAddr> = addrs.iter().map(SocketAddr::ip).collect();
            if let Err(reason) = policy.validate_host_and_ips(&host, &ips) {
                return Err(
                    Box::new(io::Error::new(io::ErrorKind::PermissionDenied, reason))
                        as Box<dyn std::error::Error + Send + Sync>,
                );
            }

            let iter: Addrs = Box::new(addrs.into_iter());
            Ok(iter)
        })
    }
}

/// Build a `reqwest::Client` configured for outbound worker probes with
/// redirects disabled and connection-time DNS validation enabled.
pub fn build_worker_probe_client(
    timeout: Duration,
    policy: WorkerUrlPolicy,
) -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .timeout(timeout)
        .redirect(reqwest::redirect::Policy::none())
        .dns_resolver(Arc::new(ValidatingDnsResolver::new(policy)))
        .build()
        .map_err(|e| format!("Failed to create HTTP client: {e}"))
}

fn normalize_host(host: &str) -> String {
    host.trim()
        .trim_matches(|c| c == '[' || c == ']')
        .trim_end_matches('.')
        .to_ascii_lowercase()
}

fn normalize_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V4(v4) => IpAddr::V4(v4),
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                IpAddr::V4(v4)
            } else {
                IpAddr::V6(v6)
            }
        }
    }
}

fn is_unspecified_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_unspecified() || v4.octets()[0] == 0,
        IpAddr::V6(v6) => v6.is_unspecified(),
    }
}

fn is_broadcast_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_broadcast(),
        IpAddr::V6(_) => false,
    }
}

fn is_link_local_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_link_local(),
        IpAddr::V6(v6) => is_ipv6_link_local(v6),
    }
}

fn is_ipv6_link_local(v6: Ipv6Addr) -> bool {
    (v6.segments()[0] & 0xffc0) == 0xfe80
}

fn is_private_or_cgnat_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_private() || is_ipv4_cgnat(v4),
        IpAddr::V6(v6) => (v6.segments()[0] & 0xfe00) == 0xfc00,
    }
}

fn is_ipv4_cgnat(v4: Ipv4Addr) -> bool {
    let octets = v4.octets();
    octets[0] == 100 && (octets[1] & 0xc0) == 64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constant_time_token_eq() {
        assert!(constant_time_token_eq(
            b"super-secret-admin",
            b"super-secret-admin"
        ));
        assert!(!constant_time_token_eq(
            b"super-secret-admin",
            b"super-secret-admiN"
        ));
        assert!(!constant_time_token_eq(b"short", b"longer-secret"));
        assert!(!constant_time_token_eq(b"", b"nonempty"));
    }

    #[test]
    fn test_default_policy_blocks_dangerous_ips() {
        let policy = WorkerUrlPolicy::default();

        // Cloud metadata / link-local
        assert!(policy
            .validate_ip("169.254.169.254".parse().unwrap())
            .is_err());
        assert!(policy.validate_ip("fe80::1".parse().unwrap()).is_err());
        assert!(policy
            .validate_ip("::ffff:169.254.169.254".parse().unwrap())
            .is_err());

        // Loopback
        assert!(policy.validate_ip("127.0.0.1".parse().unwrap()).is_err());
        assert!(policy.validate_ip("127.0.0.2".parse().unwrap()).is_err());
        assert!(policy.validate_ip("::1".parse().unwrap()).is_err());
        assert!(policy
            .validate_ip("::ffff:127.0.0.1".parse().unwrap())
            .is_err());

        // Unspecified
        assert!(policy.validate_ip("0.0.0.0".parse().unwrap()).is_err());
        assert!(policy.validate_ip("0.1.2.3".parse().unwrap()).is_err());
        assert!(policy.validate_ip("::".parse().unwrap()).is_err());

        // Private / RFC1918 / CGNAT / ULA
        assert!(policy.validate_ip("10.0.0.1".parse().unwrap()).is_err());
        assert!(policy.validate_ip("172.16.0.1".parse().unwrap()).is_err());
        assert!(policy.validate_ip("192.168.1.1".parse().unwrap()).is_err());
        assert!(policy.validate_ip("100.64.0.1".parse().unwrap()).is_err());
        assert!(policy.validate_ip("fc00::1".parse().unwrap()).is_err());
        assert!(policy.validate_ip("fd12:3456::1".parse().unwrap()).is_err());

        // Public IP allowed when allowlist is empty
        assert!(policy.validate_ip("93.184.216.34".parse().unwrap()).is_ok());
    }

    #[test]
    fn test_allowlist_cidr_and_hostname_matching() {
        let policy = WorkerUrlPolicy::from_config(
            &[
                "10.244.0.0/16".to_string(),
                "*.workers.internal".to_string(),
                "worker-exact.example.com".to_string(),
            ],
            false,
            false,
        )
        .unwrap();

        // Explicit CIDR allows that private subnet
        assert!(policy
            .validate_host_and_ips("10.244.1.10", &["10.244.1.10".parse().unwrap()])
            .is_ok());
        // Other private subnets are still blocked
        assert!(policy
            .validate_host_and_ips("10.245.1.10", &["10.245.1.10".parse().unwrap()])
            .is_err());
        // Non-allowlisted public host is blocked
        assert!(policy
            .validate_host_and_ips("evil.example.com", &["93.184.216.34".parse().unwrap()])
            .is_err());
        // Wildcard allowlisted host resolving to public IP is allowed
        assert!(policy
            .validate_host_and_ips(
                "node1.workers.internal",
                &["93.184.216.34".parse().unwrap()]
            )
            .is_ok());
        // Wildcard allowlisted host resolving to metadata IP (DNS rebinding!) is BLOCKED
        assert!(policy
            .validate_host_and_ips(
                "node1.workers.internal",
                &["169.254.169.254".parse().unwrap()]
            )
            .is_err());
        // Wildcard allowlisted host resolving to loopback is BLOCKED unless allowed
        assert!(policy
            .validate_host_and_ips("node1.workers.internal", &["127.0.0.1".parse().unwrap()])
            .is_err());
        // Exact host match
        assert!(policy
            .validate_host_and_ips(
                "worker-exact.example.com",
                &["93.184.216.34".parse().unwrap()]
            )
            .is_ok());
    }

    #[test]
    fn test_url_syntax_validation() {
        assert!(validate_worker_url_syntax("http://worker1:8000").is_ok());
        assert!(validate_worker_url_syntax("https://worker1:8443").is_ok());
        assert!(validate_worker_url_syntax("grpc://worker1:50051@0").is_ok());
        assert!(validate_worker_url_syntax("ftp://worker1:21").is_err());
        assert!(validate_worker_url_syntax("http://allowed@169.254.169.254:80").is_err());
        assert!(validate_worker_url_syntax("http://worker1:8000?foo=bar").is_err());
        assert!(validate_worker_url_syntax("http://worker1:8000#frag").is_err());
        assert!(validate_worker_url_syntax("").is_err());
    }

    #[tokio::test]
    async fn test_validate_worker_url_rejects_metadata_and_loopback() {
        let policy = WorkerUrlPolicy::default();
        assert!(policy
            .validate_worker_url("http://169.254.169.254:80")
            .await
            .is_err());
        assert!(policy
            .validate_worker_url("http://127.0.0.1:8000")
            .await
            .is_err());
        assert!(policy
            .validate_worker_url("http://10.0.0.1:8000")
            .await
            .is_err());
        assert!(policy
            .validate_worker_url("http://0.0.0.0:8000")
            .await
            .is_err());
    }

    #[tokio::test]
    async fn test_allow_loopback_flag() {
        let policy = WorkerUrlPolicy::from_config(&[], false, true).unwrap();
        assert!(policy
            .validate_worker_url("http://127.0.0.1:8000")
            .await
            .is_ok());
        // Link-local is STILL blocked even when loopback is allowed
        assert!(policy
            .validate_worker_url("http://169.254.169.254:80")
            .await
            .is_err());
    }
}
