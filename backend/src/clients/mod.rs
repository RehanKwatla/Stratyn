pub mod python_intel;

use std::net::SocketAddr;
use std::time::Duration;
use tokio::net::TcpStream;
use tokio::time::timeout;

/// Probes TCP reachability of a local/remote dependency URL without blocking.
/// Returns "ok", "unreachable", or "unverified".
pub async fn probe_tcp_dependency(raw_url: &str, timeout_ms: u64) -> &'static str {
    let Some(host_port) = extract_host_port(raw_url) else {
        return "unverified";
    };
    let Ok(addrs) = tokio::net::lookup_host(host_port).await else {
        return "unreachable";
    };
    for addr in addrs {
        if let Ok(Ok(_)) =
            timeout(Duration::from_millis(timeout_ms), TcpStream::connect(addr)).await
        {
            return "ok";
        }
    }
    "unreachable"
}

fn extract_host_port(raw_url: &str) -> Option<String> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() {
        return None;
    }
    let after_scheme = trimmed
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(trimmed);
    let authority = after_scheme.split('/').next()?.split('?').next()?;
    let host_port = authority
        .rsplit_once('@')
        .map(|(_, hp)| hp)
        .unwrap_or(authority);
    if host_port.is_empty() {
        return None;
    }
    if host_port.contains(':') || host_port.parse::<SocketAddr>().is_ok() {
        Some(host_port.to_string())
    } else if trimmed.starts_with("https://") {
        Some(format!("{}:443", host_port))
    } else if trimmed.starts_with("http://") {
        Some(format!("{}:80", host_port))
    } else {
        None
    }
}
