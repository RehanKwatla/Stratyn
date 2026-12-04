use std::time::Duration;
use tokio::net::TcpStream;
use tokio::time::timeout;

/// Probe TCP reachability of a host:port extracted from a URL with a strict timeout.
/// Returns "ok" if TCP handshake succeeds, "unreachable" on failure/timeout, or "unverified" if unparseable.
pub async fn probe_tcp_dependency(url: &str, timeout_ms: u64) -> &'static str {
    let Some(host_port) = extract_host_port(url) else {
        return "unverified";
    };
    match timeout(Duration::from_millis(timeout_ms), TcpStream::connect(&host_port)).await {
        Ok(Ok(_stream)) => "ok",
        Ok(Err(_)) | Err(_) => "unreachable",
    }
}

fn extract_host_port(url: &str) -> Option<String> {
    let without_scheme = url.split("://").nth(1).unwrap_or(url);
    let after_auth = without_scheme.rsplit('@').next().unwrap_or(without_scheme);
    let host_port = after_auth.split('/').next().unwrap_or(after_auth).trim();
    if host_port.is_empty() || !host_port.contains(':') {
        return None;
    }
    Some(host_port.to_string())
}
