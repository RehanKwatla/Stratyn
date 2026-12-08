use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::AppError;

pub fn validate_symbol(raw: &str) -> Result<String, AppError> {
    let up = raw.trim().to_ascii_uppercase();
    if up.is_empty()
        || up.len() > 32
        || !up
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'^' || b == b'.' || b == b'_' || b == b'-')
    {
        return Err(AppError::InvalidRequest(format!("Invalid symbol: {raw}")));
    }
    Ok(up)
}

/// Preserves exact Phase G CandidateSignal contract across Rust <-> Python boundary.
/// Optional fields remain `Option<...>` and are never coerced to 0.0.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateSignalDto {
    pub schema_version: String,
    pub candidate_id: String,
    pub source_type: String,
    pub strategy_id: String,
    pub model_version: String,
    pub symbol: String,
    pub signal_timestamp: String,
    pub data_timestamp: String,
    pub direction: i8,
    pub prediction_horizon: String,
    pub validity: bool,
    pub provenance: String,
    pub signal_strength: Option<f64>,
    pub expected_return: Option<f64>,
    pub confidence: Option<f64>,
    pub uncertainty: Option<f64>,
    pub holding_period: Option<u32>,
    pub stop_price: Option<f64>,
    pub required_features: Option<Vec<String>>,
    pub evaluation_status: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidatesResponseDto {
    pub symbol: String,
    pub as_of_utc: String,
    pub count: usize,
    pub candidates: Vec<CandidateSignalDto>,
    pub persisted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskResponseDto {
    pub symbol: String,
    pub data_timestamp: String,
    pub model_version: String,
    pub validity: bool,
    pub volatility_forecast: Option<f64>,
    pub high_vol_prob: Option<f64>,
    pub tail_loss_prob: Option<f64>,
    pub trade_suitability: Option<f64>,
    pub uncertainty: Option<f64>,
    pub risk_classification: String,
    pub non_directional: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectionRequestDto {
    pub symbol: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub as_of: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_market_lab: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compatible_horizons: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_age_seconds: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectionResponseDto {
    pub symbol: String,
    pub as_of_utc: String,
    pub action: String,
    pub selected_candidate: Option<CandidateSignalDto>,
    pub reason_codes: Vec<String>,
    pub risk_assessment: RiskResponseDto,
    pub eligible_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulationRequestDto {
    pub candidate: CandidateSignalDto,
    pub fill_price: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mark_price: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub initial_capital: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub current_cash: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub current_shares: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub avg_entry_price: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub holding_bars: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub market_bench_dd_60: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub daily_return: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_zero_volume: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub risk_context: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulationResponseDto {
    pub paper_trading_only: bool,
    pub candidate_id: String,
    pub approved: bool,
    pub action_taken: String,
    pub approved_target_weight: f64,
    pub risk_reasons: Vec<String>,
    pub executed: bool,
    pub side: String,
    pub shares_delta: f64,
    pub fill_price: f64,
    pub cost_paid: f64,
    pub execution_status: String,
    pub portfolio_equity: f64,
    pub portfolio_cash: f64,
    pub portfolio_shares: f64,
    pub persisted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketDataResponseDto {
    pub status: String,
    pub symbol: String,
    pub provider: String,
    pub adjustment_basis: String,
    pub bars_count: usize,
    pub latest_bar: Option<Value>,
    pub sector: Option<String>,
    pub industry_factors: Option<Value>,
    pub causal_swings_count: usize,
    pub causal_swings: Vec<Value>,
    pub research_context: Option<Value>,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PythonDependencyChecksDto {
    pub timescaledb: String,
    pub redis: String,
    pub market_lab: String,
    #[serde(default = "default_unverified")]
    pub tredye_noti: String,
}

fn default_unverified() -> String {
    "unverified".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PythonHealthDto {
    pub status: String,
    pub service: String,
    pub version: String,
    pub paper_trading_only: bool,
    pub timestamp_utc: String,
    pub checks: PythonDependencyChecksDto,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowMetricsDto {
    pub ltp: Option<f64>,
    pub vwap: Option<f64>,
    pub poc: Option<f64>,
    pub val: Option<f64>,
    pub vah: Option<f64>,
    pub buy_pct: Option<f64>,
    pub sell_pct: Option<f64>,
    pub book_buy_pct: Option<f64>,
    pub cvd: Option<f64>,
    pub imbalance: Option<f64>,
    pub rupee_flow_cr: Option<f64>,
    pub strength_score: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowAggressorDto {
    pub buy_volume: Option<f64>,
    pub sell_volume: Option<f64>,
    pub samples: Option<i64>,
    pub reliable: bool,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowIntelligenceResponseDto {
    pub symbol: String,
    pub classification: String,
    pub source: String,
    pub source_timestamp: Option<String>,
    pub received_timestamp: String,
    pub freshness: String,
    pub quality: String,
    pub metrics: FlowMetricsDto,
    pub aggressor: FlowAggressorDto,
    pub order_blocks: Option<Value>,
    #[serde(default)]
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowHistoryResponseDto {
    pub symbol: String,
    pub count: usize,
    pub limit: u32,
    pub snapshots: Vec<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceCapabilityDto {
    pub capability: String,
    pub source_name: String,
    pub available: bool,
    pub freshness_status: String,
    pub source_timestamp: Option<String>,
    pub received_timestamp: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceAvailabilityResponseDto {
    pub symbol: String,
    pub primary_price_feed_tier: String,
    pub capabilities: Vec<SourceCapabilityDto>,
}

#[derive(Debug)]
struct BreakerState {
    consecutive_failures: u32,
    opened_at: Option<Instant>,
}

/// Typed HTTP client for internal Rust -> Python intelligence communication
/// with connection pooling, timeouts, correlation ID forwarding, and circuit-breaker protection.
#[derive(Clone)]
pub struct PythonIntelClient {
    base_url: String,
    http: Client,
    breaker: Arc<Mutex<BreakerState>>,
    failure_threshold: u32,
    cooldown: Duration,
}

impl PythonIntelClient {
    pub fn new(
        base_url: String,
        timeout_ms: u64,
        failure_threshold: u32,
        cooldown_secs: u64,
    ) -> Self {
        let http = Client::builder()
            .connect_timeout(Duration::from_millis(2500))
            .timeout(Duration::from_millis(timeout_ms))
            .pool_max_idle_per_host(16)
            .build()
            .expect("reqwest client build");
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            http,
            breaker: Arc::new(Mutex::new(BreakerState {
                consecutive_failures: 0,
                opened_at: None,
            })),
            failure_threshold,
            cooldown: Duration::from_secs(cooldown_secs),
        }
    }

    fn check_breaker(&self) -> Result<(), AppError> {
        let mut guard = self.breaker.lock().expect("breaker mutex");
        if let Some(opened_at) = guard.opened_at {
            if opened_at.elapsed() < self.cooldown {
                return Err(AppError::ServiceUnavailable(
                    "Python intelligence circuit breaker open".to_string(),
                ));
            }
            guard.opened_at = None;
        }
        Ok(())
    }

    fn record_success(&self) {
        let mut guard = self.breaker.lock().expect("breaker mutex");
        guard.consecutive_failures = 0;
        guard.opened_at = None;
    }

    fn record_failure(&self) {
        let mut guard = self.breaker.lock().expect("breaker mutex");
        guard.consecutive_failures += 1;
        if guard.consecutive_failures >= self.failure_threshold {
            guard.opened_at = Some(Instant::now());
        }
    }

    fn map_reqwest_err(&self, err: reqwest::Error) -> AppError {
        self.record_failure();
        if err.is_timeout() {
            AppError::UpstreamTimeout("Python intelligence request timed out".to_string())
        } else {
            AppError::ServiceUnavailable("Python intelligence unreachable".to_string())
        }
    }

    fn map_status_err(&self, status: reqwest::StatusCode) -> AppError {
        if status.is_server_error() {
            self.record_failure();
            return AppError::BadGateway(format!("Python intelligence returned HTTP {status}"));
        }
        match status.as_u16() {
            400 | 422 => AppError::InvalidRequest("Upstream validation error".to_string()),
            404 => AppError::NotFound("Resource not found".to_string()),
            429 => AppError::RateLimited("Upstream rate limit exceeded".to_string()),
            _ => AppError::BadGateway(format!("Python intelligence returned HTTP {status}")),
        }
    }

    pub async fn get_health(&self, request_id: &str) -> Result<PythonHealthDto, AppError> {
        self.check_breaker()?;
        let url = format!("{}/health", self.base_url);
        self.get_json(&url, request_id).await
    }

    pub async fn get_flow_universe(
        &self,
        q: Option<&str>,
        feed_tier: Option<&str>,
        dominance_side: Option<&str>,
        page: u32,
        page_size: u32,
        request_id: &str,
    ) -> Result<Value, AppError> {
        self.check_breaker()?;
        let mut req = self
            .http
            .get(format!("{}/intel/flow/universe", self.base_url))
            .header("x-request-id", request_id)
            .query(&[
                ("page", page.to_string()),
                ("page_size", page_size.to_string()),
            ]);
        if let Some(qv) = q {
            if !qv.trim().is_empty() {
                req = req.query(&[("q", qv.trim())]);
            }
        }
        if let Some(ft) = feed_tier {
            if !ft.trim().is_empty() {
                req = req.query(&[("feed_tier", ft.trim())]);
            }
        }
        if let Some(ds) = dominance_side {
            if !ds.trim().is_empty() {
                req = req.query(&[("dominance_side", ds.trim())]);
            }
        }
        let resp = req.send().await.map_err(|e| self.map_reqwest_err(e))?;
        if !resp.status().is_success() {
            return Err(self.map_status_err(resp.status()));
        }
        let parsed = resp.json::<Value>().await.map_err(|e| {
            self.record_failure();
            AppError::BadGateway(format!("Invalid Python payload: {e}"))
        })?;
        self.record_success();
        Ok(parsed)
    }

    pub async fn get_flow(
        &self,
        symbol: &str,
        request_id: &str,
    ) -> Result<FlowIntelligenceResponseDto, AppError> {
        self.check_breaker()?;
        let url = format!("{}/intel/flow/{}", self.base_url, symbol);
        self.get_json(&url, request_id).await
    }

    pub async fn get_flow_history(
        &self,
        symbol: &str,
        start: Option<&str>,
        end: Option<&str>,
        limit: u32,
        request_id: &str,
    ) -> Result<FlowHistoryResponseDto, AppError> {
        self.check_breaker()?;
        let mut req = self
            .http
            .get(format!("{}/intel/flow/{}/history", self.base_url, symbol))
            .header("x-request-id", request_id)
            .query(&[("limit", limit.to_string())]);
        if let Some(s) = start {
            req = req.query(&[("start", s)]);
        }
        if let Some(e) = end {
            req = req.query(&[("end", e)]);
        }
        let resp = req.send().await.map_err(|e| self.map_reqwest_err(e))?;
        if !resp.status().is_success() {
            return Err(self.map_status_err(resp.status()));
        }
        let parsed = resp.json::<FlowHistoryResponseDto>().await.map_err(|e| {
            self.record_failure();
            AppError::BadGateway(format!("Invalid Python payload: {e}"))
        })?;
        self.record_success();
        Ok(parsed)
    }

    pub async fn get_sources(
        &self,
        symbol: &str,
        request_id: &str,
    ) -> Result<SourceAvailabilityResponseDto, AppError> {
        self.check_breaker()?;
        let url = format!("{}/intel/sources/{}", self.base_url, symbol);
        self.get_json(&url, request_id).await
    }

    pub async fn stream_events(&self, request_id: &str) -> Result<reqwest::Response, AppError> {
        self.check_breaker()?;
        let url = format!("{}/intel/events/stream", self.base_url);
        let resp = self
            .http
            .get(url)
            .header("x-request-id", request_id)
            .send()
            .await
            .map_err(|e| self.map_reqwest_err(e))?;
        if !resp.status().is_success() {
            return Err(self.map_status_err(resp.status()));
        }
        self.record_success();
        Ok(resp)
    }

    pub async fn get_candidates(
        &self,
        symbol: &str,
        include_market_lab: bool,
        request_id: &str,
    ) -> Result<CandidatesResponseDto, AppError> {
        self.check_breaker()?;
        let url = format!(
            "{}/intel/candidates/{}?include_market_lab={}",
            self.base_url, symbol, include_market_lab
        );
        self.get_json(&url, request_id).await
    }

    pub async fn get_risk(
        &self,
        symbol: &str,
        request_id: &str,
    ) -> Result<RiskResponseDto, AppError> {
        self.check_breaker()?;
        let url = format!("{}/intel/risk/{}", self.base_url, symbol);
        self.get_json(&url, request_id).await
    }

    pub async fn select_candidate(
        &self,
        symbol: &str,
        body: &SelectionRequestDto,
        request_id: &str,
    ) -> Result<SelectionResponseDto, AppError> {
        self.check_breaker()?;
        let url = format!("{}/intel/selection/{}", self.base_url, symbol);
        self.post_json(&url, body, request_id).await
    }

    pub async fn simulate(
        &self,
        body: &SimulationRequestDto,
        request_id: &str,
    ) -> Result<SimulationResponseDto, AppError> {
        self.check_breaker()?;
        let url = format!("{}/intel/simulate", self.base_url);
        self.post_json(&url, body, request_id).await
    }

    pub async fn get_market_data(
        &self,
        symbol: &str,
        request_id: &str,
    ) -> Result<MarketDataResponseDto, AppError> {
        self.check_breaker()?;
        let url = format!("{}/intel/market/{}", self.base_url, symbol);
        self.get_json(&url, request_id).await
    }

    pub async fn orchestration_decide(
        &self,
        body: &Value,
        request_id: &str,
    ) -> Result<Value, AppError> {
        self.check_breaker()?;
        let url = format!("{}/intel/orchestration/decide", self.base_url);
        self.post_json(&url, body, request_id).await
    }

    pub async fn orchestration_status(&self, request_id: &str) -> Result<Value, AppError> {
        self.check_breaker()?;
        let url = format!("{}/intel/orchestration/status", self.base_url);
        self.get_json(&url, request_id).await
    }

    pub async fn orchestration_decisions(
        &self,
        limit: u32,
        request_id: &str,
    ) -> Result<Value, AppError> {
        self.check_breaker()?;
        let url = format!(
            "{}/intel/orchestration/decisions?limit={}",
            self.base_url, limit
        );
        self.get_json(&url, request_id).await
    }

    pub async fn orchestration_decision_by_id(
        &self,
        decision_id: &str,
        request_id: &str,
    ) -> Result<Value, AppError> {
        self.check_breaker()?;
        let url = format!(
            "{}/intel/orchestration/decisions/{}",
            self.base_url, decision_id
        );
        self.get_json(&url, request_id).await
    }

    pub async fn orchestration_portfolio(&self, request_id: &str) -> Result<Value, AppError> {
        self.check_breaker()?;
        let url = format!("{}/intel/orchestration/portfolio", self.base_url);
        self.get_json(&url, request_id).await
    }

    pub async fn proxy_get_json(&self, path: &str, request_id: &str) -> Result<Value, AppError> {
        self.check_breaker()?;
        let url = format!("{}{}", self.base_url, path);
        self.get_json(&url, request_id).await
    }

    pub async fn proxy_post_json(
        &self,
        path: &str,
        body: &Value,
        request_id: &str,
    ) -> Result<Value, AppError> {
        self.check_breaker()?;
        let url = format!("{}{}", self.base_url, path);
        self.post_json(&url, body, request_id).await
    }

    async fn get_json<T: for<'de> Deserialize<'de>>(
        &self,
        url: &str,
        request_id: &str,
    ) -> Result<T, AppError> {
        let resp = self
            .http
            .get(url)
            .header("x-request-id", request_id)
            .send()
            .await
            .map_err(|e| self.map_reqwest_err(e))?;

        if !resp.status().is_success() {
            return Err(self.map_status_err(resp.status()));
        }

        let parsed = resp.json::<T>().await.map_err(|e| {
            self.record_failure();
            AppError::BadGateway(format!("Invalid Python intelligence payload: {e}"))
        })?;
        self.record_success();
        Ok(parsed)
    }

    async fn post_json<B: Serialize, T: for<'de> Deserialize<'de>>(
        &self,
        url: &str,
        body: &B,
        request_id: &str,
    ) -> Result<T, AppError> {
        let resp = self
            .http
            .post(url)
            .header("x-request-id", request_id)
            .json(body)
            .send()
            .await
            .map_err(|e| self.map_reqwest_err(e))?;

        if !resp.status().is_success() {
            return Err(self.map_status_err(resp.status()));
        }

        let parsed = resp.json::<T>().await.map_err(|e| {
            self.record_failure();
            AppError::BadGateway(format!("Invalid Python intelligence payload: {e}"))
        })?;
        self.record_success();
        Ok(parsed)
    }
}
