use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::AppError;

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
    pub as_of: Option<String>,
    pub include_market_lab: Option<bool>,
    pub compatible_horizons: Option<Vec<String>>,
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
    pub mark_price: Option<f64>,
    pub initial_capital: Option<f64>,
    pub current_cash: Option<f64>,
    pub current_shares: Option<f64>,
    pub avg_entry_price: Option<f64>,
    pub holding_bars: Option<u32>,
    pub market_bench_dd_60: Option<f64>,
    pub daily_return: Option<f64>,
    pub is_zero_volume: Option<bool>,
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

#[derive(Debug)]
struct BreakerState {
    consecutive_failures: u32,
    opened_at: Option<Instant>,
}

/// Typed HTTP client for internal Rust -> Python intelligence communication
/// with request timeout, correlation ID forwarding, and circuit-breaker protection.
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
            .timeout(Duration::from_millis(timeout_ms))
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
            // Half-open: allow one probe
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
            .map_err(|e| {
                self.record_failure();
                AppError::ServiceUnavailable(format!("Python intelligence unreachable: {e}"))
            })?;

        if !resp.status().is_success() {
            let status = resp.status();
            self.record_failure();
            return Err(AppError::BadGateway(format!(
                "Python intelligence returned HTTP {status}"
            )));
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
            .map_err(|e| {
                self.record_failure();
                AppError::ServiceUnavailable(format!("Python intelligence unreachable: {e}"))
            })?;

        if !resp.status().is_success() {
            let status = resp.status();
            self.record_failure();
            return Err(AppError::BadGateway(format!(
                "Python intelligence returned HTTP {status}"
            )));
        }

        let parsed = resp.json::<T>().await.map_err(|e| {
            self.record_failure();
            AppError::BadGateway(format!("Invalid Python intelligence payload: {e}"))
        })?;
        self.record_success();
        Ok(parsed)
    }
}
