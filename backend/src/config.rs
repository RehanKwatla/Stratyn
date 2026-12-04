use std::collections::HashMap;
use std::env;
use std::fmt;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("Missing required environment variable: {0}")]
    MissingVar(&'static str),
    #[error("Invalid value for {0}: {1}")]
    InvalidValue(&'static str, String),
    #[error("Safety violation: PAPER_TRADING_ONLY must be true in Phase H2")]
    LiveTradingProhibited,
}

#[derive(Clone)]
pub struct AppConfig {
    pub host: String,
    pub port: u16,
    pub database_url: String,
    pub redis_url: String,
    pub python_intel_url: String,
    pub market_lab_url: String,
    pub api_key: String,
    pub paper_trading_only: bool,
    pub frontend_dir: String,
}

impl fmt::Debug for AppConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AppConfig")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("database_url", &"[REDACTED]")
            .field("redis_url", &self.redis_url)
            .field("python_intel_url", &self.python_intel_url)
            .field("market_lab_url", &self.market_lab_url)
            .field("api_key", &"[REDACTED]")
            .field("paper_trading_only", &self.paper_trading_only)
            .field("frontend_dir", &self.frontend_dir)
            .finish()
    }
}

impl AppConfig {
    pub fn from_env() -> Result<Self, ConfigError> {
        Self::from_lookup(|key| env::var(key).ok())
    }

    pub fn from_map(vars: &HashMap<String, String>) -> Result<Self, ConfigError> {
        Self::from_lookup(|key| vars.get(key).cloned())
    }

    fn from_lookup<F>(lookup: F) -> Result<Self, ConfigError>
    where
        F: Fn(&str) -> Option<String>,
    {
        let host = lookup("HOST").unwrap_or_else(|| "127.0.0.1".to_string());
        let port_raw = lookup("PORT").unwrap_or_else(|| "8080".to_string());
        let port: u16 = port_raw
            .parse()
            .map_err(|_| ConfigError::InvalidValue("PORT", port_raw))?;

        let database_url = require_non_empty(&lookup, "DATABASE_URL")?;
        let redis_url = require_non_empty(&lookup, "REDIS_URL")?;
        let python_intel_url =
            lookup("PYTHON_INTEL_URL").unwrap_or_else(|| "http://127.0.0.1:8100".to_string());
        let market_lab_url =
            lookup("MARKET_LAB_URL").unwrap_or_else(|| "http://127.0.0.1:8810".to_string());
        let api_key = require_non_empty(&lookup, "STRATYN_API_KEY")?;
        let frontend_dir = lookup("FRONTEND_DIR").unwrap_or_else(|| "frontend".to_string());

        let paper_raw = lookup("PAPER_TRADING_ONLY").unwrap_or_else(|| "true".to_string());
        let paper_trading_only = match paper_raw.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => true,
            "false" | "0" | "no" => return Err(ConfigError::LiveTradingProhibited),
            other => {
                return Err(ConfigError::InvalidValue(
                    "PAPER_TRADING_ONLY",
                    other.to_string(),
                ))
            }
        };

        Ok(Self {
            host,
            port,
            database_url,
            redis_url,
            python_intel_url,
            market_lab_url,
            api_key,
            paper_trading_only,
            frontend_dir,
        })
    }
}

fn require_non_empty<F>(lookup: &F, name: &'static str) -> Result<String, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    let val = lookup(name).ok_or(ConfigError::MissingVar(name))?;
    let trimmed = val.trim().to_string();
    if trimmed.is_empty() {
        return Err(ConfigError::MissingVar(name));
    }
    Ok(trimmed)
}
