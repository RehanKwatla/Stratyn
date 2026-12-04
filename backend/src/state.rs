use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::clients::python_intel::PythonIntelClient;
use crate::config::AppConfig;

pub const SESSION_TTL: Duration = Duration::from_secs(8 * 3600);

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<AppConfig>,
    pub intel_client: PythonIntelClient,
    pub sessions: Arc<Mutex<HashMap<String, Instant>>>,
}

impl AppState {
    pub fn new(config: AppConfig) -> Self {
        let intel_client = PythonIntelClient::new(config.python_intel_url.clone(), 5000, 3, 15);
        Self {
            config: Arc::new(config),
            intel_client,
            sessions: Arc::new(Mutex::new(HashMap::new())),
        }
    }
}
