use std::sync::Arc;

use crate::clients::python_intel::PythonIntelClient;
use crate::config::AppConfig;

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<AppConfig>,
    pub intel_client: PythonIntelClient,
}

impl AppState {
    pub fn new(config: AppConfig) -> Self {
        let intel_client = PythonIntelClient::new(config.python_intel_url.clone(), 5000, 3, 15);
        Self {
            config: Arc::new(config),
            intel_client,
        }
    }
}
