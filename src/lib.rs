use burn_train::{
    metric::{MetricDefinition, MetricId},
    renderer::MetricsRenderer,
};
use indicatif::ProgressBar;
use std::collections::HashMap;

use crate::{config::Config, eval::EvaluationState, train::TrainState};

mod config;
mod eval;
mod train;

/// A metrics renderer that uses progress bars.
pub struct ProgressBarRenderer {
    metrics_definitions: HashMap<MetricId, MetricDefinition>,
    train_state: Option<TrainState>,
    eval_state: Option<EvaluationState>,
    config: Config,
}

impl Default for ProgressBarRenderer {
    fn default() -> Self {
        Self::new(Config::default())
    }
}

impl ProgressBarRenderer {
    /// Create a new progress bar renderer.
    pub fn new(config: Config) -> Self {
        Self {
            metrics_definitions: HashMap::new(),
            train_state: None,
            eval_state: None,
            config,
        }
    }

    fn update_message(&self, bar: &ProgressBar, label: &str, metrics: &HashMap<MetricId, String>) {
        let mut message = format!("{label} ");
        for (id, value) in metrics {
            if let Some(def) = self.metrics_definitions.get(id) {
                message.push_str(&format!("{}: {} ", def.name, value));
            }
        }
        bar.set_message(message);
    }
}

impl MetricsRenderer for ProgressBarRenderer {
    fn manual_close(&mut self) {
        // Indicatif doesn't really need manual close like TUI
    }

    fn register_metric(&mut self, definition: MetricDefinition) {
        self.metrics_definitions
            .insert(definition.metric_id.clone(), definition);
    }
}
