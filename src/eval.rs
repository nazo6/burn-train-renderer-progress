use std::collections::HashMap;

use burn_train::{
    metric::MetricId,
    renderer::{
        EvaluationName, EvaluationProgress, MetricState, MetricsRendererEvaluation, ProgressType,
    },
};
use indicatif::ProgressBar;

use crate::{ProgressBarRenderer, config::get_bar};

pub(super) struct EvaluationState {
    eval_metrics: HashMap<MetricId, String>,
    name: String,
    // progress bars
    eval_bar: ProgressBar,
}

impl ProgressBarRenderer {
    fn init_eval_state(&mut self) {
        if self.eval_state.is_none() {
            let state = EvaluationState {
                name: String::new(),
                eval_metrics: HashMap::new(),
                eval_bar: get_bar(self.config.bar_styles.eval.clone()),
            };
            self.eval_state = Some(state);
        }
    }
}

impl MetricsRendererEvaluation for ProgressBarRenderer {
    fn update_test(&mut self, name: EvaluationName, state: MetricState) {
        self.init_eval_state();
        let es = self.eval_state.as_mut().unwrap();
        es.name = name.to_string();

        match state {
            MetricState::Generic(entry) => {
                es.eval_metrics
                    .insert(entry.metric_id, entry.serialized_entry.formatted.clone());
            }
            MetricState::Numeric(entry, _) => {
                es.eval_metrics
                    .insert(entry.metric_id, entry.serialized_entry.formatted.clone());
            }
        }
    }

    fn render_test(&mut self, item: EvaluationProgress, _progress_indicators: Vec<ProgressType>) {
        self.init_eval_state();
        let es = self.eval_state.as_ref().unwrap();

        es.eval_bar.set_length(item.progress.items_total as u64);
        es.eval_bar
            .set_position(item.progress.items_processed as u64);
        self.update_message(&es.eval_bar, "", &es.eval_metrics);
    }

    fn on_test_end(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        // if let Some((_, bar)) = &mut self.test_bar {
        //     bar.finish();
        // }
        Ok(())
    }
}
