use std::collections::HashMap;

use burn_train::LearnerSummary;
use burn_train::metric::MetricId;
use burn_train::renderer::{MetricState, MetricsRendererTraining, ProgressType, TrainingProgress};
use indicatif::{MultiProgress, ProgressBar};

use crate::ProgressBarRenderer;
use crate::config::get_bar;

pub(super) struct TrainState {
    train_metrics: HashMap<MetricId, String>,
    valid_metrics: HashMap<MetricId, String>,
    // progress bars
    multi: MultiProgress,
    global_bar: ProgressBar,
    train_bar: ProgressBar,
    valid_bar: ProgressBar,
}

impl TrainState {
    fn reset_bars(&mut self) {
        let elapsed = self.global_bar.elapsed();
        self.global_bar = self
            .multi
            .add(get_bar(self.global_bar.style()).with_elapsed(elapsed));
        self.train_bar = self.multi.add(get_bar(self.train_bar.style()));
        self.valid_bar = self.multi.add(get_bar(self.valid_bar.style()));
    }
}

impl ProgressBarRenderer {
    fn init_train_state(&mut self) {
        if self.train_state.is_none() {
            let multi = MultiProgress::new();

            let global_bar = multi.add(get_bar(self.config.bar_styles.train_global.clone()));
            let train_bar = multi.add(get_bar(self.config.bar_styles.train_train.clone()));
            let valid_bar = multi.add(get_bar(self.config.bar_styles.train_valid.clone()));

            let state = TrainState {
                train_metrics: HashMap::new(),
                valid_metrics: HashMap::new(),
                multi,
                global_bar,
                train_bar,
                valid_bar,
            };
            self.train_state = Some(state);
        }
    }
}

impl MetricsRendererTraining for ProgressBarRenderer {
    fn update_train(&mut self, state: MetricState) {
        self.init_train_state();
        let ts = self.train_state.as_mut().unwrap();
        match state {
            MetricState::Generic(entry) => {
                ts.train_metrics
                    .insert(entry.metric_id, entry.serialized_entry.formatted.clone());
            }
            MetricState::Numeric(entry, _) => {
                ts.train_metrics
                    .insert(entry.metric_id, entry.serialized_entry.formatted.clone());
            }
        }
    }

    fn update_valid(&mut self, state: MetricState) {
        self.init_train_state();
        let ts = self.train_state.as_mut().unwrap();
        match state {
            MetricState::Generic(entry) => {
                ts.valid_metrics
                    .insert(entry.metric_id, entry.serialized_entry.formatted.clone());
            }
            MetricState::Numeric(entry, _) => {
                ts.valid_metrics
                    .insert(entry.metric_id, entry.serialized_entry.formatted.clone());
            }
        }
    }

    fn render_train(&mut self, item: TrainingProgress, _progress_indicators: Vec<ProgressType>) {
        self.init_train_state();

        if self.config.reset_on_global_progress {
            let ts = self.train_state.as_mut().unwrap();
            if ts.global_bar.position() != item.global_progress.items_processed as u64 {
                ts.reset_bars();
            }
        }

        let ts = self.train_state.as_ref().unwrap();

        ts.global_bar
            .set_length(item.global_progress.items_total as u64);
        ts.global_bar
            .set_position(item.global_progress.items_processed as u64);

        if let Some(progress) = item.progress {
            ts.train_bar.set_length(progress.items_total as u64);
            ts.train_bar.set_position(progress.items_processed as u64);
        }
        self.update_message(&ts.train_bar, "Train", &ts.train_metrics);
    }

    fn render_valid(&mut self, item: TrainingProgress, _progress_indicators: Vec<ProgressType>) {
        self.init_train_state();

        if self.config.reset_on_global_progress {
            let ts = self.train_state.as_mut().unwrap();
            if ts.global_bar.position() != item.global_progress.items_processed as u64 {
                ts.reset_bars();
            }
        }

        let ts = self.train_state.as_ref().unwrap();

        ts.global_bar
            .set_length(item.global_progress.items_total as u64);
        ts.global_bar
            .set_position(item.global_progress.items_processed as u64);

        if let Some(progress) = item.progress {
            ts.valid_bar.set_length(progress.items_total as u64);
            ts.valid_bar.set_position(progress.items_processed as u64);

            self.update_message(&ts.valid_bar, "Valid", &ts.valid_metrics);
        }
    }

    fn on_train_end(
        &mut self,
        summary: Option<LearnerSummary>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if let Some(ts) = &mut self.train_state {
            ts.train_bar.finish();
            ts.valid_bar.finish();
            if let Some(summary) = summary {
                ts.multi.println(format!("{summary}")).ok();
            }
        }
        Ok(())
    }
}
