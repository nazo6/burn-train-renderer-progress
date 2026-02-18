use indicatif::{ProgressBar, ProgressFinish, ProgressStyle, style::TemplateError};

#[derive(Clone)]
pub struct BarStyles {
    pub train_global: ProgressStyle,
    pub train_train: ProgressStyle,
    pub train_valid: ProgressStyle,
    pub eval: ProgressStyle,
}

impl Default for BarStyles {
    fn default() -> Self {
        Self {
            train_global: ProgressStyle::with_template("[{elapsed_precise}] {pos}/{len} {msg}")
                .unwrap(),
            train_train: get_style(4, "Train ", false, Some("40.cyan/blue")).unwrap(),
            train_valid: get_style(4, "Valid ", false, Some("40.red/red")).unwrap(),
            eval: get_style(4, "", true, Some("40.cyan/blue")).unwrap(),
        }
    }
}
impl core::fmt::Debug for BarStyles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BarStyles").finish()
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub reset_on_global_progress: bool,
    pub bar_styles: BarStyles,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            reset_on_global_progress: true,
            bar_styles: BarStyles::default(),
        }
    }
}

fn get_style(
    indent: usize,
    prefix: &str,
    time: bool,
    bar: Option<&str>,
) -> Result<ProgressStyle, TemplateError> {
    let indent_part = " ".repeat(indent);
    let time_part = if time { "[{elapsed_precise}] " } else { "" };
    let bar_part = match bar {
        Some(style) => format!("{{bar:{style}}} "),
        None => "".to_string(),
    };

    let template = format!(
        "{}{}{}{}{{pos:>7}}/{{len:7}} {{msg}}",
        indent_part, prefix, time_part, bar_part
    );

    Ok(ProgressStyle::with_template(&template)?.progress_chars("#>-"))
}

pub(crate) fn get_bar(style: ProgressStyle) -> ProgressBar {
    ProgressBar::new(0)
        .with_style(style)
        .with_finish(ProgressFinish::Abandon)
}
