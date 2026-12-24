use directories::ProjectDirs;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use voicetrans_core::overlay::{LineOrder, OverlayMode, SavedOverlayPosition};
use voicetrans_core::translate::SourceMode;

/// Background opacity of the float sub: from fully see-through to nearly solid.
pub const BG_OPACITY_MIN: f32 = 0.0;
pub const BG_OPACITY_MAX: f32 = 0.95;

fn default_true() -> bool {
    true
}

/// Saved settings. Unknown fields (such as `target_lang` from before translation went offline, always into
/// Vietnamese) are ignored, so an older file still loads.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub mode: OverlayMode,
    pub line_order: LineOrder,
    pub is_locked: bool,
    pub text_size: f32,
    pub bg_opacity: f32,
    /// Language of the speech; Chinese unless the user picked otherwise.
    #[serde(default)]
    pub source_mode: SourceMode,
    pub overlay_position: Option<SavedOverlayPosition>,
    #[serde(default = "default_true")]
    pub minimize_to_tray_on_close: bool,
    /// Remove low-frequency hum before speech recognition, and background noise from what the VAD hears.
    #[serde(default = "default_true")]
    pub noise_suppression: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            mode: OverlayMode::Bilingual,
            line_order: LineOrder::SourceTop,
            is_locked: false,
            text_size: 24.0,
            bg_opacity: 0.55,
            source_mode: SourceMode::default(),
            overlay_position: None,
            minimize_to_tray_on_close: true,
            noise_suppression: true,
        }
    }
}

impl AppConfig {
    pub fn config_path() -> Option<PathBuf> {
        if cfg!(test) {
            return None; // tests must not touch the user's settings
        }
        ProjectDirs::from("io.github", "thanhngochoang", "VoiceTrans")
            .map(|dirs| dirs.config_dir().join("config.json"))
    }

    pub fn load() -> Self {
        let Some(path) = Self::config_path() else {
            return Self::default();
        };
        fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str::<Self>(&s).ok())
            .map(Self::sanitized)
            .unwrap_or_default()
    }

    /// Brings values from a hand-edited or damaged file back into range.
    fn sanitized(mut self) -> Self {
        self.bg_opacity = if self.bg_opacity.is_finite() {
            self.bg_opacity.clamp(BG_OPACITY_MIN, BG_OPACITY_MAX)
        } else {
            Self::default().bg_opacity
        };
        self
    }

    pub fn save(&self) {
        let Some(path) = Self::config_path() else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = fs::write(path, json);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voicetrans_core::translate::{SourceLang, SourceMode};

    #[test]
    fn old_config_loads_with_zh_default() {
        // A config written before offline translation: has target_lang, no source_mode.
        let old = r#"{
            "mode": "Bilingual",
            "line_order": "SourceTop",
            "is_locked": false,
            "text_size": 24.0,
            "bg_opacity": 0.55,
            "target_lang": "ja",
            "overlay_position": null,
            "minimize_to_tray_on_close": true
        }"#;
        let cfg: AppConfig = serde_json::from_str(old).expect("old config must still load");
        assert_eq!(cfg.source_mode, SourceMode::Zh);
        assert_eq!(cfg.text_size, 24.0);
        assert!(cfg.noise_suppression, "on unless the user turned it off");
        assert!(!serde_json::to_string(&cfg).unwrap().contains("target_lang"));
    }

    #[test]
    fn bg_opacity_goes_from_fully_hidden_to_95_percent() {
        let load = |v: f32| AppConfig { bg_opacity: v, ..AppConfig::default() }.sanitized().bg_opacity;
        assert_eq!(load(0.0), 0.0, "0 % must survive a restart");
        assert_eq!(load(0.05), 0.05);
        assert_eq!(load(0.95), 0.95);
        assert_eq!(load(-1.0), 0.0);
        assert_eq!(load(3.0), 0.95);
        assert_eq!(load(f32::NAN), AppConfig::default().bg_opacity);
    }

    #[test]
    fn source_mode_round_trips() {
        let cfg = AppConfig {
            source_mode: SourceMode::En,
            ..AppConfig::default()
        };
        let back: AppConfig = serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(back.source_mode, SourceMode::En);
        assert_eq!(AppConfig::default().source_mode, SourceMode::Zh);
    }

    #[test]
    fn noise_suppression_round_trips() {
        let cfg = AppConfig { noise_suppression: false, ..AppConfig::default() };
        let back: AppConfig = serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
        assert!(!back.noise_suppression);
        assert!(AppConfig::default().noise_suppression);
    }

    #[test]
    fn source_mode_fixed_maps() {
        assert_eq!(SourceMode::Auto.fixed(), None);
        assert_eq!(SourceMode::En.fixed(), Some(SourceLang::En));
        assert_eq!(SourceMode::Zh.fixed(), Some(SourceLang::Zh));
        assert_eq!(SourceMode::default(), SourceMode::Zh);
    }
}
