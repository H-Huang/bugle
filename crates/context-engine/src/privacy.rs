use shared_types::{ActiveWindowInfo, PrivacyConfig};

const SENSITIVE_CHILD_PROCESSES: &[&str] = &[
    "sudo",
    "su",
    "passwd",
    "ssh",
    "ssh-add",
    "ssh-keygen",
    "gpg",
    "gpg-agent",
    "op",
    "vault",
    "aws-vault",
    "kinit",
    "security",
];

pub struct PrivacyGuard;

impl PrivacyGuard {
    /// Returns `Some(reason)` if capturing this window violates the privacy configuration.
    pub fn check(window: &ActiveWindowInfo, config: &PrivacyConfig) -> Option<String> {
        let app_lower = window.app_name.to_lowercase();
        let bundle_lower = window
            .bundle_id
            .as_deref()
            .unwrap_or("")
            .to_lowercase();
        let title_lower = window.window_title.to_lowercase();
        let url_lower = window
            .url
            .as_deref()
            .unwrap_or("")
            .to_lowercase();

        for blocked_app in &config.blocked_apps {
            let needle = blocked_app.trim().to_lowercase();
            if !needle.is_empty()
                && (app_lower.contains(&needle) || bundle_lower.contains(&needle))
            {
                return Some(format!("Blocked application: {}", blocked_app));
            }
        }

        if let Some(child) = window.active_child_process.as_deref() {
            let proc_lower = child.trim().to_lowercase();
            if SENSITIVE_CHILD_PROCESSES.contains(&proc_lower.as_str()) {
                return Some(format!("Sensitive terminal command: {}", child.trim()));
            }
        }

        if config.pause_on_incognito
            && (window.is_private
                || title_lower.contains("incognito")
                || title_lower.contains("inprivate")
                || title_lower.contains("private browsing")
                || title_lower.contains("— private")
                || title_lower.contains("private —")
                || title_lower.contains("- private")
                || title_lower.contains("(private)")
                || url_lower.starts_with("about:privatebrowsing"))
        {
            return Some("Private / Incognito browsing window".to_string());
        }

        for pattern in &config.blocked_url_patterns {
            let needle = pattern.trim().to_lowercase();
            if !needle.is_empty()
                && (url_lower.contains(&needle) || title_lower.contains(&needle))
            {
                return Some(format!("Blocked URL/title pattern: {}", pattern));
            }
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_password_manager_app() {
        let win = ActiveWindowInfo {
            app_name: "1Password 8".to_string(),
            window_title: "Vault".to_string(),
            ..Default::default()
        };
        let reason = PrivacyGuard::check(&win, &PrivacyConfig::default());
        assert!(reason.is_some());
    }

    #[test]
    fn blocks_incognito_when_enabled() {
        let win = ActiveWindowInfo {
            app_name: "Google Chrome".to_string(),
            window_title: "New Tab - Incognito".to_string(),
            ..Default::default()
        };
        assert!(PrivacyGuard::check(&win, &PrivacyConfig::default()).is_some());
    }

    #[test]
    fn allows_normal_dev_window() {
        let win = ActiveWindowInfo {
            app_name: "Visual Studio Code".to_string(),
            window_title: "App.tsx — computer-hud".to_string(),
            url: None,
            ..Default::default()
        };
        assert!(PrivacyGuard::check(&win, &PrivacyConfig::default()).is_none());
    }

    #[test]
    fn blocks_by_bundle_id_and_safari_brave_firefox_private() {
        let by_bundle = ActiveWindowInfo {
            app_name: "Helper".to_string(),
            bundle_id: Some("com.1password.1password".to_string()),
            ..Default::default()
        };
        assert!(PrivacyGuard::check(&by_bundle, &PrivacyConfig::default()).is_some());

        let safari_private = ActiveWindowInfo {
            app_name: "Safari".to_string(),
            window_title: "Start Page — Private".to_string(),
            ..Default::default()
        };
        assert!(PrivacyGuard::check(&safari_private, &PrivacyConfig::default()).is_some());

        let firefox_private = ActiveWindowInfo {
            app_name: "Firefox".to_string(),
            window_title: "Firefox".to_string(),
            url: Some("about:privatebrowsing".to_string()),
            ..Default::default()
        };
        assert!(PrivacyGuard::check(&firefox_private, &PrivacyConfig::default()).is_some());
    }

    #[test]
    fn blocks_browser_is_private_flag_and_sensitive_terminal_child_processes() {
        let chrome_incognito_no_title_hint = ActiveWindowInfo {
            app_name: "Google Chrome".to_string(),
            window_title: "Example Docs".to_string(),
            url: Some("https://example.com".to_string()),
            is_private: true,
            ..Default::default()
        };
        assert!(
            PrivacyGuard::check(&chrome_incognito_no_title_hint, &PrivacyConfig::default())
                .is_some()
        );

        let sudo_terminal = ActiveWindowInfo {
            app_name: "Terminal".to_string(),
            window_title: "zsh".to_string(),
            active_child_process: Some("sudo".to_string()),
            ..Default::default()
        };
        assert!(PrivacyGuard::check(&sudo_terminal, &PrivacyConfig::default()).is_some());

        let normal_terminal = ActiveWindowInfo {
            app_name: "Terminal".to_string(),
            window_title: "zsh".to_string(),
            active_child_process: Some("cargo".to_string()),
            ..Default::default()
        };
        assert!(PrivacyGuard::check(&normal_terminal, &PrivacyConfig::default()).is_none());

        let expanded_app = ActiveWindowInfo {
            app_name: "SecurityAgent".to_string(),
            ..Default::default()
        };
        assert!(PrivacyGuard::check(&expanded_app, &PrivacyConfig::default()).is_some());

        let banking_url = ActiveWindowInfo {
            app_name: "Google Chrome".to_string(),
            url: Some("https://online.chase.com/dashboard".to_string()),
            ..Default::default()
        };
        assert!(PrivacyGuard::check(&banking_url, &PrivacyConfig::default()).is_some());
    }
}
