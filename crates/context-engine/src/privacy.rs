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

use std::borrow::Cow;

/// Lowercases ASCII strings into a caller-provided stack buffer with zero heap allocation,
/// falling back to `Cow::Owned` only for strings exceeding `N` bytes or containing non-ASCII.
#[inline]
fn to_lowercase_into<'a, const N: usize>(s: &'a str, buf: &'a mut [u8; N]) -> Cow<'a, str> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return Cow::Borrowed("");
    }
    let mut has_upper = false;
    for &b in bytes {
        if b >= 0x80 {
            return Cow::Owned(s.to_lowercase());
        }
        if b.is_ascii_uppercase() {
            has_upper = true;
        }
    }
    if !has_upper {
        return Cow::Borrowed(s);
    }
    if bytes.len() <= N {
        for (dst, &src) in buf[..bytes.len()].iter_mut().zip(bytes) {
            *dst = src.to_ascii_lowercase();
        }
        let lowered = std::str::from_utf8(&buf[..bytes.len()]).unwrap_or(s);
        return Cow::Borrowed(lowered);
    }
    Cow::Owned(s.to_ascii_lowercase())
}

#[inline]
pub(crate) fn contains_ignore_ascii_case(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    let mut h_buf = [0u8; 256];
    let mut n_buf = [0u8; 64];
    let h = to_lowercase_into(haystack, &mut h_buf);
    let n = to_lowercase_into(needle, &mut n_buf);
    h.contains(n.as_ref())
}

pub struct PrivacyGuard;

impl PrivacyGuard {
    /// Returns `Some(reason)` if capturing this window violates the privacy configuration.
    pub fn check(window: &ActiveWindowInfo, config: &PrivacyConfig) -> Option<String> {
        let mut app_buf = [0u8; 128];
        let mut bundle_buf = [0u8; 128];
        let app_lower = to_lowercase_into(&window.app_name, &mut app_buf);
        let bundle_lower = match window.bundle_id.as_deref() {
            Some(b) if !b.is_empty() => to_lowercase_into(b, &mut bundle_buf),
            _ => Cow::Borrowed(""),
        };

        let mut needle_buf = [0u8; 64];
        for blocked_app in &config.blocked_apps {
            let trimmed = blocked_app.trim();
            if trimmed.is_empty() {
                continue;
            }
            let needle = to_lowercase_into(trimmed, &mut needle_buf);
            let n = needle.as_ref();
            if (!app_lower.is_empty() && app_lower.contains(n))
                || (!bundle_lower.is_empty() && bundle_lower.contains(n))
            {
                return Some(format!("Blocked application: {}", blocked_app));
            }
        }

        if let Some(child) = window.active_child_process.as_deref() {
            let trimmed = child.trim();
            if SENSITIVE_CHILD_PROCESSES
                .iter()
                .any(|p| p.eq_ignore_ascii_case(trimmed))
            {
                return Some(format!("Sensitive terminal command: {}", trimmed));
            }
        }

        if config.pause_on_incognito && window.is_private {
            return Some("Private / Incognito browsing window".to_string());
        }

        let mut title_buf = [0u8; 256];
        let mut url_buf = [0u8; 256];
        let title_lower = to_lowercase_into(&window.window_title, &mut title_buf);
        let url_lower = match window.url.as_deref() {
            Some(u) if !u.is_empty() => to_lowercase_into(u, &mut url_buf),
            _ => Cow::Borrowed(""),
        };

        if config.pause_on_incognito
            && ((!title_lower.is_empty()
                && (title_lower.contains("incognito")
                    || title_lower.contains("inprivate")
                    || title_lower.contains("private browsing")
                    || title_lower.contains("— private")
                    || title_lower.contains("private —")
                    || title_lower.contains("- private")
                    || title_lower.contains("(private)")))
                || (!url_lower.is_empty() && url_lower.starts_with("about:privatebrowsing")))
        {
            return Some("Private / Incognito browsing window".to_string());
        }

        for pattern in &config.blocked_url_patterns {
            let trimmed = pattern.trim();
            if trimmed.is_empty() {
                continue;
            }
            let needle = to_lowercase_into(trimmed, &mut needle_buf);
            let n = needle.as_ref();
            if (!url_lower.is_empty() && url_lower.contains(n))
                || (!title_lower.is_empty() && title_lower.contains(n))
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

    #[test]
    fn handles_non_ascii_and_overlong_fields_case_insensitively() {
        let mut cfg = PrivacyConfig::default();
        cfg.blocked_apps.push("ÜberVault".to_string());
        cfg.blocked_url_patterns.push("Geheimnis".to_string());

        let non_ascii_app = ActiveWindowInfo {
            app_name: "übervault Pro".to_string(),
            ..Default::default()
        };
        assert!(PrivacyGuard::check(&non_ascii_app, &cfg).is_some());

        // Title longer than the 256-byte stack buffer exercises the heap fallback path.
        let long_title = format!("{} GEHEIMNIS — Private", "x".repeat(320));
        let overlong = ActiveWindowInfo {
            app_name: "Google Chrome".to_string(),
            window_title: long_title,
            url: Some(format!("https://example.com/{}/secret", "a".repeat(300))),
            ..Default::default()
        };
        assert!(PrivacyGuard::check(&overlong, &cfg).is_some());
    }
}
