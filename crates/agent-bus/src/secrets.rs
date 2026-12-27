use anyhow::{anyhow, Context, Result};
use shared_types::{ProviderKind, SecretKeyStatus};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, RwLock};

const KEYRING_SERVICE: &str = "computer-hud";
const KNOWN_PROVIDERS: &[&str] = &[
    "openai",
    "anthropic",
    "gemini",
    "deepgram",
    "openai_compatible",
];

enum SecretCacheState {
    Unloaded,
    Loaded(HashMap<String, String>),
    Corrupt,
}

static MEMORY_CACHE: OnceLock<RwLock<SecretCacheState>> = OnceLock::new();
static MIGRATION_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn cache_lock() -> &'static RwLock<SecretCacheState> {
    MEMORY_CACHE.get_or_init(|| RwLock::new(SecretCacheState::Unloaded))
}

fn migration_lock() -> &'static Mutex<()> {
    MIGRATION_LOCK.get_or_init(|| Mutex::new(()))
}

#[derive(Clone, Default)]
pub struct SecretStore;

impl SecretStore {
    pub fn set_key(&self, name: &str, value: &str) -> Result<()> {
        let trimmed = value.trim();
        let path = self.secrets_path()?;

        // Ensure one-time legacy Keychain migration runs outside `cache_lock().write()`
        // so slow OS Keychain prompts never stall concurrent readers.
        let needs_migration = {
            let guard = cache_lock()
                .read()
                .map_err(|_| anyhow!("secrets cache lock poisoned"))?;
            !matches!(&*guard, SecretCacheState::Loaded(_)) && !path.exists()
        };
        if needs_migration {
            let _mig = migration_lock()
                .lock()
                .map_err(|_| anyhow!("secrets migration lock poisoned"))?;
            if !path.exists() {
                let migrated = migrate_legacy_keyring(&path);
                if let Ok(mut guard) = cache_lock().write() {
                    if !matches!(&*guard, SecretCacheState::Loaded(_)) {
                        *guard = SecretCacheState::Loaded(migrated);
                    }
                }
            }
        }

        // Hold the write lock across read-modify-write so concurrent updates cannot clobber each other.
        let mut guard = cache_lock()
            .write()
            .map_err(|_| anyhow!("secrets cache lock poisoned"))?;
        let mut map = match &*guard {
            SecretCacheState::Loaded(cached) => cached.clone(),
            SecretCacheState::Unloaded | SecretCacheState::Corrupt => {
                if path.exists() {
                    // Do NOT silently overwrite a corrupt secrets.json with an empty map.
                    read_secrets_file(&path).with_context(|| {
                        format!("failed to parse existing secrets file {}", path.display())
                    })?
                } else {
                    HashMap::new()
                }
            }
        };

        if trimmed.is_empty() {
            map.remove(name);
        } else {
            map.insert(name.to_string(), trimmed.to_string());
        }
        write_secrets_file(&path, &map)?;
        *guard = SecretCacheState::Loaded(map);
        Ok(())
    }

    pub fn get_key(&self, name: &str) -> Option<String> {
        if let Ok(path) = self.secrets_path() {
            if let Some(val) = self.get_cached_key(&path, name) {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }

        // Convenient environment variable fallback
        let env_var = match name {
            "openai" => "OPENAI_API_KEY",
            "anthropic" => "ANTHROPIC_API_KEY",
            "gemini" => "GEMINI_API_KEY",
            "deepgram" => "DEEPGRAM_API_KEY",
            "openai_compatible" => "OPENAI_COMPATIBLE_API_KEY",
            _ => return None,
        };
        std::env::var(env_var)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    }

    pub fn get_for_provider(&self, provider: &ProviderKind) -> Option<String> {
        match provider {
            ProviderKind::OpenAi => self.get_key("openai"),
            ProviderKind::Anthropic => self.get_key("anthropic"),
            ProviderKind::Gemini => self.get_key("gemini"),
            ProviderKind::Ollama | ProviderKind::Embedded => None,
            ProviderKind::OpenAiCompatible => self.get_key("openai_compatible"),
        }
    }

    pub fn status(&self) -> SecretKeyStatus {
        SecretKeyStatus {
            openai: self.get_key("openai").is_some(),
            anthropic: self.get_key("anthropic").is_some(),
            gemini: self.get_key("gemini").is_some(),
            deepgram: self.get_key("deepgram").is_some(),
            openai_compatible: self.get_key("openai_compatible").is_some(),
        }
    }

    fn secrets_path(&self) -> Result<PathBuf> {
        let dir = dirs::config_dir()
            .ok_or_else(|| anyhow!("unable to determine user config directory for secrets"))?;
        Ok(dir.join(shared_types::brand::APP_SLUG).join("secrets.json"))
    }

    /// Reads a single key from the in-memory cache without cloning the whole map.
    /// If `secrets.json` does not exist yet, performs a single one-time migration from
    /// legacy OS Keychain entries and writes `secrets.json` so Keychain is never prompted again.
    fn get_cached_key(&self, path: &Path, name: &str) -> Option<String> {
        if let Ok(guard) = cache_lock().read() {
            match &*guard {
                SecretCacheState::Loaded(cached) => return cached.get(name).cloned(),
                SecretCacheState::Corrupt => return None,
                SecretCacheState::Unloaded => {}
            }
        }

        // Perform slow file read or legacy Keychain migration outside `cache_lock().write()`.
        let _mig = migration_lock().lock().ok()?;
        if let Ok(guard) = cache_lock().read() {
            match &*guard {
                SecretCacheState::Loaded(cached) => return cached.get(name).cloned(),
                SecretCacheState::Corrupt => return None,
                SecretCacheState::Unloaded => {}
            }
        }

        let loaded = if path.exists() {
            match read_secrets_file(path) {
                Ok(m) => Ok(m),
                Err(err) => {
                    tracing::error!(
                        %err,
                        path = %path.display(),
                        "failed to parse secrets.json; leaving file untouched"
                    );
                    Err(())
                }
            }
        } else {
            Ok(migrate_legacy_keyring(path))
        };

        let Ok(mut guard) = cache_lock().write() else {
            return None;
        };
        match &*guard {
            SecretCacheState::Loaded(cached) => return cached.get(name).cloned(),
            SecretCacheState::Corrupt => return None,
            SecretCacheState::Unloaded => {}
        }

        match loaded {
            Ok(map) => {
                let val = map.get(name).cloned();
                *guard = SecretCacheState::Loaded(map);
                val
            }
            Err(()) => {
                *guard = SecretCacheState::Corrupt;
                None
            }
        }
    }
}

fn migrate_legacy_keyring(path: &Path) -> HashMap<String, String> {
    let mut migrated = HashMap::new();
    for &name in KNOWN_PROVIDERS {
        if let Ok(entry) = keyring::Entry::new(KEYRING_SERVICE, name) {
            if let Ok(val) = entry.get_password() {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    migrated.insert(name.to_string(), trimmed.to_string());
                }
            }
        }
    }
    // Persist secrets.json (even if empty) so Keychain is never queried again.
    let _ = write_secrets_file(path, &migrated);
    migrated
}

fn read_secrets_file(path: &Path) -> Result<HashMap<String, String>> {
    let data = std::fs::read_to_string(path)?;
    let parsed = serde_json::from_str::<HashMap<String, String>>(&data)?;
    Ok(parsed)
}

/// Atomically writes `bytes` to `path` via a sibling temp file created with `0600` permissions.
fn write_private_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| anyhow!("invalid private file path: {}", path.display()))?;
    std::fs::create_dir_all(parent)?;
    let tmp_name = format!(
        ".{}.tmp-{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("secret"),
        uuid::Uuid::new_v4()
    );
    let tmp_path = parent.join(tmp_name);

    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }

    let write_res = (|| -> Result<()> {
        let mut file = opts.open(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600))?;
        }
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_res
}

fn write_secrets_file(path: &Path, map: &HashMap<String, String>) -> Result<()> {
    let json = serde_json::to_string_pretty(map)?;
    write_private_file(path, json.as_bytes())
}

pub fn generate_random_hex_token() -> String {
    let mut bytes = [0u8; 32];
    rand::fill(&mut bytes);
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn mcp_token_path() -> Result<PathBuf> {
    let dir = dirs::config_dir()
        .ok_or_else(|| anyhow!("unable to determine user config directory for mcp-token"))?
        .join(shared_types::brand::APP_SLUG);
    std::fs::create_dir_all(&dir)?;
    Ok(dir.join("mcp-token"))
}

pub(crate) fn rotate_mcp_token_at(token_path: &Path) -> Result<String> {
    let token = generate_random_hex_token();
    write_private_file(token_path, token.as_bytes())?;
    Ok(token)
}

pub fn load_or_create_mcp_token() -> Result<(String, PathBuf)> {
    let token_path = mcp_token_path()?;
    if let Ok(existing) = std::fs::read_to_string(&token_path) {
        let trimmed = existing.trim().to_string();
        if trimmed.len() >= 16 {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if let Ok(meta) = std::fs::metadata(&token_path) {
                    if (meta.permissions().mode() & 0o777) != 0o600 {
                        let _ = std::fs::set_permissions(
                            &token_path,
                            std::fs::Permissions::from_mode(0o600),
                        );
                    }
                }
            }
            return Ok((trimmed, token_path));
        }
    }
    let token = rotate_mcp_token_at(&token_path)?;
    Ok((token, token_path))
}

/// Generates a fresh 256-bit MCP bearer token and atomically replaces the on-disk
/// `mcp-token` file with `0o600` permissions. Connected `computer-hud-mcp` stdio bridges
/// automatically reload the file on the next 401 response without restarting.
pub fn rotate_mcp_token() -> Result<(String, PathBuf)> {
    let token_path = mcp_token_path()?;
    let token = rotate_mcp_token_at(&token_path)?;
    Ok((token, token_path))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_and_reads_secrets_file_with_0600_perms() {
        let tmp = std::env::temp_dir().join(format!(
            "computer-hud-secrets-test-{}.json",
            uuid::Uuid::new_v4()
        ));
        let mut map = HashMap::new();
        map.insert("openai".to_string(), "sk-test-123".to_string());
        write_secrets_file(&tmp, &map).expect("write secrets");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&tmp).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let loaded = read_secrets_file(&tmp).expect("read secrets");
        assert_eq!(loaded.get("openai").map(String::as_str), Some("sk-test-123"));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn openai_compatible_does_not_leak_openai_api_key() {
        let store = SecretStore;
        let prev_state = {
            let mut guard = cache_lock().write().unwrap_or_else(|e| e.into_inner());
            let mut map = HashMap::new();
            map.insert("openai".to_string(), "sk-real-openai-key".to_string());
            std::mem::replace(&mut *guard, SecretCacheState::Loaded(map))
        };
        assert_eq!(
            store.get_for_provider(&ProviderKind::OpenAi).as_deref(),
            Some("sk-real-openai-key")
        );
        assert_eq!(
            store.get_for_provider(&ProviderKind::OpenAiCompatible),
            None,
            "OpenAiCompatible must not fall back to OpenAI key"
        );
        {
            let mut guard = cache_lock().write().unwrap_or_else(|e| e.into_inner());
            if let SecretCacheState::Loaded(ref mut map) = *guard {
                map.insert("openai_compatible".to_string(), "sk-compat-key".to_string());
            }
        }
        assert_eq!(
            store.get_for_provider(&ProviderKind::OpenAiCompatible).as_deref(),
            Some("sk-compat-key")
        );
        {
            let mut guard = cache_lock().write().unwrap_or_else(|e| e.into_inner());
            *guard = prev_state;
        }
    }

    #[test]
    fn rotate_mcp_token_at_replaces_token_with_fresh_256bit_secret_and_0600_perms() {
        let tmp = std::env::temp_dir().join(format!(
            "computer-hud-mcp-token-test-{}",
            uuid::Uuid::new_v4()
        ));
        let first = rotate_mcp_token_at(&tmp).expect("first token");
        assert_eq!(first.len(), 64);
        assert_eq!(std::fs::read_to_string(&tmp).unwrap().trim(), first);

        let second = rotate_mcp_token_at(&tmp).expect("rotated token");
        assert_eq!(second.len(), 64);
        assert_ne!(first, second);
        assert_eq!(std::fs::read_to_string(&tmp).unwrap().trim(), second);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&tmp).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let _ = std::fs::remove_file(&tmp);
    }
}
