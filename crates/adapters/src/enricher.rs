//! `AdapterRegistryEnricher` — bridges `hud_sdk::AdapterRegistry` into `perception::ContextEnricher`.
//!
//! - Tier 1 Declarative adapters get instant (<0.1ms) regex capture template enrichment
//!   (`contextKeyTemplate` / `contextLabelTemplate`).
//! - Tier 2 Process adapters with `AdapterCapability::ContextEnrich` run in a non-blocking
//!   background refresh thread with a short TTL cache so the active-window poller never stalls.

use crate::process_hook::{run_process_hook_blocking, ProcessExecConfig, ProcessHookRequest};
use hud_sdk::{AdapterCapability, AdapterRegistry};
use parking_lot::Mutex;
use perception::{AxFocusedContext, ContextEnricher};
use shared_types::ActiveWindowInfo;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

const PROCESS_ENRICH_TTL: Duration = Duration::from_millis(2500);
const MAX_CACHE_ENTRIES: usize = 32;

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct CacheKey {
    adapter_id: String,
    app_name: String,
    window_title: String,
    url: Option<String>,
}

#[derive(Debug, Clone)]
struct CachedProcessContext {
    fetched_at: Instant,
    label: Option<String>,
    key: Option<String>,
}

pub struct AdapterRegistryEnricher {
    registry: Arc<AdapterRegistry>,
    cache: Arc<Mutex<HashMap<CacheKey, CachedProcessContext>>>,
    in_flight: Arc<Mutex<HashSet<String>>>,
}

impl AdapterRegistryEnricher {
    pub fn new(registry: Arc<AdapterRegistry>) -> Self {
        Self {
            registry,
            cache: Arc::new(Mutex::new(HashMap::new())),
            in_flight: Arc::new(Mutex::new(HashSet::new())),
        }
    }

    fn spawn_process_refresh(
        &self,
        adapter_id: String,
        cfg: ProcessExecConfig,
        cache_key: CacheKey,
        window: ActiveWindowInfo,
    ) {
        {
            let mut active = self.in_flight.lock();
            if !active.insert(adapter_id.clone()) {
                return;
            }
        }
        let cache = Arc::clone(&self.cache);
        let in_flight = Arc::clone(&self.in_flight);
        let registry = Arc::clone(&self.registry);

        std::thread::spawn(move || {
            struct InFlightGuard {
                in_flight: Arc<Mutex<HashSet<String>>>,
                adapter_id: String,
            }
            impl Drop for InFlightGuard {
                fn drop(&mut self) {
                    self.in_flight.lock().remove(&self.adapter_id);
                }
            }
            let _guard = InFlightGuard {
                in_flight,
                adapter_id: adapter_id.clone(),
            };

            let result = run_process_hook_blocking(
                &cfg,
                &ProcessHookRequest {
                    op: "enrich",
                    window: Some(&window),
                    target_id: None,
                    payload: None,
                },
            );
            match result {
                Ok(resp) => {
                    registry.set_last_error(&adapter_id, None);
                    let mut guard = cache.lock();
                    if guard.len() >= MAX_CACHE_ENTRIES {
                        guard.clear();
                    }
                    guard.insert(
                        cache_key,
                        CachedProcessContext {
                            fetched_at: Instant::now(),
                            label: resp.context_label.filter(|s| !s.trim().is_empty()),
                            key: resp.context_key.filter(|s| !s.trim().is_empty()),
                        },
                    );
                }
                Err(err) => {
                    tracing::debug!(
                        adapter = %adapter_id,
                        error = %err,
                        "process adapter context enrich failed"
                    );
                    registry.set_last_error(&adapter_id, Some(err.to_string()));
                    let mut guard = cache.lock();
                    if guard.len() >= MAX_CACHE_ENTRIES {
                        guard.clear();
                    }
                    guard.insert(
                        cache_key,
                        CachedProcessContext {
                            fetched_at: Instant::now(),
                            label: None,
                            key: None,
                        },
                    );
                }
            }
        });
    }
}

impl ContextEnricher for AdapterRegistryEnricher {
    fn id(&self) -> &'static str {
        "adapter-registry"
    }

    fn matches(&self, info: &ActiveWindowInfo) -> bool {
        let resolved = self.registry.resolve(info);
        if resolved.adapter_id == "generic" {
            return false;
        }
        let has_declarative =
            resolved.matched_context_label.is_some() || resolved.matched_context_key.is_some();
        let has_process_enrich = resolved
            .capabilities
            .contains(&AdapterCapability::ContextEnrich)
            && ProcessExecConfig::from_runtime(&resolved.runtime).is_some();
        has_declarative || has_process_enrich
    }

    fn enrich(
        &self,
        info: &ActiveWindowInfo,
        _ax: Option<&AxFocusedContext>,
    ) -> Option<(String, String)> {
        let resolved = self.registry.resolve(info);
        if resolved.adapter_id == "generic" {
            return None;
        }

        // Tier 2 Process Enricher (non-blocking cached refresh).
        if resolved
            .capabilities
            .contains(&AdapterCapability::ContextEnrich)
        {
            if let Some(cfg) = ProcessExecConfig::from_runtime_with_dir(
                &resolved.runtime,
                resolved.source_dir.as_deref().map(std::path::PathBuf::from),
            ) {
                let cache_key = CacheKey {
                    adapter_id: resolved.adapter_id.clone(),
                    app_name: info.app_name.clone(),
                    window_title: info.window_title.clone(),
                    url: info.url.clone(),
                };
                let (cached_result, stale) = {
                    let guard = self.cache.lock();
                    match guard.get(&cache_key) {
                        Some(entry) => {
                            let pair = match (&entry.label, &entry.key) {
                                (Some(l), Some(k)) => Some((l.clone(), k.clone())),
                                (Some(l), None) => {
                                    Some((l.clone(), format!("{}:{}", resolved.adapter_id, l)))
                                }
                                (None, Some(k)) => Some((k.clone(), k.clone())),
                                (None, None) => None,
                            };
                            (pair, entry.fetched_at.elapsed() >= PROCESS_ENRICH_TTL)
                        }
                        None => (None, true),
                    }
                };
                if stale {
                    self.spawn_process_refresh(
                        resolved.adapter_id.clone(),
                        cfg,
                        cache_key,
                        info.clone(),
                    );
                }
                if cached_result.is_some() {
                    return cached_result;
                }
            }
        }

        // Tier 1 Declarative regex-template enrichment.
        match (resolved.matched_context_label, resolved.matched_context_key) {
            (Some(label), Some(key)) => Some((label, key)),
            (Some(label), None) => {
                let key = format!("{}:{}", resolved.adapter_id, label.to_lowercase());
                Some((label, key))
            }
            (None, Some(key)) => Some((key.clone(), key)),
            (None, None) => None,
        }
    }

    fn invalidate_cache(&self) {
        self.cache.lock().clear();
    }
}
