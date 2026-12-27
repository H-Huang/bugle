//! OS thread Quality-of-Service helpers for latency-critical real-time audio & dictation workers.
//!
//! On Apple Silicon macOS, `tokio::spawn_blocking` and `std::thread::spawn` threads inherit
//! `QOS_CLASS_DEFAULT`, which competes equally with (or gets demoted to Efficiency cores behind)
//! background `cargo`/`rustc`/Node/Electron builds. Temporarily elevating live dictation DSP,
//! Silero VAD, and Whisper worker threads to `QOS_CLASS_USER_INTERACTIVE` keeps them scheduled on
//! Performance cores without affecting idle power or non-dictation background jobs.

/// RAII guard that elevates the current OS thread to `QOS_CLASS_USER_INTERACTIVE` on macOS
/// and restores its previous QoS class on drop. No-op on non-macOS platforms.
pub struct InteractiveQosGuard {
    #[cfg(target_os = "macos")]
    prev: Option<(u32, i32)>,
}

#[cfg(target_os = "macos")]
mod macos {
    /// Apple `<sys/qos.h>` `QOS_CLASS_USER_INTERACTIVE`.
    pub const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;

    extern "C" {
        pub fn pthread_self() -> *mut std::ffi::c_void;
        pub fn pthread_get_qos_class_np(
            thread: *mut std::ffi::c_void,
            qos_class: *mut u32,
            relative_priority: *mut i32,
        ) -> i32;
        pub fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    }
}

impl InteractiveQosGuard {
    #[inline]
    pub fn enter() -> Self {
        #[cfg(target_os = "macos")]
        unsafe {
            let mut prev_class: u32 = 0;
            let mut prev_prio: i32 = 0;
            let got_prev = macos::pthread_get_qos_class_np(
                macos::pthread_self(),
                &mut prev_class,
                &mut prev_prio,
            ) == 0;
            let _ = macos::pthread_set_qos_class_self_np(macos::QOS_CLASS_USER_INTERACTIVE, 0);
            Self {
                prev: if got_prev {
                    Some((prev_class, prev_prio))
                } else {
                    None
                },
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self {}
        }
    }
}

impl Drop for InteractiveQosGuard {
    #[inline]
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some((cls, prio)) = self.prev {
            unsafe {
                let _ = macos::pthread_set_qos_class_self_np(cls, prio);
            }
        }
    }
}

/// Permanently elevates the current dedicated thread (e.g., the real-time audio capture actor)
/// to `QOS_CLASS_USER_INTERACTIVE` on macOS. No-op on non-macOS platforms.
#[inline]
pub fn promote_current_thread_interactive() {
    #[cfg(target_os = "macos")]
    unsafe {
        let _ = macos::pthread_set_qos_class_self_np(macos::QOS_CLASS_USER_INTERACTIVE, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interactive_qos_guard_elevates_and_restores_cleanly() {
        #[cfg(target_os = "macos")]
        unsafe {
            let mut before_cls: u32 = 0;
            let mut before_prio: i32 = 0;
            assert_eq!(
                macos::pthread_get_qos_class_np(
                    macos::pthread_self(),
                    &mut before_cls,
                    &mut before_prio,
                ),
                0
            );
            {
                let _guard = InteractiveQosGuard::enter();
                let mut during_cls: u32 = 0;
                let mut during_prio: i32 = 0;
                assert_eq!(
                    macos::pthread_get_qos_class_np(
                        macos::pthread_self(),
                        &mut during_cls,
                        &mut during_prio,
                    ),
                    0
                );
                assert_eq!(during_cls, macos::QOS_CLASS_USER_INTERACTIVE);
            }
            let mut after_cls: u32 = 0;
            let mut after_prio: i32 = 0;
            assert_eq!(
                macos::pthread_get_qos_class_np(
                    macos::pthread_self(),
                    &mut after_cls,
                    &mut after_prio,
                ),
                0
            );
            assert_eq!(after_cls, before_cls);
            assert_eq!(after_prio, before_prio);
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _guard = InteractiveQosGuard::enter();
            promote_current_thread_interactive();
        }
    }
}
