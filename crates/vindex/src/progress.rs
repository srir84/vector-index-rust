//! What a build is doing now, for showing progress (the Python package's `build_progress()`) and
//! cooperative build cancellation (`Progress::cancel()` / `Index::cancel_build()`).
//!
//! It sits outside the index's lock, so another thread can poll progress or request cancellation while the
//! build runs. Progress updates happen only at step boundaries or after each batch of links (about 70 times
//! for a million items), and builds poll the lock-free `AtomicBool` cancel flag cooperatively.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use serde::Serialize;

/// The build's progress. `phase` names the part of the build (a settings trial, or the build itself), `step` what
/// that part is doing, and `done` of `total` how far linking has got (both 0 in steps that do not count).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ProgressNow {
    pub phase: String,
    pub step: String,
    pub done: u64,
    pub total: u64,
}

#[derive(Debug, Default)]
pub struct Progress {
    now: Mutex<ProgressNow>,
    cancelled: AtomicBool,
}

impl Progress {
    /// What the build is doing now.
    pub fn now(&self) -> ProgressNow {
        self.now.lock().map(|p| p.clone()).unwrap_or_default()
    }

    /// A new part of the build; its step starts empty.
    pub fn phase(&self, phase: String) {
        if let Ok(mut p) = self.now.lock() {
            *p = ProgressNow { phase, ..ProgressNow::default() };
        }
    }

    /// A new step, with `total` things to do (0: not counted).
    pub fn step(&self, step: &str, total: u64) {
        if let Ok(mut p) = self.now.lock() {
            p.step = step.to_string();
            p.done = 0;
            p.total = total;
        }
    }

    /// `by` more things done in this step.
    pub fn advance(&self, by: u64) {
        if let Ok(mut p) = self.now.lock() {
            p.done += by;
        }
    }

    /// Request cooperative cancellation of any build sharing this progress handle.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Whether cooperative cancellation has been requested.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Clear any pending cancellation flag (e.g. before retrying a build on the same `Index`).
    pub fn reset_cancel(&self) {
        self.cancelled.store(false, Ordering::Release);
    }

    /// Clear the progress snapshot back to its initial idle state (used on cancelled/failed build rollback).
    pub(crate) fn reset_now(&self) {
        if let Ok(mut p) = self.now.lock() {
            *p = ProgressNow::default();
        }
    }
}
