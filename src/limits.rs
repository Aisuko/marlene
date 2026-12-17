// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Limits on a run, enforced by the runtime: steps, tokens and time.
//!
//! The time limit uses a timer thread from the standard library that wakes the
//! run when the deadline passes; the core needs no async runtime for it.
//! A model call, policy check or tool call that is still waiting at the deadline
//! is dropped. A tool that blocks the thread without ever yielding cannot be
//! cut off, and cutting off does not undo what the tool already did: a cut-off
//! tool has an unknown outcome.

use std::future::{Future, poll_fn};
use std::pin::pin;
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Waker};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// How much one run may use. Not set means no limit, except `max_steps`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limits {
    /// Most model calls (default 20).
    pub max_steps: usize,
    /// Most tokens, input plus output, summed over the run. Checked after each
    /// model reply: once over the limit no more tools or model calls start, but a
    /// final answer already received is still returned.
    pub max_total_tokens: Option<u64>,
    /// One deadline for the whole run: model, policy and tool calls.
    pub max_time: Option<Duration>,
    /// Most calls of one [`SkillCtx::join`](crate::SkillCtx::join) running at
    /// once; the others wait their turn. Not set: all at once.
    #[serde(default)]
    pub max_parallel: Option<usize>,
}

impl Default for Limits {
    fn default() -> Self {
        Self::steps(20)
    }
}

impl Limits {
    /// Only a step limit.
    pub fn steps(max_steps: usize) -> Self {
        Self {
            max_steps,
            max_total_tokens: None,
            max_time: None,
            max_parallel: None,
        }
    }

    /// Zero is an error: a limit that can never be met.
    pub fn validate(&self) -> Result<()> {
        let zero = |what: &str| Error::Config(format!("{what} must be at least 1"));
        if self.max_steps == 0 {
            return Err(zero("max_steps"));
        }
        if self.max_total_tokens == Some(0) {
            return Err(zero("max_total_tokens"));
        }
        if self.max_time == Some(Duration::ZERO) {
            return Err(zero("max_seconds"));
        }
        if self.max_parallel == Some(0) {
            return Err(zero("max_parallel"));
        }
        Ok(())
    }
}

#[derive(Default)]
struct State {
    fired: bool,
    stopped: bool,
    waker: Option<Waker>,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    wake: Condvar,
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// A deadline: a thread sleeps until it passes, then wakes the waiting run.
/// Dropping the timer ends the thread.
pub(crate) struct Timer {
    shared: Arc<Shared>,
    limit: Duration,
}

impl Timer {
    pub(crate) fn start(limit: Duration) -> Result<Self> {
        let shared = Arc::new(Shared::default());
        let sleeper = shared.clone();
        thread::Builder::new()
            .name("marlene-timer".into())
            .spawn(move || {
                let end = Instant::now() + limit;
                let mut state = sleeper.lock();
                while !state.stopped {
                    let left = end.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        state.fired = true;
                        if let Some(waker) = state.waker.take() {
                            waker.wake();
                        }
                        return;
                    }
                    state = sleeper
                        .wake
                        .wait_timeout(state, left)
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
            })
            .map_err(|e| Error::Config(format!("cannot start the run timer: {e}")))?;
        Ok(Self { shared, limit })
    }

    /// Whether the deadline has passed; if not, wake `cx` when it does.
    fn expired(&self, cx: &mut Context<'_>) -> bool {
        let mut state = self.shared.lock();
        if !state.fired {
            state.waker = Some(cx.waker().clone());
        }
        state.fired
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        self.shared.lock().stopped = true;
        self.shared.wake.notify_all();
    }
}

/// Wait for `work`, but give up with [`Error::TimeLimit`] when the deadline has
/// passed. The deadline is checked before `work` is polled, so a call that
/// starts after the deadline never runs to completion.
pub(crate) async fn within<T>(timer: Option<&Timer>, work: impl Future<Output = T>) -> Result<T> {
    let mut work = pin!(work);
    poll_fn(|cx| {
        if let Some(timer) = timer
            && timer.expired(cx)
        {
            return Poll::Ready(Err(Error::TimeLimit(timer.limit)));
        }
        work.as_mut().poll(cx).map(Ok)
    })
    .await
}
