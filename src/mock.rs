// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! A scripted, in-memory model for testing agents without a network.
//!
//! [`MockModel`] replays responses you script in advance (or computes them
//! with a handler) and records every [`ModelRequest`] it receives, so a test
//! can check both what the agent did and what it sent to the model.
//!
//! ```
//! use marlene::mock::{self, MockModel};
//! use serde_json::json;
//!
//! let model = MockModel::new([
//!     mock::tool_use("call-1", "add", json!({"a": 2, "b": 3})),
//!     mock::text("2 + 3 = 5"),
//! ]);
//! assert_eq!(model.remaining(), 2);
//! ```

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};

use async_trait::async_trait;
use serde_json::Value;

use crate::message::{ContentBlock, Message, Role, ToolUse};
use crate::model::{Model, ModelError, ModelRequest, ModelResponse, StopReason, Usage};
use crate::skill::{Skill, SkillCtx};
use crate::tool::ToolError;

type Handler = Box<dyn FnMut(&ModelRequest) -> Result<ModelResponse, ModelError> + Send>;

#[derive(Default)]
struct Inner {
    script: VecDeque<Result<ModelResponse, ModelError>>,
    handler: Option<Handler>,
    requests: Vec<ModelRequest>,
}

/// A test model that replays scripted responses and records requests.
///
/// Clones share the same script and request log, so keep a clone to inspect
/// after giving one to an agent.
#[derive(Clone, Default)]
pub struct MockModel {
    inner: Arc<Mutex<Inner>>,
}

impl std::fmt::Debug for MockModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = self.lock();
        f.debug_struct("MockModel")
            .field("remaining", &inner.script.len())
            .field("calls", &inner.requests.len())
            .field("has_handler", &inner.handler.is_some())
            .finish()
    }
}

impl MockModel {
    /// A model that returns `responses` in order, one per call.
    pub fn new(responses: impl IntoIterator<Item = ModelResponse>) -> Self {
        let model = Self::default();
        for response in responses {
            model.push_response(response);
        }
        model
    }

    /// A model that computes each response from the request.
    /// Scripted responses, if any, are used first. The handler runs while the
    /// model's internal lock is held, so it must not call this `MockModel`.
    pub fn with_handler(
        handler: impl FnMut(&ModelRequest) -> Result<ModelResponse, ModelError> + Send + 'static,
    ) -> Self {
        let model = Self::default();
        model.lock().handler = Some(Box::new(handler));
        model
    }

    /// Append a response to the script.
    pub fn push_response(&self, response: ModelResponse) {
        self.lock().script.push_back(Ok(response));
    }

    /// Append an error to the script (the call at that position fails).
    pub fn push_error(&self, error: ModelError) {
        self.lock().script.push_back(Err(error));
    }

    /// Every request received so far, in order.
    pub fn requests(&self) -> Vec<ModelRequest> {
        self.lock().requests.clone()
    }

    /// The most recent request, if any.
    pub fn last_request(&self) -> Option<ModelRequest> {
        self.lock().requests.last().cloned()
    }

    /// Number of calls received.
    pub fn call_count(&self) -> usize {
        self.lock().requests.len()
    }

    /// Scripted responses not yet used.
    pub fn remaining(&self) -> usize {
        self.lock().script.len()
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        // A panic while holding the lock only happens inside a failing test;
        // keep going with the data rather than poisoning every later call.
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

#[async_trait]
impl Model for MockModel {
    async fn converse(&self, request: ModelRequest) -> Result<ModelResponse, ModelError> {
        let mut inner = self.lock();
        inner.requests.push(request.clone());
        let call = inner.requests.len();
        if let Some(next) = inner.script.pop_front() {
            return next;
        }
        match inner.handler.as_mut() {
            Some(handler) => handler(&request),
            None => Err(ModelError::ScriptExhausted { call }),
        }
    }

    fn name(&self) -> &str {
        "mock"
    }
}

/// A model skill around any [`Model`], for tests and examples. The core has no
/// model skill of its own: a project writes one around its provider. Its input
/// is a [`ModelRequest`] as JSON and its result a [`ModelResponse`] as JSON, so
/// [`SkillCtx::converse`] can call it.
pub struct ModelSkill<M> {
    name: String,
    model: M,
}

impl<M: Model> ModelSkill<M> {
    /// A skill `name` that asks `model`.
    pub fn new(name: impl Into<String>, model: M) -> Self {
        Self {
            name: name.into(),
            model,
        }
    }
}

#[async_trait]
impl<M: Model> Skill for ModelSkill<M> {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        "Ask the model for one turn"
    }

    async fn run(&self, input: Value, _: &SkillCtx<'_>) -> Result<Value, ToolError> {
        let request: ModelRequest =
            serde_json::from_value(input).map_err(|e| ToolError::InvalidInput(e.to_string()))?;
        let mut response = self
            .model
            .converse(request)
            .await
            .map_err(|e| ToolError::Failed(e.to_string()))?;
        response
            .model
            .get_or_insert_with(|| self.model.name().to_string());
        serde_json::to_value(response).map_err(|e| ToolError::Failed(e.to_string()))
    }
}

/// A final text answer (`StopReason::EndTurn`).
pub fn text(text: impl Into<String>) -> ModelResponse {
    response(vec![ContentBlock::text(text)], StopReason::EndTurn)
}

/// One tool request (`StopReason::ToolUse`).
pub fn tool_use(id: impl Into<String>, name: impl Into<String>, input: Value) -> ModelResponse {
    tool_uses([(id.into(), name.into(), input)])
}

/// Several tool requests in one turn (`StopReason::ToolUse`).
pub fn tool_uses(calls: impl IntoIterator<Item = (String, String, Value)>) -> ModelResponse {
    let content = calls
        .into_iter()
        .map(|(id, name, input)| ContentBlock::ToolUse(ToolUse { id, name, input }))
        .collect();
    response(content, StopReason::ToolUse)
}

/// An assistant turn with any content and stop reason.
pub fn response(content: Vec<ContentBlock>, stop_reason: StopReason) -> ModelResponse {
    ModelResponse {
        message: Message {
            role: Role::Assistant,
            content,
        },
        stop_reason,
        model: None,
        usage: Usage {
            input_tokens: 10,
            output_tokens: 5,
        },
    }
}

/// Replace the usage on a scripted response.
pub fn with_usage(
    mut response: ModelResponse,
    input_tokens: u64,
    output_tokens: u64,
) -> ModelResponse {
    response.usage = Usage {
        input_tokens,
        output_tokens,
    };
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn request() -> ModelRequest {
        ModelRequest {
            system: String::new(),
            messages: vec![Message::user("hi")],
            tools: vec![],
            config: Default::default(),
        }
    }

    #[tokio::test]
    async fn replays_script_then_reports_exhaustion() {
        let model = MockModel::new([text("one")]);
        model.push_error(ModelError::Transport("down".into()));
        assert_eq!(
            model
                .converse(request())
                .await
                .expect("first")
                .message
                .text(),
            "one"
        );
        assert!(matches!(
            model.converse(request()).await,
            Err(ModelError::Transport(_))
        ));
        assert!(matches!(
            model.converse(request()).await,
            Err(ModelError::ScriptExhausted { call: 3 })
        ));
        assert_eq!(model.call_count(), 3);
    }

    #[tokio::test]
    async fn handler_sees_requests() {
        let model =
            MockModel::with_handler(|req| Ok(text(format!("{} messages", req.messages.len()))));
        let out = model.converse(request()).await.expect("handler");
        assert_eq!(out.message.text(), "1 messages");
    }

    #[test]
    fn helpers_build_expected_stop_reasons() {
        assert_eq!(text("x").stop_reason, StopReason::EndTurn);
        let call = tool_use("1", "add", json!({"a": 1}));
        assert_eq!(call.stop_reason, StopReason::ToolUse);
        assert_eq!(call.message.tool_uses()[0].name, "add");
        assert_eq!(with_usage(text("x"), 7, 8).usage.total_tokens(), 15);
    }
}
