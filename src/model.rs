// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! The provider-neutral model interface.
//!
//! A [`Model`] takes a [`ModelRequest`] (system prompt, messages, tool specs,
//! inference settings) and returns one assistant turn as a [`ModelResponse`].
//! Downstream projects implement it for their provider (the core has none);
//! the test double [`crate::mock::MockModel`] also does; the agent loop only sees this trait.

use std::ops::AddAssign;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::message::Message;
use crate::tool::ToolSpec;

/// Sampling and length settings sent with every request.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct InferenceConfig {
    /// Maximum tokens the model may generate in one turn.
    pub max_tokens: Option<u32>,
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Nucleus sampling (top-p).
    pub top_p: Option<f32>,
    /// Strings that stop generation.
    pub stop_sequences: Vec<String>,
}

/// Everything a model needs to produce the next assistant turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelRequest {
    /// System prompt (agent instructions). Empty means none.
    pub system: String,
    /// The conversation so far.
    pub messages: Vec<Message>,
    /// Tools the model may call.
    pub tools: Vec<ToolSpec>,
    /// Inference settings.
    pub config: InferenceConfig,
}

/// Why the model stopped generating.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// The model finished its answer.
    EndTurn,
    /// The model wants tools to run.
    ToolUse,
    /// The token limit was reached.
    MaxTokens,
    /// A stop sequence was produced.
    StopSequence,
    /// A provider guardrail blocked the output.
    GuardrailIntervened,
    /// The provider's content filter blocked the output.
    ContentFiltered,
    /// Any other provider-specific reason.
    Other(String),
}

/// Token usage for one or more model calls.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    /// Prompt tokens.
    pub input_tokens: u64,
    /// Generated tokens.
    pub output_tokens: u64,
}

impl Usage {
    /// Input plus output tokens.
    pub fn total_tokens(&self) -> u64 {
        self.input_tokens + self.output_tokens
    }
}

impl AddAssign for Usage {
    fn add_assign(&mut self, other: Self) {
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
    }
}

/// One assistant turn returned by a model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelResponse {
    /// The assistant message (role should be [`crate::Role::Assistant`]).
    pub message: Message,
    /// Why generation stopped.
    pub stop_reason: StopReason,
    /// Tokens used by this call.
    pub usage: Usage,
    /// The model that answered (its id), for the run's disclosure. A model
    /// skill should set it; [`crate::mock::ModelSkill`] sets [`Model::name`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

/// Errors a model provider can return.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    /// Missing or invalid provider configuration (for example no API key).
    #[error("model configuration error: {0}")]
    Config(String),
    /// Network or transport failure.
    #[error("model transport error: {0}")]
    Transport(String),
    /// The provider answered with an HTTP error.
    #[error("model API error (status {status}): {message}")]
    Api {
        /// HTTP status code.
        status: u16,
        /// Error message from the provider.
        message: String,
    },
    /// The provider's response could not be understood.
    #[error("invalid model response: {0}")]
    InvalidResponse(String),
    /// A scripted test model ran out of responses.
    #[error("mock model has no scripted response left (call {call})")]
    ScriptExhausted {
        /// 1-based index of the call that had no response.
        call: usize,
    },
}

/// A language model that can take one assistant turn.
#[async_trait]
pub trait Model: Send + Sync {
    /// Produce the next assistant turn for `request`.
    async fn converse(&self, request: ModelRequest) -> Result<ModelResponse, ModelError>;

    /// Short identifier used in logs, for example the model id.
    fn name(&self) -> &str {
        "model"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_adds_up() {
        let mut total = Usage::default();
        total += Usage {
            input_tokens: 3,
            output_tokens: 4,
        };
        total += Usage {
            input_tokens: 1,
            output_tokens: 1,
        };
        assert_eq!(total.input_tokens, 4);
        assert_eq!(total.output_tokens, 5);
        assert_eq!(total.total_tokens(), 9);
    }
}
