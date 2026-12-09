// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Conversation messages exchanged between the agent and a model.
//!
//! The shapes follow the block-based format of the Anthropic Messages API: a [`Message`] has a [`Role`] and a list of
//! [`ContentBlock`]s, which can be text, a tool request or a tool result.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Who produced a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// The user, or the runtime sending tool results on the user's behalf.
    User,
    /// The model.
    Assistant,
}

/// A request from the model to run a tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolUse {
    /// Identifier chosen by the model; the matching [`ToolResult`] must echo it.
    pub id: String,
    /// Name of the tool to run.
    pub name: String,
    /// JSON input for the tool.
    pub input: Value,
}

/// The outcome of running a tool, sent back to the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolResult {
    /// The [`ToolUse::id`] this result answers.
    pub tool_use_id: String,
    /// JSON content returned by the tool (or an error description).
    pub content: Value,
    /// `true` if the tool failed; the model sees the error and can recover.
    pub is_error: bool,
}

impl ToolResult {
    /// A successful result.
    pub fn success(tool_use_id: impl Into<String>, content: Value) -> Self {
        Self {
            tool_use_id: tool_use_id.into(),
            content,
            is_error: false,
        }
    }

    /// A failed result carrying an error message.
    pub fn error(tool_use_id: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            tool_use_id: tool_use_id.into(),
            content: Value::String(message.into()),
            is_error: true,
        }
    }
}

/// One block of message content.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    /// Plain text.
    Text {
        /// The text.
        text: String,
    },
    /// A tool request made by the model.
    ToolUse(ToolUse),
    /// A tool result sent back to the model.
    ToolResult(ToolResult),
    /// A provider-specific block (for example reasoning content) that marlene
    /// does not interpret but keeps so it can be sent back unchanged.
    Other {
        /// The raw provider JSON.
        raw: Value,
    },
}

impl ContentBlock {
    /// Build a text block.
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }
}

/// A single message in a conversation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    /// Who produced the message.
    pub role: Role,
    /// The message content.
    pub content: Vec<ContentBlock>,
}

impl Message {
    /// A user message with one text block.
    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: vec![ContentBlock::text(text)],
        }
    }

    /// An assistant message with one text block.
    pub fn assistant(text: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: vec![ContentBlock::text(text)],
        }
    }

    /// All text blocks joined with newlines.
    pub fn text(&self) -> String {
        self.content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// The tool requests in this message, in order.
    pub fn tool_uses(&self) -> Vec<&ToolUse> {
        self.content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::ToolUse(tool_use) => Some(tool_use),
                _ => None,
            })
            .collect()
    }

    /// The tool results in this message, in order.
    pub fn tool_results(&self) -> Vec<&ToolResult> {
        self.content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::ToolResult(result) => Some(result),
                _ => None,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn text_joins_only_text_blocks() {
        let message = Message {
            role: Role::Assistant,
            content: vec![
                ContentBlock::text("a"),
                ContentBlock::ToolUse(ToolUse {
                    id: "1".into(),
                    name: "add".into(),
                    input: json!({}),
                }),
                ContentBlock::text("b"),
            ],
        };
        assert_eq!(message.text(), "a\nb");
        assert_eq!(message.tool_uses().len(), 1);
        assert!(message.tool_results().is_empty());
    }

    #[test]
    fn tool_result_constructors() {
        let ok = ToolResult::success("t1", json!(3));
        assert!(!ok.is_error);
        let err = ToolResult::error("t2", "boom");
        assert!(err.is_error);
        assert_eq!(err.content, json!("boom"));
    }

    #[test]
    fn messages_round_trip_through_json() {
        let message = Message {
            role: Role::User,
            content: vec![ContentBlock::ToolResult(ToolResult::success(
                "x",
                json!({"n": 1}),
            ))],
        };
        let text = serde_json::to_string(&message).expect("serialize");
        let back: Message = serde_json::from_str(&text).expect("deserialize");
        assert_eq!(back, message);
    }
}
