// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! [`LlmLoop`]: the prebuilt skill that holds the model loop. It is an ordinary
//! skill: it calls its model sub-skill through [`SkillCtx::converse`], and the
//! other sub-skills through [`SkillCtx::call_skill`].

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::message::{ContentBlock, Message, Role, ToolResult};
use crate::model::{InferenceConfig, ModelRequest};
use crate::skill::{Skill, SkillCtx};
use crate::tool::{ToolError, ToolSpec};

/// A skill that loops: ask the model, run the skills it picks, repeat until it
/// answers in text (the result). The model is shown the skills in
/// [`LlmLoop::new`]'s list, except its own model skill. The model skill is one
/// of the sub-skills too (downstream writes it around a provider's
/// [`Model`](crate::Model)); the step, token and time limits of the run apply.
pub struct LlmLoop {
    name: String,
    description: String,
    instructions: String,
    model: String,
    skills: Vec<Box<dyn Skill>>,
}

impl LlmLoop {
    /// A loop skill `name` with system `instructions`, calling the sub-skill
    /// named `model` for each turn. Add the model skill and the skills it may
    /// pick with [`LlmLoop::skill`].
    pub fn new(
        name: impl Into<String>,
        instructions: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        let name = name.into();
        Self {
            description: format!("Language model loop `{name}`"),
            name,
            instructions: instructions.into(),
            model: model.into(),
            skills: Vec::new(),
        }
    }

    /// Replace the description shown when this loop is itself a sub-skill.
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }

    /// Add a sub-skill: the model skill, or a skill the model may call.
    pub fn skill(mut self, skill: impl Skill + 'static) -> Self {
        self.skills.push(Box::new(skill));
        self
    }

    /// Add a boxed sub-skill (see [`LlmLoop::skill`]).
    pub fn boxed_skill(mut self, skill: Box<dyn Skill>) -> Self {
        self.skills.push(skill);
        self
    }
}

#[async_trait]
impl Skill for LlmLoop {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {"input": {"type": "string"}},
            "required": ["input"],
        })
    }

    fn skills(&self) -> Vec<&dyn Skill> {
        self.skills.iter().map(|s| s.as_ref()).collect()
    }

    async fn run(&self, input: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        let text = input["input"]
            .as_str()
            .ok_or_else(|| ToolError::InvalidInput("expected {\"input\": <text>}".into()))?;
        if !self.skills.iter().any(|s| s.name() == self.model) {
            return Err(ToolError::Failed(format!(
                "model skill `{}` is not among the sub-skills of `{}`",
                self.model, self.name
            )));
        }
        // The model sees its sub-skills, except its own model skill.
        let specs: Vec<_> = self
            .skills
            .iter()
            .filter(|s| s.name() != self.model)
            .map(|s| ToolSpec {
                name: s.name().to_string(),
                description: s.description().to_string(),
                input_schema: s.input_schema(),
            })
            .collect();
        let mut messages = vec![Message::user(text)];
        loop {
            let request = ModelRequest {
                system: self.instructions.clone(),
                messages: messages.clone(),
                tools: specs.clone(),
                config: InferenceConfig::default(),
            };
            let response = ctx.converse(&self.model, request).await?;
            let calls: Vec<_> = response.message.tool_uses().into_iter().cloned().collect();
            if calls.is_empty() {
                return Ok(Value::String(response.message.text()));
            }
            messages.push(response.message);
            let mut results = Vec::new();
            for call in calls {
                results.push(ContentBlock::ToolResult(
                    match ctx.call_skill(&call.name, call.input).await {
                        Ok(value) => ToolResult::success(&call.id, value),
                        Err(e) => ToolResult::error(&call.id, e.to_string()),
                    },
                ));
            }
            messages.push(Message {
                role: Role::User,
                content: results,
            });
        }
    }
}
