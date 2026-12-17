// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Tools: functions the model can ask the runtime to call.
//!
//! Implement [`Tool`] by hand, write an async function with
//! `#[marlene::tool]` (feature `macros`), or wrap a closure with [`tool_fn`].
//! All three mix in one skill.

use std::future::Future;
use std::marker::PhantomData;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::schema::schema_for;

/// A tool's name, description and JSON Schema for its input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    /// Tool name, unique within an agent.
    pub name: String,
    /// What the tool does, for the model.
    pub description: String,
    /// JSON Schema of the input.
    pub input_schema: Value,
}

/// A tool failure; the model sees it as an error result.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ToolError {
    /// The input did not fit the schema.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// The tool ran and failed.
    #[error("{0}")]
    Failed(String),
}

/// A callable tool.
#[async_trait]
pub trait Tool: Send + Sync {
    /// Name, description and input schema.
    fn spec(&self) -> ToolSpec;
    /// Run the tool.
    async fn call(&self, input: Value) -> Result<Value, ToolError>;
}

#[async_trait]
impl<T: Tool + ?Sized> Tool for std::sync::Arc<T> {
    fn spec(&self) -> ToolSpec {
        (**self).spec()
    }
    async fn call(&self, input: Value) -> Result<Value, ToolError> {
        (**self).call(input).await
    }
}

/// Parse a call's input as `A`; a mismatch is [`ToolError::InvalidInput`].
/// The input must be an object of named arguments; no input (`null`) reads
/// as an empty object.
pub fn parse_input<A: DeserializeOwned>(input: Value) -> Result<A, ToolError> {
    let input = match input {
        Value::Null => Value::Object(Default::default()),
        Value::Object(map) => Value::Object(map),
        other => {
            return Err(ToolError::InvalidInput(format!(
                "expected an object of named arguments, got {other}"
            )));
        }
    };
    serde_json::from_value(input).map_err(|e| ToolError::InvalidInput(e.to_string()))
}

/// A result as JSON; a value that cannot be serialized is [`ToolError::Failed`].
pub fn to_output<O: Serialize>(output: O) -> Result<Value, ToolError> {
    serde_json::to_value(output)
        .map_err(|e| ToolError::Failed(format!("cannot serialize the output: {e}")))
}

/// A [`Tool`] made from an async function of typed arguments: see [`tool_fn`].
pub struct FnTool<A, F> {
    name: String,
    description: String,
    f: F,
    args: PhantomData<fn(A)>,
}

/// A typed tool without the macro: `f` takes the arguments as one
/// deserializable struct `A` (its JSON Schema is the input schema) and returns
/// any serializable value. Input that does not fit `A` is
/// [`ToolError::InvalidInput`]; the function does not run.
///
/// ```
/// use marlene::{Tool, ToolError, tool_fn};
/// use schemars::JsonSchema;
/// use serde::Deserialize;
///
/// #[derive(Deserialize, JsonSchema)]
/// struct Add { a: i64, b: i64 }
///
/// let add = tool_fn("add", "Add two numbers", |x: Add| async move { Ok::<_, ToolError>(x.a + x.b) });
/// assert_eq!(add.spec().input_schema["required"], serde_json::json!(["a", "b"]));
/// ```
pub fn tool_fn<A, O, F, Fut>(
    name: impl Into<String>,
    description: impl Into<String>,
    f: F,
) -> FnTool<A, F>
where
    A: DeserializeOwned + JsonSchema,
    O: Serialize,
    F: Fn(A) -> Fut + Send + Sync,
    Fut: Future<Output = Result<O, ToolError>> + Send,
{
    FnTool {
        name: name.into(),
        description: description.into(),
        f,
        args: PhantomData,
    }
}

#[async_trait]
impl<A, O, F, Fut> Tool for FnTool<A, F>
where
    A: DeserializeOwned + JsonSchema,
    O: Serialize,
    F: Fn(A) -> Fut + Send + Sync,
    Fut: Future<Output = Result<O, ToolError>> + Send,
{
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name.clone(),
            description: self.description.clone(),
            input_schema: schema_for::<A>(),
        }
    }
    async fn call(&self, input: Value) -> Result<Value, ToolError> {
        let args = parse_input(input)?;
        to_output((self.f)(args).await?)
    }
}
