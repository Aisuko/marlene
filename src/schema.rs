// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! JSON Schemas: made from Rust types with `schemars` (JSON Schema 2020-12),
//! and a small validator the runtime uses to check skill outputs.
//!
//! The validator covers the keywords `schemars` emits and the common ones
//! people write by hand: `type`, `enum`, `const`, `properties`, `required`,
//! `additionalProperties`, `items`, `prefixItems`, `minItems`, `maxItems`,
//! `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `minLength`,
//! `maxLength`, `allOf`, `anyOf`, `oneOf`, `not` and local `$ref`s
//! (`#/$defs/...`). Other keywords (`format`, `pattern`, ...) are not checked.

use schemars::JsonSchema;
use serde_json::{Map, Value};

/// The JSON Schema (2020-12) of `T`, without its `title` (the Rust type name).
pub fn schema_for<T: JsonSchema>() -> Value {
    let schema = schemars::generate::SchemaSettings::draft2020_12()
        .into_generator()
        .into_root_schema_for::<T>();
    let mut value = schema.to_value();
    if let Value::Object(map) = &mut value {
        map.remove("title");
    }
    value
}

/// Check `value` against `schema`. Returns every error found, each as
/// `<JSON pointer>: <what is wrong>` (the pointer is empty at the root); an
/// empty list means the value is valid.
pub fn validate(schema: &Value, value: &Value) -> Vec<String> {
    let mut errors = Vec::new();
    check(schema, schema, value, "", &mut errors);
    errors
}

fn type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn has_type(value: &Value, name: &str) -> bool {
    match name {
        "integer" => match value {
            Value::Number(n) => {
                n.is_i64() || n.is_u64() || n.as_f64().is_some_and(|f| f.fract() == 0.0)
            }
            _ => false,
        },
        "number" => value.is_number(),
        other => type_name(value) == other,
    }
}

/// Resolve a local reference such as `#/$defs/Name`.
fn resolve<'a>(root: &'a Value, reference: &str) -> Option<&'a Value> {
    let pointer = reference.strip_prefix('#')?;
    root.pointer(pointer)
}

fn check(root: &Value, schema: &Value, value: &Value, at: &str, errors: &mut Vec<String>) {
    let map = match schema {
        Value::Bool(true) => return,
        Value::Bool(false) => return errors.push(format!("{at}: no value is allowed here")),
        Value::Object(map) => map,
        _ => return,
    };
    if let Some(Value::String(reference)) = map.get("$ref") {
        match resolve(root, reference) {
            Some(target) => check(root, target, value, at, errors),
            None => errors.push(format!("{at}: unknown $ref `{reference}`")),
        }
        return check_rest(root, map, value, at, errors);
    }
    match map.get("type") {
        Some(Value::String(t)) if !has_type(value, t) => {
            return errors.push(format!("{at}: expected {t}, got {}", type_name(value)));
        }
        Some(Value::Array(types))
            if !types
                .iter()
                .filter_map(Value::as_str)
                .any(|t| has_type(value, t)) =>
        {
            let names: Vec<_> = types.iter().filter_map(Value::as_str).collect();
            return errors.push(format!(
                "{at}: expected {}, got {}",
                names.join(" or "),
                type_name(value)
            ));
        }
        _ => {}
    }
    if let Some(Value::Array(options)) = map.get("enum")
        && !options.contains(value)
    {
        errors.push(format!(
            "{at}: {value} is not one of {}",
            Value::Array(options.clone())
        ));
    }
    if let Some(expected) = map.get("const")
        && expected != value
    {
        errors.push(format!("{at}: expected {expected}, got {value}"));
    }
    check_rest(root, map, value, at, errors);
}

/// The keywords that apply to one kind of value, and the combinators.
fn check_rest(
    root: &Value,
    map: &Map<String, Value>,
    value: &Value,
    at: &str,
    errors: &mut Vec<String>,
) {
    let num = |k: &str| map.get(k).and_then(Value::as_f64);
    let count = |k: &str| map.get(k).and_then(Value::as_u64);
    match value {
        Value::Object(fields) => check_object(root, map, fields, at, errors),
        Value::Array(items) => {
            let prefix = map.get("prefixItems").and_then(Value::as_array);
            let skip = prefix.map_or(0, Vec::len);
            for (i, (s, v)) in prefix.into_iter().flatten().zip(items).enumerate() {
                check(root, s, v, &format!("{at}/{i}"), errors);
            }
            if let Some(s) = map.get("items") {
                for (i, v) in items.iter().enumerate().skip(skip) {
                    check(root, s, v, &format!("{at}/{i}"), errors);
                }
            }
            let len = items.len() as u64;
            if count("minItems").is_some_and(|m| len < m) {
                errors.push(format!("{at}: {len} items, fewer than {}", map["minItems"]));
            }
            if count("maxItems").is_some_and(|m| len > m) {
                errors.push(format!("{at}: {len} items, more than {}", map["maxItems"]));
            }
        }
        Value::Number(n) => {
            let n = n.as_f64().unwrap_or(f64::NAN);
            let bounds = [
                (
                    "minimum",
                    n < num("minimum").unwrap_or(f64::NEG_INFINITY),
                    "less than",
                ),
                (
                    "maximum",
                    n > num("maximum").unwrap_or(f64::INFINITY),
                    "more than",
                ),
                (
                    "exclusiveMinimum",
                    n <= num("exclusiveMinimum").unwrap_or(f64::NEG_INFINITY),
                    "not more than",
                ),
                (
                    "exclusiveMaximum",
                    n >= num("exclusiveMaximum").unwrap_or(f64::INFINITY),
                    "not less than",
                ),
            ];
            for (key, broken, what) in bounds {
                if broken {
                    errors.push(format!("{at}: {n} is {what} {}", map[key]));
                }
            }
        }
        Value::String(s) => {
            let len = s.chars().count() as u64;
            if count("minLength").is_some_and(|m| len < m) {
                errors.push(format!("{at}: shorter than {}", map["minLength"]));
            }
            if count("maxLength").is_some_and(|m| len > m) {
                errors.push(format!("{at}: longer than {}", map["maxLength"]));
            }
        }
        _ => {}
    }
    let passes = |s: &Value| validate_at(root, s, value).is_empty();
    if let Some(Value::Array(all)) = map.get("allOf") {
        for s in all {
            check(root, s, value, at, errors);
        }
    }
    if let Some(Value::Array(any)) = map.get("anyOf")
        && !any.iter().any(passes)
    {
        errors.push(format!("{at}: matches none of anyOf"));
    }
    if let Some(Value::Array(one)) = map.get("oneOf") {
        let n = one.iter().filter(|s| passes(s)).count();
        if n != 1 {
            errors.push(format!("{at}: matches {n} of oneOf, expected exactly 1"));
        }
    }
    if let Some(not) = map.get("not")
        && passes(not)
    {
        errors.push(format!("{at}: matches a schema under `not`"));
    }
}

fn check_object(
    root: &Value,
    map: &Map<String, Value>,
    fields: &Map<String, Value>,
    at: &str,
    errors: &mut Vec<String>,
) {
    let props = map.get("properties").and_then(Value::as_object);
    for name in map
        .get("required")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if let Some(name) = name.as_str()
            && !fields.contains_key(name)
        {
            errors.push(format!("{at}: missing required property `{name}`"));
        }
    }
    for (key, v) in fields {
        let path = format!("{at}/{}", key.replace('~', "~0").replace('/', "~1"));
        match props.and_then(|p| p.get(key)) {
            Some(s) => check(root, s, v, &path, errors),
            None => match map.get("additionalProperties") {
                Some(Value::Bool(false)) => {
                    errors.push(format!("{at}: unexpected property `{key}`"));
                }
                Some(s) => check(root, s, v, &path, errors),
                None => {}
            },
        }
    }
}

/// Errors of `value` against `schema`, resolving references in `root`.
fn validate_at(root: &Value, schema: &Value, value: &Value) -> Vec<String> {
    let mut errors = Vec::new();
    check(root, schema, value, "", &mut errors);
    errors
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn checks_types_and_objects() {
        let schema = json!({
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 1, "maxLength": 3},
                "age": {"type": "integer", "minimum": 0, "maximum": 150},
                "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2},
                "kind": {"enum": ["a", "b"]},
                "nick": {"type": ["string", "null"]},
            },
            "required": ["name"],
            "additionalProperties": false,
        });
        assert!(validate(&schema, &json!({"name": "bo", "age": 3, "nick": null})).is_empty());
        let errors = validate(
            &schema,
            &json!({"age": -1.5, "tags": [], "kind": "c", "nick": 1, "x": 1}),
        );
        assert!(errors.contains(&": missing required property `name`".into()));
        assert!(errors.contains(&"/age: expected integer, got number".into()));
        assert!(errors.contains(&"/tags: 0 items, fewer than 1".into()));
        assert!(
            errors
                .iter()
                .any(|e| e.starts_with("/kind: \"c\" is not one of"))
        );
        assert!(errors.contains(&"/nick: expected string or null, got integer".into()));
        assert!(errors.contains(&": unexpected property `x`".into()));
        let long = validate(
            &schema,
            &json!({"name": "", "age": 200, "tags": ["a", "b", "c"]}),
        );
        assert!(long.contains(&"/name: shorter than 1".into()));
        assert!(long.contains(&"/age: 200 is more than 150".into()));
        assert!(long.contains(&"/tags: 3 items, more than 2".into()));
        assert!(
            validate(&schema, &json!({"name": "abcd"})).contains(&"/name: longer than 3".into())
        );
    }

    #[test]
    fn checks_refs_and_combinators() {
        let schema = json!({
            "$defs": {"Pos": {"type": "integer", "exclusiveMinimum": 0}},
            "type": "array",
            "prefixItems": [{"$ref": "#/$defs/Pos"}, {"const": "x"}],
            "items": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
        });
        assert!(validate(&schema, &json!([1, "x", true, null])).is_empty());
        let errors = validate(&schema, &json!([0, "y", 3]));
        assert!(errors.contains(&"/0: 0 is not more than 0".into()));
        assert!(errors.contains(&"/1: expected \"x\", got \"y\"".into()));
        assert!(errors.contains(&"/2: matches none of anyOf".into()));
        let one = json!({"oneOf": [{"type": "integer"}, {"type": "number"}], "not": {"const": 2}});
        assert_eq!(validate(&one, &json!(1.5)), Vec::<String>::new());
        assert!(
            validate(&one, &json!(1)).contains(&": matches 2 of oneOf, expected exactly 1".into())
        );
        assert!(validate(&one, &json!(2)).contains(&": matches a schema under `not`".into()));
        let all = json!({"allOf": [{"maximum": 5}], "exclusiveMaximum": 5});
        assert_eq!(validate(&all, &json!(5)), [": 5 is not less than 5"]);
        assert_eq!(validate(&all, &json!(6)).len(), 2);
        assert_eq!(
            validate(&json!({"$ref": "#/nope"}), &json!(1)),
            [": unknown $ref `#/nope`"]
        );
        assert_eq!(
            validate(&json!(false), &json!(1)),
            [": no value is allowed here"]
        );
        assert!(validate(&json!(true), &json!(1)).is_empty());
        assert!(validate(&json!({"type": "integer"}), &json!(2.0)).is_empty());
        let map = json!({"type": "object", "additionalProperties": {"type": "integer"}});
        assert_eq!(
            validate(&map, &json!({"a/b": "x"})),
            ["/a~1b: expected integer, got string"]
        );
    }

    #[test]
    fn schema_for_has_no_title() {
        #[derive(JsonSchema)]
        #[allow(dead_code)]
        struct Point {
            /// Across.
            x: i32,
        }
        let schema = schema_for::<Point>();
        assert!(schema.get("title").is_none());
        assert_eq!(schema["properties"]["x"]["description"], "Across.");
        assert_eq!(
            schema["$schema"],
            "https://json-schema.org/draft/2020-12/schema"
        );
    }
}
