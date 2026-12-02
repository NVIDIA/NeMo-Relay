// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use napi::bindgen_prelude::{JsObjectValue, Object};
use napi::{Env, Property};
use serde_json::Value;

use crate::convert::{JsArg, detach, js_value};

/// Convert a validated context using own data properties, including `__proto__`.
/// The context has already passed depth and size checks.
pub(crate) fn context_json_to_js(env: &Env, value: &Value) -> napi::Result<JsArg> {
    match value {
        Value::Object(fields) => {
            let mut object = Object::new(env)?;
            for (key, value) in fields {
                let property = Property::default()
                    .with_name(env, key.as_str())?
                    .with_napi_value(env, context_json_to_js(env, value)?)?;
                object.define_properties(&[property])?;
            }
            Ok(detach(env, &object))
        }
        Value::Array(values) => {
            let mut array = env.create_array(values.len() as u32)?;
            for (index, value) in values.iter().enumerate() {
                array.set(index as u32, context_json_to_js(env, value)?)?;
            }
            Ok(detach(env, &array))
        }
        _ => js_value(env, value.clone()),
    }
}
