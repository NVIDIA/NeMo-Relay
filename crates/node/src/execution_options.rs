// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use napi::bindgen_prelude::{FromNapiValue, JsObjectValue, JsValue, Object, Unknown};
use napi::{Status, ValueType, sys};
use nemo_relay_runtime::api::execution::ExecutionOptions as CoreExecutionOptions;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ExecutionOptions(CoreExecutionOptions);

impl From<ExecutionOptions> for CoreExecutionOptions {
    fn from(options: ExecutionOptions) -> Self {
        options.0
    }
}

impl TryFrom<Unknown<'_>> for ExecutionOptions {
    type Error = napi::Error;

    fn try_from(value: Unknown<'_>) -> napi::Result<Self> {
        let value_type = value.get_type()?;
        if value_type != ValueType::Object {
            return Err(invalid_argument(format!(
                "execution options must be an object, received {value_type}"
            )));
        }
        if value.is_array()? {
            return Err(invalid_argument(
                "execution options must be an object, received Array",
            ));
        }
        let object = Object::from_unknown(value)?;
        for key in Object::keys(&object)? {
            if !matches!(
                key.as_str(),
                "conditionalExecution" | "requestIntercepts" | "executionIntercepts"
            ) {
                return Err(invalid_argument(format!(
                    "unknown execution option `{key}`"
                )));
            }
        }
        let mut options = CoreExecutionOptions::default();
        read_stage(
            &object,
            "conditionalExecution",
            &mut options.conditional_execution,
        )?;
        read_stage(
            &object,
            "requestIntercepts",
            &mut options.request_intercepts,
        )?;
        read_stage(
            &object,
            "executionIntercepts",
            &mut options.execution_intercepts,
        )?;
        Ok(Self(options))
    }
}

fn read_stage(object: &Object<'_>, name: &str, stage: &mut bool) -> napi::Result<()> {
    let value: Unknown = object.get_named_property(name)?;
    match value.get_type()? {
        ValueType::Boolean => *stage = bool::from_unknown(value)?,
        ValueType::Undefined => {}
        other => {
            return Err(invalid_argument(format!(
                "execution option `{name}` must be a boolean, received {other}"
            )));
        }
    }
    Ok(())
}

impl FromNapiValue for ExecutionOptions {
    unsafe fn from_napi_value(env: sys::napi_env, value: sys::napi_value) -> napi::Result<Self> {
        // SAFETY: `env` and `value` are live handles of this call.
        Self::try_from(unsafe { Unknown::from_raw_unchecked(env, value) })
    }
}

fn invalid_argument(reason: impl Into<String>) -> napi::Error {
    napi::Error::new(Status::InvalidArg, reason.into())
}
