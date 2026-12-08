// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Component-owned named checks for traffic evaluated outside the managed LLM chain.

use std::{
    collections::{BTreeMap, btree_map::Entry},
    sync::Mutex,
};

use nemo_relay_types::{
    api::traffic::TrafficCheck,
    error::{FlowError, Result},
};

struct Check {
    local_name: String,
    callback: TrafficCheck,
}

static CHECKS: Mutex<BTreeMap<String, Check>> = Mutex::new(BTreeMap::new());

/// Install a component-owned check and retain its exact qualified identity.
#[doc(hidden)]
pub fn register(qualified_name: &str, local_name: &str, callback: TrafficCheck) -> Result<()> {
    let mut entries = CHECKS
        .lock()
        .map_err(|e| FlowError::Internal(e.to_string()))?;
    match entries.entry(qualified_name.to_owned()) {
        Entry::Occupied(_) => Err(FlowError::AlreadyExists(qualified_name.to_owned())),
        Entry::Vacant(entry) => {
            entry.insert(Check {
                local_name: local_name.to_owned(),
                callback,
            });
            Ok(())
        }
    }
}

/// Remove the callback as part of component teardown.
#[doc(hidden)]
pub fn deregister(qualified_name: &str) -> Result<()> {
    let mut entries = CHECKS
        .lock()
        .map_err(|e| FlowError::Internal(e.to_string()))?;
    entries.remove(qualified_name);
    Ok(())
}

/// Resolve an unambiguous component-local name at service startup.
#[doc(hidden)]
pub fn resolve(name: &str) -> Result<TrafficCheck> {
    let entries = CHECKS
        .lock()
        .map_err(|e| FlowError::Internal(e.to_string()))?;
    let mut matches = entries.values().filter(|entry| entry.local_name == name);
    let entry = matches
        .next()
        .ok_or_else(|| FlowError::NotFound(name.to_owned()))?;
    if matches.next().is_some() {
        return Err(FlowError::InvalidArgument(format!(
            "traffic check '{name}' is ambiguous"
        )));
    }
    Ok(entry.callback.clone())
}
