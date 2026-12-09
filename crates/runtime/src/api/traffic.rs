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

#[derive(Eq, Ord, PartialEq, PartialOrd)]
enum OwnerKey {
    Component(String),
    Application(String),
}

static CHECKS: Mutex<BTreeMap<OwnerKey, Check>> = Mutex::new(BTreeMap::new());

/// Install a component-owned check and retain its exact qualified identity.
#[doc(hidden)]
pub fn register(qualified_name: &str, local_name: &str, callback: TrafficCheck) -> Result<()> {
    insert(
        OwnerKey::Component(qualified_name.to_owned()),
        local_name,
        callback,
    )
}

fn insert(key: OwnerKey, local_name: &str, callback: TrafficCheck) -> Result<()> {
    if local_name.trim().is_empty() {
        return Err(FlowError::InvalidArgument(
            "traffic check name is empty".into(),
        ));
    }
    let display_name = match &key {
        OwnerKey::Component(name) | OwnerKey::Application(name) => name.clone(),
    };
    let mut entries = CHECKS
        .lock()
        .map_err(|e| FlowError::Internal(e.to_string()))?;
    match entries.entry(key) {
        Entry::Occupied(_) => Err(FlowError::AlreadyExists(display_name)),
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
    remove(&OwnerKey::Component(qualified_name.to_owned())).map(|_| ())
}

/// Register a named application callback for future OpenShell listeners.
pub fn register_traffic_check(name: &str, callback: TrafficCheck) -> Result<()> {
    insert(OwnerKey::Application(name.to_owned()), name, callback)
}

/// Remove an application callback from future listener selections.
///
/// A running listener retains the callback it selected at startup.
pub fn deregister_traffic_check(name: &str) -> Result<bool> {
    remove(&OwnerKey::Application(name.to_owned()))
}

fn remove(key: &OwnerKey) -> Result<bool> {
    let removed = CHECKS
        .lock()
        .map_err(|e| FlowError::Internal(e.to_string()))?
        .remove(key);
    Ok(removed.is_some())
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
