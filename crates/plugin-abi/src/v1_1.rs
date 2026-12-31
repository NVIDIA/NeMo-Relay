// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Additive checked callback registration extension used by OpenShell hook checks.

/// Exact revision required by plugins that opt into OpenShell hook checks.
pub const VERSION: crate::NativeApiVersion = crate::NativeApiVersion::new(1, 1);

/// Discriminator in the existing extensible registration options object.
pub const TRAFFIC_CHECK: &str = "relay.traffic-check.v1";

/// The base factory and invocation types retain their v1.0 layouts. A unary
/// registration tagged with TRAFFIC_CHECK uses JSON TrafficInput/TrafficOutcome
/// and has no continuation. Such a registration must never enter the LLM chain.
pub const SCHEMA: &str =
    "relay.native.v1.1;relay.traffic-check.v1;tagged-unary;TrafficInput;TrafficOutcome;";
