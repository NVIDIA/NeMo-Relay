// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared API data types.

/// Lifecycle event DTOs.
pub mod event;
/// LLM DTOs and attributes.
pub mod llm;
/// Runtime-registration discovery DTOs.
pub mod registry;
/// Structured system resource metric snapshots.
pub mod resource_metrics;
/// Scope DTOs and attributes.
pub mod scope;
/// Tool DTOs and attributes.
pub mod tool;

/// Middleware callback and invocation contracts.
pub mod runtime;

/// Named traffic-check contracts.
pub mod traffic;
