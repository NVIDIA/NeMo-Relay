// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Generate private test clients from Relay's pinned OpenShell schemas.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Pinned OpenShell v0.1.11 (2b03ec2d43c574ebe8df85426ddb7ceb98fc50c2) wire schemas.
    let protocol =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../proto/openshell");
    println!("cargo:rerun-if-changed={}", protocol.display());
    let mut configuration = prost_build::Config::new();
    configuration.protoc_executable(protoc_bin_vendored::protoc_bin_path()?);
    tonic_prost_build::configure()
        .build_server(false)
        .build_client(true)
        .include_file("openshell.rs")
        .compile_with_config(
            configuration,
            &[
                protocol.join("extension.proto"),
                protocol.join("supervisor_middleware.proto"),
            ],
            &[protocol],
        )?;
    Ok(())
}
