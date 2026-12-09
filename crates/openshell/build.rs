// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Generate the OpenShell middleware server bindings for the Relay OpenShell service.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Pinned OpenShell v0.1.11 (2b03ec2d43c574ebe8df85426ddb7ceb98fc50c2) wire schemas.
    let proto = "proto/openshell";
    println!("cargo:rerun-if-changed={proto}");
    let mut prost = prost_build::Config::new();
    prost.protoc_executable(protoc_bin_vendored::protoc_bin_path()?);
    tonic_prost_build::configure()
        .build_client(false)
        .include_file("openshell.rs")
        .compile_with_config(
            prost,
            &[
                "proto/openshell/extension.proto",
                "proto/openshell/supervisor_middleware.proto",
            ],
            &[proto],
        )?;
    Ok(())
}
