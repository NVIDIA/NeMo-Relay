// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{atomic_private_write, create_private_dir_all, resolve_private_directory};
use std::path::Path;

#[test]
fn absolute_temp_directory_is_accepted() {
    let temporary = tempfile::tempdir().expect("temporary directory should be created");
    let output = temporary.path().join("atof");

    create_private_dir_all(&output).expect("absolute output directory should open");
    atomic_private_write(&output, &output.join("trajectory.json"), b"{}")
        .expect("absolute output file should write atomically");

    assert_eq!(
        std::fs::read(output.join("trajectory.json")).unwrap(),
        b"{}"
    );
}

#[test]
fn parent_traversal_is_rejected_before_creating_directories() {
    let temporary = tempfile::tempdir().unwrap();
    let output = temporary.path().join("missing").join("..").join("out");

    let error = create_private_dir_all(&output).unwrap_err();
    assert!(error.to_string().contains("contains unsafe traversal"));
    assert!(!temporary.path().join("missing").exists());
    assert!(!temporary.path().join("out").exists());
}

#[test]
fn relative_output_directory_is_resolved_from_working_directory() {
    assert_eq!(
        resolve_private_directory(Path::new("logs/nested")).unwrap(),
        std::env::current_dir().unwrap().join("logs/nested")
    );
}

#[cfg(windows)]
#[test]
fn windows_absolute_directories_preserve_their_anchor() {
    // Path parsing is tested without contacting a server or requiring an SMB share.
    for path in [
        r"\\server\share",
        r"\\server\share\",
        r"\\server\share\logs\nested",
        "//server/share",
        "//server/share/logs/nested",
        r"\\?\UNC\server\share",
        r"\\?\UNC\server\share\logs\nested",
        r"C:\",
        r"C:\logs\nested",
        "C:/logs/nested",
        r"\\?\C:\logs\nested",
    ] {
        let path = Path::new(path);
        assert!(path.is_absolute(), "{}", path.display());
        assert_eq!(resolve_private_directory(path).unwrap(), path);
    }
}

#[cfg(windows)]
#[test]
fn windows_parent_traversal_is_rejected() {
    for path in [
        r"\\server\share\..\outside",
        r"\\server\share\logs\..\outside",
        "//server/share/logs/../outside",
        r"\\?\UNC\server\share\logs\..\outside",
        r"C:\logs\..\outside",
        "C:/logs/../outside",
        r"\\?\C:\logs\..\outside",
    ] {
        let error = resolve_private_directory(Path::new(path)).unwrap_err();
        assert!(
            error.to_string().contains("contains unsafe traversal"),
            "{path}: {error}"
        );
    }
}
