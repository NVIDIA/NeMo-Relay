// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Binary checks against separately compiled, frozen interface generations.
extern crate nemo_relay_plugin_abi as abi;
#[path = "fixtures/behavior_host.rs"]
mod behavior;
/// Construct the invocation from this host's checked interface generation.
fn native_test_invocation(
    surface: abi::v1_0::Surface,
    value: abi::Json,
    context: abi::v1_0::Context,
) -> abi::v1_0::Invocation {
    abi::v1_0::Invocation {
        surface,
        name: "fixture".into(),
        value,
        tool_call_id: Some("call-id".into()),
        execution_context: None,
        context,
    }
}

use abi::{NativeApiVersion as Api, PluginDescriptor, bootstrap, validate_descriptor, xabi};
use std::path::PathBuf;

fn fixture_path(name: &str) -> PathBuf {
    let directory = std::env::var_os("NEMO_RELAY_TEST_NATIVE_ABI_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/native-abi-fixtures/debug")
        });
    let path = directory.join(format!(
        "{}nemo_relay_native_abi_fixture_{name}{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    ));
    assert!(
        path.is_file(),
        "{} is missing; run just build-native-abi-test-fixtures",
        path.display()
    );
    path
}
fn raw_fixture(name: &str) -> *const bootstrap::Bootstrap {
    let library = unsafe { xabi::ModuleHandle::load(fixture_path(name)) }.unwrap();
    let symbol = unsafe {
        library.get::<unsafe extern "C" fn() -> *const bootstrap::Bootstrap>(bootstrap::SYMBOL)
    }
    .unwrap();
    let raw = unsafe { symbol() };
    std::mem::forget(library);
    raw
}
fn fixture(name: &str) -> Result<(PluginDescriptor, &'static xabi::XabiManifest), String> {
    unsafe { bootstrap::check(raw_fixture(name)) }
}
fn assert_host_accepts(host: &str, name: &str) {
    let directory = fixture_path(name).parent().unwrap().to_owned();
    let host = directory.join(format!(
        "nemo-relay-native-abi-fixture-{host}{}",
        std::env::consts::EXE_SUFFIX
    ));
    let output = std::process::Command::new(host)
        .arg(fixture_path(name))
        .output()
        .expect("build the host fixture first");
    assert!(
        output.status.success(),
        "host failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}
/// Reject an incompatible invocation layout before factory creation.
#[test]
fn obsolete_development_v1_0_schema_is_rejected_before_factory_use() {
    let error = fixture("baseline").err().unwrap();
    assert!(error.contains("incompatible native contract"), "{error}");
    // The frozen old binary remains internally consistent with its frozen host.
    assert_host_accepts("future-host", "baseline");
}
#[test]
fn a_different_v1_1_schema_is_rejected_before_factory_use() {
    // This frozen fixture shares the v1.1 version number with the traffic
    // extension but was built against a different checked contract.
    let error = fixture("future").err().unwrap();
    assert!(error.contains("incompatible native contract"), "{error}");
    assert_host_accepts("future-host", "future");
}
/// Different package releases must load the same native contract without rebuilding its binary.
#[test]
fn package_release_versions_do_not_define_binary_compatibility() {
    // The independently built alternate package compiles the current SDK source,
    // so its native contract advances with this SDK, not its 9.x release number.
    let (descriptor, manifest) = fixture("package_next").unwrap();
    assert_eq!(descriptor.native_api, abi::NATIVE_API_VERSION);
    validate_descriptor(
        &descriptor,
        abi::NATIVE_API_VERSION,
        "fixture",
        abi::NATIVE_API_VERSION,
    )
    .unwrap();
    let factory = unsafe { bootstrap::factory(manifest) }.unwrap();
    behavior::assert_behavior(factory.create().unwrap());
    for plugin in ["current", "package_next"] {
        assert_host_accepts("package-next-host", plugin);
    }
}

#[test]
fn reject_different_major_and_obsolete_missing_module_contracts() {
    let error = fixture("major").err().unwrap();
    assert!(error.contains("requires native API v2.0"), "{error}");
    let error = fixture("missing").err().unwrap();
    assert!(error.contains("incompatible native contract"), "{error}");
}
/// Reject changes to method signatures or thread-safety requirements before factory construction.
#[test]
fn reject_changed_function_signature_and_marker_traits() {
    for name in ["signature", "marker"] {
        let error = fixture(name)
            .err()
            .expect("incompatible binary must fail before construction");
        assert!(
            error.contains("incompatible native contract"),
            "{name}: {error}"
        );
    }
}
/// A dependency generation difference alone must reject an otherwise identical contract.
#[test]
fn incompatible_dependency_generation_fails_before_module_discovery() {
    let raw = unsafe { &*raw_fixture("current_dependency") };
    let schema = unsafe { raw.schema.as_str() }.unwrap();
    assert_ne!(schema, bootstrap::schema());
    assert_eq!(
        schema.replacen(
            &format!("xabi-generation:{};", xabi::ABI_VERSION + 1),
            &format!("xabi-generation:{};", xabi::ABI_VERSION),
            1,
        ),
        bootstrap::schema(),
    );
    let error = fixture("current_dependency").err().unwrap();
    assert!(error.contains("dependency ABI"), "{error}");
}
#[test]
fn current_contract_requires_its_factory_module() {
    let (_, manifest) = fixture("current").unwrap();
    assert!(unsafe { bootstrap::factory(manifest) }.is_ok());
    let (_, missing) = fixture("current_missing").unwrap();
    let error = unsafe { bootstrap::factory(missing) }.err().unwrap();
    assert!(error.contains("missing required factory module"), "{error}");
}
#[test]
fn independent_loading_does_not_return_the_first_library_for_every_path() {
    let old = unsafe { &*raw_fixture("baseline") };
    let new = unsafe { &*raw_fixture("future") };
    assert_eq!((old.major, old.minor), (1, 0));
    assert_eq!((new.major, new.minor), (1, 1));
}

#[test]
fn changed_generated_field_offsets_fail_even_when_source_size_and_alignment_match() {
    let baseline = unsafe { &*raw_fixture("baseline") };
    let reordered = unsafe { &*raw_fixture("reordered") };
    let baseline_schema = unsafe { baseline.schema.as_str() }.unwrap();
    let reordered_schema = unsafe { reordered.schema.as_str() }.unwrap();
    // The macro invocations and Rust authoring declarations remain identical.
    assert_eq!(
        baseline_schema.split_once("\npointer:").unwrap().0,
        reordered_schema.split_once("\npointer:").unwrap().0,
    );
    let record = |schema: &str| {
        schema
            .split(';')
            .find(|entry| entry.starts_with("FieldWire:"))
            .unwrap()
            .to_owned()
    };
    assert_eq!(record(baseline_schema), record(reordered_schema));
    assert_ne!(baseline_schema, reordered_schema);
    let error = unsafe { bootstrap::check(reordered) }.err().unwrap();
    assert!(error.contains("incompatible native contract"), "{error}");
}

/// An old host rejects a new same-version binary before constructing its factory.
#[test]
fn current_v1_0_plugin_uses_standard_factory_and_old_host_refuses_changed_schema() {
    let (descriptor, manifest) = fixture("current").unwrap();
    assert_eq!(descriptor.native_api, Api::new(1, 0));
    let factory = unsafe { bootstrap::factory(manifest) }.unwrap();
    let plugin = factory.create().unwrap();
    assert!(plugin.allows_multiple_components());
    assert!(plugin.validate(abi::Json::Null).is_empty());
    behavior::assert_behavior(plugin);
    assert_host_accepts("baseline-host", "current");
}
