// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::ffi::OsString;
use std::sync::MutexGuard;

#[test]
fn signed_release_needs_valid_config_before_enable() {
    use base64::{Engine, engine::general_purpose::STANDARD};
    use ring::signature::{Ed25519KeyPair, KeyPair};

    let temp = tempfile::tempdir().unwrap();
    let _env = UserConfigEnv::set(&temp.path().join("config"));
    let key = Ed25519KeyPair::from_seed_unchecked(&[47; 32]).unwrap();
    let sign = |bytes: &[u8]| format!("ed25519:{}", STANDARD.encode(key.sign(bytes)));
    let config = config_path(ConfigurationScope::User).unwrap();
    fs::create_dir_all(config.parent().unwrap()).unwrap();
    let initial_config = format!(
        "[plugins.policy.defaults]\nattestation = \"signature_required\"\ntrusted_public_keys = [\"ed25519:{}\"]\n",
        STANDARD.encode(key.public_key())
    );
    fs::write(&config, &initial_config).unwrap();

    let bundle = temp.path().join("bundle");
    fs::create_dir(&bundle).unwrap();
    let artifact = b"#!/bin/sh\nexit 0\n";
    let (filename, runtime, entrypoint) = ("worker.sh", "command", "worker.sh");
    fs::write(
        bundle.join("config.schema.json"),
        r#"{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","required":["endpoint"],"properties":{"endpoint":{"type":"string"}}}"#,
    )
    .unwrap();
    let artifact_path = bundle.join(filename);
    fs::write(&artifact_path, artifact).unwrap();
    let pin = format!("sha256:{}", sha256_file(&artifact_path).unwrap());
    fs::write(bundle.join("worker.sig"), sign(artifact)).unwrap();
    fs::write(
        bundle.join("relay-plugin.toml"),
        format!(
            r#"
manifest_version = 1
[plugin]
id = "tests.release_config"
kind = "worker"
[compat]
relay = ">=1.0.0,<2.0"
worker_protocol = "nvidia.nemo.relay.worker.v1"
[defaults]
enabled = false
[capabilities]
items = ["plugin_worker", "config_schema"]
[source]
manifest_root = "."
artifact = "{filename}"
[integrity]
sha256 = "{pin}"
signature = "worker.sig"
[load]
runtime = "{runtime}"
entrypoint = "{entrypoint}"
[config_schema]
path = "config.schema.json"
"#
        ),
    )
    .unwrap();

    let tag = "sample-0.1.0";
    let platform = platform().unwrap();
    let asset = format!("{tag}-{platform}.tar.gz");
    let archive = temp.path().join(&asset);
    let encoder = flate2::write::GzEncoder::new(
        File::create(&archive).unwrap(),
        flate2::Compression::default(),
    );
    let mut builder = tar::Builder::new(encoder);
    builder.append_dir_all("sample", &bundle).unwrap();
    builder.into_inner().unwrap().finish().unwrap();
    let digest = sha256_file(&archive).unwrap();
    fs::write(
        temp.path().join(format!("{asset}.sha256")),
        format!("{digest}  {asset}\n"),
    )
    .unwrap();
    let metadata = serde_json::json!({
        "name": "sample", "version": "0.1.0", "platform": platform, "sha256": digest, "verified": true,
    });
    fs::write(
        temp.path().join(format!("{asset}.json")),
        serde_json::to_vec(&metadata).unwrap(),
    )
    .unwrap();
    let runner = FakeGh {
        assets: temp.path().into(),
        tag: tag.into(),
        asset,
        release_override: None,
    };
    let server = GatewayOverrides::default();
    let error = install_with_runner(
        format!("github:example/plugins@{tag}"),
        ConfigurationScope::User,
        false,
        &server,
        &runner,
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("Installed and registered 'tests.release_config' disabled"),
        "{error}"
    );
    assert!(
        error.contains("\"endpoint\" is a required property"),
        "{error}"
    );

    let record = || {
        find_record_by_id(
            &load_scoped_registries(None).unwrap(),
            "tests.release_config",
        )
        .unwrap()
        .unwrap()
    };
    assert!(!record().record.spec.enabled);
    let declaration = fs::read_to_string(&config).unwrap();
    fs::write(
        &config,
        format!("{declaration}\n[plugins.dynamic.config]\nendpoint = 'https://example.com'\n"),
    )
    .unwrap();
    enable(
        PluginsEnableRequest {
            id: "tests.release_config".into(),
        },
        &server,
    )
    .unwrap();
    assert!(record().record.spec.enabled);
}

#[test]
fn source_parser_requires_an_exact_safe_tag() {
    let parsed = GithubSource::parse("github:NVIDIA/NeMo-Relay-Plugins@sample-0.1.0").unwrap();
    assert_eq!(parsed.repo, "NVIDIA/NeMo-Relay-Plugins");
    assert_eq!(parsed.tag, "sample-0.1.0");
    for invalid in [
        "github:NVIDIA/repo",
        "github:NVIDIA/repo@",
        "github:NVIDIA/../repo@tag",
        "github:NVIDIA/repo@--help",
        "https://github.com/NVIDIA/repo",
    ] {
        assert!(GithubSource::parse(invalid).is_err(), "{invalid}");
    }
}

#[test]
fn release_asset_selection_detects_format_and_rejects_ambiguity() {
    let tag = "sample-0.1.0";
    let platform = "linux-x86_64";
    let mut release = Release {
        tag_name: tag.into(),
        is_draft: false,
        assets: vec![ReleaseAsset {
            name: format!("{tag}-{platform}.zip"),
        }],
    };
    assert_eq!(
        select_archive_asset(&release, tag, platform).unwrap(),
        format!("{tag}-{platform}.zip")
    );
    release.assets[0].name = format!("{tag}-{platform}.tar.gz");
    assert_eq!(
        select_archive_asset(&release, tag, platform).unwrap(),
        format!("{tag}-{platform}.tar.gz")
    );
    release.assets.push(ReleaseAsset {
        name: format!("{tag}-{platform}.zip"),
    });
    assert!(select_archive_asset(&release, tag, platform).is_err());
}

#[test]
fn linux_release_asset_selection_matches_cli_libc_and_architecture() {
    let tag = "sample-0.1.0";
    let mut release = Release {
        tag_name: tag.into(),
        is_draft: false,
        assets: [
            "linux-x86_64",
            "linux-arm64",
            "linux-musl-x86_64",
            "linux-musl-arm64",
        ]
        .into_iter()
        .map(|platform| ReleaseAsset {
            name: format!("{tag}-{platform}.tar.gz"),
        })
        .collect(),
    };
    for (arch, musl, expected) in [
        ("x86_64", false, "sample-0.1.0-linux-x86_64.tar.gz"),
        ("aarch64", false, "sample-0.1.0-linux-arm64.tar.gz"),
        ("x86_64", true, "sample-0.1.0-linux-musl-x86_64.tar.gz"),
        ("aarch64", true, "sample-0.1.0-linux-musl-arm64.tar.gz"),
    ] {
        let platform = platform_for("linux", arch, musl).unwrap();
        assert_eq!(
            select_archive_asset(&release, tag, platform).unwrap(),
            expected
        );
    }
    release
        .assets
        .retain(|asset| !asset.name.contains("-musl-"));
    for arch in ["x86_64", "aarch64"] {
        let platform = platform_for("linux", arch, true).unwrap();
        assert!(select_archive_asset(&release, tag, platform).is_err());
    }
    assert!(platform_for("linux", "riscv64", true).is_err());
}

#[cfg(unix)]
#[test]
fn global_bundle_permissions_expose_final_bundle_but_keep_staging_private() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("system").join("plugins.toml");
    fs::create_dir(config.parent().unwrap()).unwrap();
    fs::set_permissions(config.parent().unwrap(), fs::Permissions::from_mode(0o700)).unwrap();
    ensure_global_config_directory(&config).unwrap();
    assert_eq!(
        fs::metadata(config.parent().unwrap())
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o755
    );
    let managed = config.parent().unwrap().join("installed-plugins");
    let final_dir = managed.join("final");
    let payload = final_dir.join("payload");
    let bundle = payload.join("bundle");
    let staging = managed.join(".staging-private");
    fs::create_dir_all(&bundle).unwrap();
    fs::create_dir(&staging).unwrap();
    fs::write(final_dir.join(RECEIPT), b"receipt").unwrap();
    for directory in [&managed, &final_dir, &bundle, &staging] {
        fs::set_permissions(directory, fs::Permissions::from_mode(0o700)).unwrap();
    }
    make_global_bundle_readable(&managed, &final_dir).unwrap();
    for directory in [&managed, &final_dir, &payload, &bundle] {
        assert_eq!(
            fs::metadata(directory).unwrap().permissions().mode() & 0o777,
            0o755
        );
    }
    assert_eq!(
        fs::metadata(&staging).unwrap().permissions().mode() & 0o777,
        0o700
    );
    assert_eq!(
        fs::metadata(final_dir.join(RECEIPT))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o644
    );
}

#[cfg(unix)]
#[test]
fn global_registry_saves_are_readable_even_if_prior_state_was_private() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().unwrap();
    let scope = ScopedRegistry {
        scope: RegistryScope::Global,
        plugins_toml_path: temp.path().join("plugins.toml"),
        state_path: temp.path().join(".dynamic-plugins.json"),
        registry: nemo_relay_plugin_host::dynamic::DynamicPluginRegistry::new(),
    };
    scope.save().unwrap();
    assert_eq!(
        fs::metadata(&scope.state_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o644
    );
    fs::set_permissions(&scope.state_path, fs::Permissions::from_mode(0o600)).unwrap();
    scope.save().unwrap();
    assert_eq!(
        fs::metadata(&scope.state_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o644
    );
}

#[cfg(unix)]
#[test]
fn global_python_environment_permissions_leave_symlinks_and_attestation_digest_intact() {
    use std::os::unix::fs::{PermissionsExt, symlink};

    let temp = tempfile::tempdir().unwrap();
    let _config = UserConfigEnv::set(&temp.path().join("installing-user"));
    let system = temp.path().join("system");
    fs::create_dir(&system).unwrap();
    fs::set_permissions(&system, fs::Permissions::from_mode(0o755)).unwrap();
    let parent = system.join(".dynamic-plugin-environments");
    let environment = parent.join("plugin");
    let bin = environment.join("bin");
    let lib = environment.join("lib");
    fs::create_dir_all(&bin).unwrap();
    fs::create_dir(&lib).unwrap();
    let python = bin.join("python");
    let module = lib.join("module.py");
    let outside = temp.path().join("outside");
    fs::write(&python, b"executable").unwrap();
    fs::write(&module, b"module").unwrap();
    fs::write(&outside, b"outside").unwrap();
    symlink(&outside, environment.join("linked-file")).unwrap();
    for directory in [&parent, &environment, &bin, &lib] {
        fs::set_permissions(directory, fs::Permissions::from_mode(0o700)).unwrap();
    }
    fs::set_permissions(&python, fs::Permissions::from_mode(0o700)).unwrap();
    for file in [&module, &outside] {
        fs::set_permissions(file, fs::Permissions::from_mode(0o600)).unwrap();
    }

    let source_digest = "a".repeat(64);
    super::super::environment::write_environment_attestation(&environment, &source_digest).unwrap();
    let attestation = environment.join(ENVIRONMENT_ATTESTATION_FILE);
    let key = environment.join(".nemo-relay-environment.key");
    fs::set_permissions(&key, fs::Permissions::from_mode(0o600)).unwrap();
    let digest = super::super::environment::environment_tree_digest(&environment).unwrap();
    make_global_environment_readable(&environment).unwrap();
    assert_eq!(
        super::super::environment::environment_tree_digest(&environment).unwrap(),
        digest
    );
    for directory in [&parent, &environment, &bin, &lib] {
        assert_eq!(
            fs::metadata(directory).unwrap().permissions().mode() & 0o777,
            0o755
        );
    }
    assert_eq!(
        fs::metadata(&python).unwrap().permissions().mode() & 0o777,
        0o755
    );
    assert_eq!(
        fs::metadata(&module).unwrap().permissions().mode() & 0o777,
        0o644
    );
    for file in [&attestation, &key] {
        assert_eq!(
            fs::metadata(file).unwrap().permissions().mode() & 0o777,
            0o644
        );
    }
    unsafe {
        std::env::set_var("XDG_CONFIG_HOME", temp.path().join("another-user"));
    }
    assert_eq!(
        super::super::environment::verify_environment_attestation(&environment, &source_digest)
            .unwrap(),
        digest
    );
    assert_eq!(
        fs::metadata(&outside).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert!(
        fs::symlink_metadata(environment.join("linked-file"))
            .unwrap()
            .file_type()
            .is_symlink()
    );
}

#[test]
fn extraction_rejects_unsafe_members() {
    let temp = tempfile::tempdir().unwrap();
    let mut budget = ExtractBudget {
        entries: 0,
        bytes: 0,
        seen: HashSet::new(),
        root: None,
    };
    assert!(
        budget
            .destination(temp.path(), Path::new("bundle/../escape"), 0)
            .is_err()
    );
    assert!(
        budget
            .destination(temp.path(), Path::new("/absolute"), 0)
            .is_err()
    );
    assert!(
        budget
            .destination(temp.path(), Path::new("bundle\\escape"), 0)
            .is_err()
    );
    assert!(!temp.path().join("escape").exists());
    budget
        .destination(temp.path(), Path::new("bundle/first"), 0)
        .unwrap();
    assert!(
        budget
            .destination(temp.path(), Path::new("other/second"), 0)
            .unwrap_err()
            .to_string()
            .contains("multiple bundle roots")
    );
}

#[test]
fn extraction_rejects_links_and_special_files() {
    use std::io::Write;

    let temp = tempfile::tempdir().unwrap();
    for kind in [tar::EntryType::Symlink, tar::EntryType::Link] {
        let archive = temp.path().join(format!("link-{}.tar.gz", kind.as_byte()));
        let encoder = flate2::write::GzEncoder::new(
            File::create(&archive).unwrap(),
            flate2::Compression::default(),
        );
        let mut builder = tar::Builder::new(encoder);
        let mut header = tar::Header::new_gnu();
        header.set_entry_type(kind);
        header.set_size(0);
        builder
            .append_link(&mut header, "sample/link", "target")
            .unwrap();
        builder.into_inner().unwrap().finish().unwrap();
        assert!(
            extract_archive(&archive, &temp.path().join("out"))
                .unwrap_err()
                .to_string()
                .contains("links and special files")
        );
    }

    let archive = temp.path().join("special.tar.gz");
    let encoder = flate2::write::GzEncoder::new(
        File::create(&archive).unwrap(),
        flate2::Compression::default(),
    );
    let mut builder = tar::Builder::new(encoder);
    let mut header = tar::Header::new_gnu();
    header.set_entry_type(tar::EntryType::Block);
    header.set_size(0);
    builder
        .append_data(&mut header, "sample/device", std::io::empty())
        .unwrap();
    builder.into_inner().unwrap().finish().unwrap();
    assert!(
        extract_archive(&archive, &temp.path().join("out"))
            .unwrap_err()
            .to_string()
            .contains("links and special files")
    );

    let archive = temp.path().join("link.zip");
    let mut writer = zip::ZipWriter::new(File::create(&archive).unwrap());
    writer
        .add_symlink(
            "sample/link",
            "target",
            zip::write::SimpleFileOptions::default(),
        )
        .unwrap();
    writer.finish().unwrap().flush().unwrap();
    assert!(
        extract_archive(&archive, &temp.path().join("out"))
            .unwrap_err()
            .to_string()
            .contains("links and special files")
    );
}

#[test]
fn extraction_rejects_member_size_mismatch() {
    let temp = tempfile::tempdir().unwrap();
    for (data, expected) in [(b"short".as_slice(), 6), (b"longer".as_slice(), 5)] {
        let mut reader = std::io::Cursor::new(data);
        assert!(
            write_bounded(&mut reader, &temp.path().join("member"), expected)
                .unwrap_err()
                .to_string()
                .contains("archive member size mismatch")
        );
    }
}

#[test]
fn uninstall_rejects_a_manifest_reference_in_another_scope() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("installed-plugins").join("managed");
    let manifest = root
        .join("payload")
        .join("bundle")
        .join("relay-plugin.toml");
    fs::create_dir_all(manifest.parent().unwrap()).unwrap();
    fs::write(&manifest, "manifest_version = 1\n").unwrap();
    let other_config = temp.path().join("other").join("plugins.toml");
    fs::create_dir_all(other_config.parent().unwrap()).unwrap();
    fs::write(
        &other_config,
        format!(
            "[[plugins.dynamic]]\nmanifest = {}\n",
            toml::Value::String(manifest.display().to_string())
        ),
    )
    .unwrap();

    let error =
        reject_other_scope_references(&root, &fs::canonicalize(&root).unwrap(), &other_config, &[])
            .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("still references this managed bundle")
    );
    assert!(manifest.exists());
    assert!(
        fs::read_to_string(&other_config)
            .unwrap()
            .contains("relay-plugin.toml")
    );
}

#[cfg(unix)]
#[test]
fn uninstall_preserves_bundle_when_other_scope_registry_is_unreadable() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().unwrap();
    let _env = UserConfigEnv::set(&temp.path().join("config"));
    let id = "tests.unreadable_other_scope";
    let config = config_path(ConfigurationScope::User).unwrap();
    let root = managed_root(&config).unwrap().join(id_key(id));
    fs::create_dir_all(&root).unwrap();
    let receipt = ManagedReceipt {
        schema_version: 1,
        plugin_id: id.into(),
        scope: "user".into(),
        source: "fixture:sample@0.1.0".into(),
        tag: "sample-0.1.0".into(),
        asset: "sample.tar.gz".into(),
        sha256: "digest".into(),
        owned_directory: root.display().to_string(),
    };
    fs::write(root.join(RECEIPT), serde_json::to_vec(&receipt).unwrap()).unwrap();

    let global_config = global_plugin_config_path();
    fs::create_dir_all(global_config.parent().unwrap()).unwrap();
    let global_state = global_config.with_file_name(".dynamic-plugins.json");
    ScopedRegistry {
        scope: RegistryScope::Global,
        plugins_toml_path: global_config,
        state_path: global_state.clone(),
        registry: nemo_relay_plugin_host::dynamic::DynamicPluginRegistry::new(),
    }
    .save()
    .unwrap();
    fs::set_permissions(&global_state, fs::Permissions::from_mode(0o000)).unwrap();

    let read_result = fs::read(&global_state);
    if let Err(permission_error) = read_result {
        assert_eq!(permission_error.kind(), io::ErrorKind::PermissionDenied);
        let result = uninstall(
            id.into(),
            ConfigurationScope::User,
            &GatewayOverrides::default(),
        );
        fs::set_permissions(&global_state, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(
            matches!(result, Err(CliError::Io(error)) if error.kind() == io::ErrorKind::PermissionDenied)
        );
        assert!(root.join(RECEIPT).exists());
    } else {
        fs::set_permissions(&global_state, fs::Permissions::from_mode(0o644)).unwrap();
    }
}

#[test]
fn zip_extraction_keeps_one_bundle_root() {
    use std::io::Write;
    let temp = tempfile::tempdir().unwrap();
    let archive = temp.path().join("sample.zip");
    let mut writer = zip::ZipWriter::new(File::create(&archive).unwrap());
    let options = zip::write::SimpleFileOptions::default();
    writer
        .start_file("sample/relay-plugin.toml", options)
        .unwrap();
    writer.write_all(b"manifest_version = 1\n").unwrap();
    writer.finish().unwrap();
    let bundle = extract_archive(&archive, &temp.path().join("out")).unwrap();
    assert_eq!(
        fs::read(bundle.join("relay-plugin.toml")).unwrap(),
        b"manifest_version = 1\n"
    );
}

struct FakeGh {
    assets: PathBuf,
    tag: String,
    asset: String,
    release_override: Option<serde_json::Value>,
}

impl GithubRunner for FakeGh {
    fn run(&self, args: &[&str]) -> Result<Vec<u8>, CliError> {
        match args.get(1).copied() {
            Some("view") => Ok(
                serde_json::to_vec(&self.release_override.clone().unwrap_or_else(|| {
                    serde_json::json!({
                        "tagName": self.tag, "isDraft": false,
                        "assets": [
                            {"name": self.asset},
                            {"name": format!("{}.sha256", self.asset)},
                            {"name": format!("{}.json", self.asset)}
                        ]
                    })
                }))
                .unwrap(),
            ),
            Some("download") => {
                let dir = args
                    .windows(2)
                    .find(|pair| pair[0] == "--dir")
                    .map(|pair| pair[1])
                    .unwrap();
                for suffix in ["", ".sha256", ".json"] {
                    fs::copy(
                        self.assets.join(format!("{}{}", self.asset, suffix)),
                        Path::new(dir).join(format!("{}{}", self.asset, suffix)),
                    )?;
                }
                Ok(Vec::new())
            }
            _ => Err(error("unexpected gh command")),
        }
    }
}

#[test]
fn fake_github_release_rejects_invalid_release_and_metadata() {
    let temp = tempfile::tempdir().unwrap();
    let tag = "sample-0.1.0";
    let asset = format!("{tag}-{}.zip", platform().unwrap());
    let archive = temp.path().join(&asset);
    fs::write(&archive, b"archive bytes").unwrap();
    let digest = sha256_file(&archive).unwrap();
    fs::write(
        temp.path().join(format!("{asset}.sha256")),
        format!("{digest}  {asset}\n"),
    )
    .unwrap();
    let valid_metadata = serde_json::json!({
        "name": "sample", "version": "0.1.0", "platform": platform().unwrap(),
        "sha256": digest, "verified": true
    });
    let metadata_path = temp.path().join(format!("{asset}.json"));
    fs::write(&metadata_path, serde_json::to_vec(&valid_metadata).unwrap()).unwrap();
    let mut runner = FakeGh {
        assets: temp.path().to_path_buf(),
        tag: tag.into(),
        asset: asset.clone(),
        release_override: None,
    };
    let fetch = |runner: &FakeGh| {
        let download = tempfile::tempdir().unwrap();
        GithubRelease {
            source: GithubSource::parse(&format!("github:NVIDIA/repo@{tag}")).unwrap(),
            runner,
        }
        .fetch(download.path())
    };

    for release in [
        serde_json::json!({
            "tagName": tag, "isDraft": true,
            "assets": [{"name": asset}]
        }),
        serde_json::json!({
            "tagName": "other-0.1.0", "isDraft": false,
            "assets": [{"name": asset}]
        }),
        serde_json::json!({
            "tagName": tag, "isDraft": false,
            "assets": [
                {"name": asset},
                {"name": format!("{asset}.sha256")},
                {"name": format!("{asset}.sha256")},
                {"name": format!("{asset}.json")}
            ]
        }),
    ] {
        runner.release_override = Some(release);
        assert!(fetch(&runner).is_err());
    }
    runner.release_override = None;

    for (field, replacement) in [
        ("platform", serde_json::json!("wrong-platform")),
        ("sha256", serde_json::json!("wrong-digest")),
        ("verified", serde_json::json!(false)),
    ] {
        let mut metadata = valid_metadata.clone();
        metadata[field] = replacement;
        fs::write(&metadata_path, serde_json::to_vec(&metadata).unwrap()).unwrap();
        assert!(
            fetch(&runner)
                .err()
                .unwrap()
                .to_string()
                .contains("release metadata does not match")
        );
    }
}

struct FakeBundleSource<'a> {
    archive: &'a Path,
}

impl BundleSource for FakeBundleSource<'_> {
    fn fetch(&self, download: &Path) -> Result<VerifiedBundle, CliError> {
        let archive = download.join("fixture.tar.gz");
        fs::copy(self.archive, &archive)?;
        Ok(VerifiedBundle {
            sha256: sha256_file(&archive)?,
            archive,
            asset: "fixture.tar.gz".into(),
            tag: "fixture-0.1.0".into(),
        })
    }
}

struct UserConfigEnv {
    _cwd: crate::test_support::CwdTestScope,
    _lock: MutexGuard<'static, ()>,
    previous: Option<OsString>,
    previous_system: Option<PathBuf>,
    previous_system_env: Option<OsString>,
    previous_skip: Option<OsString>,
}

impl UserConfigEnv {
    fn set(dir: &Path) -> Self {
        let cwd = crate::test_support::CwdTestScope::locked();
        let lock = crate::test_support::ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let previous = std::env::var_os("XDG_CONFIG_HOME");
        let previous_system_env = std::env::var_os("NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR");
        let previous_skip = std::env::var_os("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG");
        let previous_system =
            crate::configuration::set_test_system_config_dir(Some(dir.join("system")));
        unsafe {
            std::env::set_var("XDG_CONFIG_HOME", dir);
            std::env::set_var("NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR", dir.join("system"));
            std::env::remove_var("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG");
        }
        Self {
            _cwd: cwd,
            _lock: lock,
            previous,
            previous_system,
            previous_system_env,
            previous_skip,
        }
    }
}

impl Drop for UserConfigEnv {
    fn drop(&mut self) {
        crate::configuration::set_test_system_config_dir(self.previous_system.take());
        unsafe {
            if let Some(previous) = &self.previous_system_env {
                std::env::set_var("NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR", previous);
            } else {
                std::env::remove_var("NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR");
            }
            if let Some(previous) = &self.previous_skip {
                std::env::set_var("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", previous);
            }
            if let Some(previous) = &self.previous {
                std::env::set_var("XDG_CONFIG_HOME", previous);
            } else {
                std::env::remove_var("XDG_CONFIG_HOME");
            }
        }
    }
}

#[test]
fn fake_github_release_installs_disabled_and_uninstalls_after_remove() {
    let temp = tempfile::tempdir().unwrap();
    let _env = UserConfigEnv::set(&temp.path().join("config"));
    let bundle = temp.path().join("bundle");
    fs::create_dir_all(&bundle).unwrap();
    let artifact = b"#!/bin/sh\nexit 0\n";
    fs::write(bundle.join("worker.sh"), artifact).unwrap();
    let artifact_digest = Sha256::digest(artifact)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    fs::write(
        bundle.join("relay-plugin.toml"),
        format!(
            r#"
manifest_version = 1
[plugin]
id = "tests.github_install"
kind = "worker"
[compat]
relay = ">=1.0.0,<2.0"
worker_protocol = "nvidia.nemo.relay.worker.v1"
[defaults]
enabled = false
[capabilities]
items = ["plugin_worker"]
[source]
artifact = "worker.sh"
[integrity]
sha256 = "sha256:{artifact_digest}"
[load]
runtime = "command"
entrypoint = "worker.sh"
"#
        ),
    )
    .unwrap();
    let mut authored = DynamicPluginManifest::parse_toml(
        &fs::read_to_string(bundle.join("relay-plugin.toml")).unwrap(),
    )
    .unwrap();
    validate_bundle_paths(&authored, &bundle).unwrap();
    authored.source.as_mut().unwrap().artifact = Some("../outside".into());
    assert!(validate_bundle_paths(&authored, &bundle).is_err());
    authored.compat.relay = Some(">=999.0.0".into());
    assert!(check_relay_version(&authored).is_err());
    let tag = "sample-0.1.0";
    let asset = format!("{tag}-{}.tar.gz", platform().unwrap());
    let archive = temp.path().join(&asset);
    let encoder = flate2::write::GzEncoder::new(
        File::create(&archive).unwrap(),
        flate2::Compression::default(),
    );
    let mut builder = tar::Builder::new(encoder);
    builder.append_dir_all("sample", &bundle).unwrap();
    builder.into_inner().unwrap().finish().unwrap();
    let digest = sha256_file(&archive).unwrap();
    fs::write(
        temp.path().join(format!("{asset}.sha256")),
        format!("{digest}  {asset}\r\n"),
    )
    .unwrap();
    fs::write(temp.path().join(format!("{asset}.json")), serde_json::to_vec(&serde_json::json!({
        "name":"sample", "version":"0.1.0", "platform":platform().unwrap(), "sha256":digest, "verified":true
    })).unwrap()).unwrap();
    let runner = FakeGh {
        assets: temp.path().to_path_buf(),
        tag: tag.into(),
        asset,
        release_override: None,
    };
    let server = GatewayOverrides::default();
    install_with_runner(
        format!("github:NVIDIA/NeMo-Relay-Plugins@{tag}"),
        ConfigurationScope::User,
        true,
        &server,
        &runner,
    )
    .unwrap();
    let scopes = load_scoped_registries(None).unwrap();
    let record = find_record_by_id(&scopes, "tests.github_install")
        .unwrap()
        .unwrap();
    assert!(!record.record.spec.enabled);
    assert_eq!(
        record.record.status.validation.integrity,
        DynamicPluginCheckState::Valid
    );
    assert_eq!(
        record.record.status.validation.authenticity,
        DynamicPluginCheckState::Invalid
    );
    assert!(receipt_for(&record).is_some());
    let other_config = temp.path().join("other").join("plugins.toml");
    let other_scope = ScopedRegistry {
        scope: RegistryScope::Global,
        plugins_toml_path: other_config.clone(),
        state_path: temp.path().join("other").join(".dynamic-plugins.json"),
        registry: nemo_relay_plugin_host::dynamic::DynamicPluginRegistry::from_records(vec![
            record.record.clone(),
        ])
        .unwrap(),
    };
    let root = managed_root(&record.plugins_toml_path)
        .unwrap()
        .join(id_key("tests.github_install"));
    let error = reject_other_scope_references(
        &root,
        &fs::canonicalize(&root).unwrap(),
        &other_config,
        &[other_scope],
    )
    .unwrap_err();
    assert!(error.to_string().contains("live registry record"));
    assert!(root.exists());
    remove_scoped(
        PluginsRemoveRequest {
            id: "tests.github_install".into(),
        },
        ConfigurationScope::User,
        &server,
    )
    .unwrap();
    uninstall(
        "tests.github_install".into(),
        ConfigurationScope::Default,
        &server,
    )
    .unwrap();
    assert!(receipt_for(&record).is_none());

    let checksum_path = temp.path().join(format!("{}.sha256", runner.asset));
    let checksum_line = format!("{digest}  {}", runner.asset);
    for (case, checksum) in [
        ("malformed checksum", "bad checksum\n".into()),
        ("extra terminator", format!("{checksum_line}\r\n\n")),
        ("missing terminator", checksum_line.clone()),
        ("wrong asset", format!("{digest}  other.tar.gz\n")),
    ] {
        fs::write(&checksum_path, checksum).unwrap();
        let checksum_error = install_with_runner(
            format!("github:NVIDIA/NeMo-Relay-Plugins@{tag}"),
            ConfigurationScope::User,
            true,
            &server,
            &runner,
        )
        .expect_err(case);
        assert!(
            checksum_error.to_string().contains("checksum mismatch"),
            "{case}: {checksum_error}"
        );
    }
    assert!(
        !managed_root(&config_path(ConfigurationScope::User).unwrap())
            .unwrap()
            .join(id_key("tests.github_install"))
            .exists()
    );

    fs::write(&checksum_path, format!("{checksum_line}\n")).unwrap();
    assert_unsigned_activation_is_blocked(tag, &runner, &server);

    install_from_source(
        "fixture:sample@0.1.0".into(),
        ConfigurationScope::User,
        true,
        &server,
        &FakeBundleSource { archive: &archive },
    )
    .unwrap();
    let scopes = load_scoped_registries(None).unwrap();
    let record = find_record_by_id(&scopes, "tests.github_install")
        .unwrap()
        .unwrap();
    let receipt = receipt_for(&record).unwrap();
    assert_eq!(receipt.source, "fixture:sample@0.1.0");
    assert_eq!(receipt.tag, "fixture-0.1.0");
    assert!(
        fs::read_to_string(&record.plugins_toml_path)
            .unwrap()
            .contains("relay-plugin.toml")
    );
    let environment = record
        .state_path
        .parent()
        .unwrap()
        .join(MANAGED_ENVIRONMENTS_DIR)
        .join(id_key("tests.github_install"));
    fs::create_dir_all(&environment).unwrap();
    fs::remove_file(&record.state_path).unwrap();
    fs::remove_file(record.record.source.manifest_ref.as_ref().unwrap()).unwrap();
    uninstall(
        "tests.github_install".into(),
        ConfigurationScope::User,
        &server,
    )
    .unwrap();
    assert!(
        !fs::read_to_string(&record.plugins_toml_path)
            .unwrap()
            .contains("relay-plugin.toml")
    );
    assert!(!environment.exists());
}

fn assert_unsigned_activation_is_blocked(tag: &str, runner: &FakeGh, server: &GatewayOverrides) {
    let activation_error = install_with_runner(
        format!("github:NVIDIA/NeMo-Relay-Plugins@{tag}"),
        ConfigurationScope::User,
        false,
        server,
        runner,
    )
    .unwrap_err();
    assert!(
        activation_error
            .to_string()
            .contains("Installed and registered")
    );
    let scopes = load_scoped_registries(None).unwrap();
    let record = find_record_by_id(&scopes, "tests.github_install")
        .unwrap()
        .unwrap();
    assert!(!record.record.spec.enabled);
    let enable_error = enable(
        PluginsEnableRequest {
            id: "tests.github_install".into(),
        },
        server,
    )
    .unwrap_err();
    assert!(enable_error.to_string().contains("signature"));
    let scopes = load_scoped_registries(None).unwrap();
    assert!(
        !find_record_by_id(&scopes, "tests.github_install")
            .unwrap()
            .unwrap()
            .record
            .spec
            .enabled
    );
    uninstall(
        "tests.github_install".into(),
        ConfigurationScope::User,
        server,
    )
    .unwrap();
}
