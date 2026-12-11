pub mod device_certification;
pub mod native_diffusion_fixture;
pub mod oracle;

pub use device_certification::{
    CertificationArtifact, CertificationArtifactError, CertificationEnvironment, CertificationFact,
    CertificationMatrixRow, CertificationMemoryFact, CertificationPackageEvidence,
    CertificationPayload, CertificationProvenance, CertificationSignature, CertificationStatus,
    ContractEvidence, DeviceEvidence, PackageEvidence, SignedDeviceCertification,
};

pub use native_diffusion_fixture::{NativeDiffusionFixture, NativeDiffusionFixtureError};
pub use oracle::{
    FixtureBundle, OracleError, OracleFixture, OracleRecorder, ReleaseBoundaryPolicy,
    load_embedded_fixtures, load_release_boundary_policy, load_tensor_signature_resolution_fixture,
};

pub fn is_apple_double_metadata(path: &std::path::Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with("._"))
}

pub fn rust_source_before_test_module(source: &str) -> &str {
    let mut offset = 0;
    let mut lines = source.split_inclusive('\n').peekable();
    while let Some(line) = lines.next() {
        let configuration = line.trim();
        let is_test_configuration = configuration.starts_with("#[cfg(")
            && configuration.ends_with(")]")
            && configuration
                .split(|character: char| !character.is_ascii_alphanumeric() && character != '_')
                .any(|token| token == "test");
        if is_test_configuration
            && lines
                .peek()
                .is_some_and(|next| next.trim_start().starts_with("mod tests"))
        {
            return source.get(..offset).unwrap_or(source);
        }
        offset += line.len();
    }
    source
}

#[doc(hidden)]
pub fn install_worker_recovery_pause() -> anyhow::Result<()> {
    use sim_runtime::{AttemptEventKind, observe_execution_events_in_fixture};
    use std::{
        env,
        fs::OpenOptions,
        io::ErrorKind,
        path::Path,
        time::{Duration, Instant},
    };

    if let Some(node_id) = env::var_os("SIM_TEST_RECOVERY_PAUSE_NODE") {
        let node_id = node_id
            .into_string()
            .map_err(|_| anyhow::anyhow!("the fixture pause node ID must be UTF-8"))?;
        let await_exit_request = env::var_os("SIM_TEST_RECOVERY_AWAIT_EXIT").is_some();
        observe_execution_events_in_fixture(move |event| {
            if event.node_id.as_ref().map(|node_id| node_id.0.as_str()) != Some(node_id.as_str())
                || !matches!(
                    event.kind,
                    AttemptEventKind::Progress { .. } | AttemptEventKind::OutputPrepared { .. }
                )
            {
                return;
            }
            match OpenOptions::new()
                .create_new(true)
                .write(true)
                .open("recovery-pause")
            {
                Ok(marker) => {
                    drop(marker);
                    // The replacement inherits the launch configuration. The marker lets it
                    // execute the explicit retry without pausing at the same boundary.
                    if await_exit_request {
                        // The GPUI test confirms the phase over IPC before requesting the exit.
                        let deadline = Instant::now() + Duration::from_secs(30);
                        while Instant::now() < deadline {
                            match Path::new("recovery-exit").try_exists() {
                                Ok(true) => std::process::exit(71),
                                Ok(false) => std::thread::sleep(Duration::from_millis(10)),
                                Err(error) => {
                                    eprintln!("could not check fixture recovery exit: {error}");
                                    break;
                                }
                            }
                        }
                    } else {
                        std::thread::sleep(Duration::from_secs(30));
                    }
                }
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
                Err(error) => eprintln!("could not record fixture recovery pause: {error}"),
            }
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{is_apple_double_metadata, rust_source_before_test_module};

    #[test]
    fn apple_double_metadata_is_not_a_repository_source() {
        assert!(is_apple_double_metadata(std::path::Path::new(
            "._family.rs"
        )));
        assert!(!is_apple_double_metadata(std::path::Path::new("family.rs")));
        assert!(!is_apple_double_metadata(std::path::Path::new(
            ".family.rs"
        )));
    }

    #[test]
    fn production_source_projection_handles_indented_test_modules() {
        let source = "fn production() {}\n    #[cfg(test)]\n    mod tests {\n        fn helper() {}\n    }\n";
        assert_eq!(
            rust_source_before_test_module(source),
            "fn production() {}\n"
        );
        assert_eq!(
            rust_source_before_test_module("#[cfg(test)]\nfn helper() {}\nfn production() {}\n"),
            "#[cfg(test)]\nfn helper() {}\nfn production() {}\n"
        );
        assert_eq!(
            rust_source_before_test_module(
                "fn production() {}\n#[cfg(all(test, target_os = \"linux\"))]\nmod tests {}\n",
            ),
            "fn production() {}\n"
        );
    }
}
