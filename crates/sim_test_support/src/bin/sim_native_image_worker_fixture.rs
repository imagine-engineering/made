use sim_runtime::PluginAuthorizationVerifier;
use std::env;

const DEFAULT_WORKER_MEMORY_LIMIT_BYTES: u64 = 8 * 1024 * 1024 * 1024;

fn main() -> anyhow::Result<()> {
    let (memory_limit_bytes, authorization_verifier) = parse_arguments()?;
    sim_test_support::install_worker_recovery_pause()?;
    smol::block_on(sim_worker::run_worker_process_with_authorization_verifier(
        memory_limit_bytes,
        authorization_verifier,
    ))
}

fn parse_arguments() -> anyhow::Result<(u64, Option<PluginAuthorizationVerifier>)> {
    let mut memory_limit_bytes = DEFAULT_WORKER_MEMORY_LIMIT_BYTES;
    let mut authorization_verifier = None;
    let mut backend_seen = false;
    let mut arguments = env::args_os().skip(1);
    while let Some(argument) = arguments.next() {
        if argument == "--backend" {
            let backend = arguments
                .next()
                .ok_or_else(|| anyhow::anyhow!("--backend requires a value"))?;
            if backend_seen || backend != "cpu" {
                return Err(anyhow::anyhow!(
                    "native image fixture requires exactly one CPU backend selection"
                ));
            }
            backend_seen = true;
            continue;
        }
        if argument == "--plugin-authorization-verification-key" {
            anyhow::ensure!(
                authorization_verifier.is_none(),
                "duplicate authorization verifier"
            );
            let value = arguments.next().ok_or_else(|| {
                anyhow::anyhow!("--plugin-authorization-verification-key requires a value")
            })?;
            let value = value
                .to_str()
                .ok_or_else(|| anyhow::anyhow!("the authorization verifier must be UTF-8"))?;
            authorization_verifier = Some(PluginAuthorizationVerifier::from_token(value)?);
            continue;
        }
        if argument != "--memory-limit-bytes" {
            return Err(anyhow::anyhow!("unknown native image worker argument"));
        }
        let value = arguments
            .next()
            .ok_or_else(|| anyhow::anyhow!("--memory-limit-bytes requires a value"))?;
        let value = value
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("memory limit must be UTF-8 decimal bytes"))?;
        memory_limit_bytes = value
            .parse::<u64>()
            .map_err(|error| anyhow::anyhow!("invalid worker memory limit: {error}"))?;
    }
    if !backend_seen {
        return Err(anyhow::anyhow!(
            "native image fixture requires an explicit CPU backend selection"
        ));
    }
    Ok((memory_limit_bytes, authorization_verifier))
}
