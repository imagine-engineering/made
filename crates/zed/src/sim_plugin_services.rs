#[cfg(not(test))]
use futures::AsyncReadExt as _;
#[cfg(not(test))]
use gpui::App;
use gpui::BackgroundExecutor;
#[cfg(not(test))]
use http_client::{AsyncBody, HttpClient, Request, http};
use sim_model::{ModelStore, ParserLimits};
use sim_plugin_host::{
    ComponentExecutionBoundary, ComponentHost, ComponentHostError,
    ComponentHostProviderInvocationAuthority, PrivateWorkerPluginExecutor,
};
use sim_runtime::{
    AuthorizedCredentialPresenceRequest, AuthorizedProviderRequest, CredentialPresenceActuator,
    PluginCapabilityBroker, PluginRngPolicy, PluginServiceActuatorError,
    PluginServiceOperationContext, ProviderCostAcceptanceIssuer, ProviderCostApprovalAuthority,
    ProviderPolicy, ProviderRequestActuator, ProviderResultReceiptIssuer, SecretValue,
    SharedAssetService, WorkerLaunchConfig,
};
use sim_tensor::{RngAlgorithm, RngProfileVersion};
use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub struct SimPluginServices {
    pub boundary: ComponentExecutionBoundary,
    private_worker_executor: Arc<PrivateWorkerPluginExecutor>,
    broker: PluginCapabilityBroker,
    principal_id: String,
    receipt_issuer: Arc<ProviderResultReceiptIssuer>,
    receipt_lifetime: Duration,
    cost_authority: Arc<ProviderCostApprovalAuthority>,
}

impl SimPluginServices {
    pub fn invocation_authority(
        &self,
        host: ComponentHost,
    ) -> Result<Arc<ComponentHostProviderInvocationAuthority>, ComponentHostError> {
        Ok(Arc::new(
            ComponentHostProviderInvocationAuthority::new(
                host,
                self.broker.clone(),
                &self.principal_id,
                self.receipt_issuer.clone(),
                self.receipt_lifetime,
            )
            .map_err(component_boundary_error)?
            .with_cost_authority(self.cost_authority.clone()),
        ))
    }

    #[cfg(not(test))]
    pub fn cost_authority(&self) -> Arc<ProviderCostApprovalAuthority> {
        self.cost_authority.clone()
    }

    pub(crate) fn private_worker_executor(&self) -> Arc<PrivateWorkerPluginExecutor> {
        self.private_worker_executor.clone()
    }
}

#[cfg(not(test))]
pub fn private_worker_services(
    launch: WorkerLaunchConfig,
    assets: SharedAssetService,
    provider_policy: ProviderPolicy,
    profile_seed: u64,
    cx: &mut App,
) -> Result<SimPluginServices, ComponentHostError> {
    let credentials = credential_bridge(cx);
    let executor = cx.background_executor().clone();
    let clock: Arc<dyn clock::SystemClock> = Arc::new(clock::RealSystemClock);
    let cost_issuer = Arc::new(
        ProviderCostAcceptanceIssuer::generate(clock.utc_now())
            .map_err(component_boundary_error)?,
    );
    let cost_authority = Arc::new(ProviderCostApprovalAuthority::new(
        cost_issuer,
        clock.clone(),
    ));
    let broker = PluginCapabilityBroker::new_with_provider_cost_acceptance(
        assets,
        ModelStore::new(ParserLimits::default()).map_err(component_boundary_error)?,
        provider_policy,
        cost_authority
            .verifier()
            .map_err(component_boundary_error)?,
        Arc::new(SimProviderActuator {
            client: cx.http_client(),
            executor: executor.clone(),
        }),
        Arc::new(SimCredentialActuator {
            credentials,
            executor,
        }),
        clock,
        PluginRngPolicy::new(
            RngProfileVersion::V2,
            RngAlgorithm::Philox4x32_10,
            profile_seed,
        ),
    );
    let receipt_issuer = Arc::new(
        ProviderResultReceiptIssuer::generate(Instant::now()).map_err(component_boundary_error)?,
    );
    let receipt_lifetime = Duration::from_secs(5 * 60);
    let principal_id = launch.profile_id.0.to_string();
    let private_worker_executor = PrivateWorkerPluginExecutor::new_with_provider_authorities(
        launch,
        broker.clone(),
        principal_id.clone(),
        receipt_issuer.clone(),
        receipt_lifetime,
        cost_authority.clone(),
    )?;
    let boundary = ComponentExecutionBoundary::private_worker(private_worker_executor.clone());
    Ok(SimPluginServices {
        boundary,
        private_worker_executor,
        broker,
        principal_id,
        receipt_issuer,
        receipt_lifetime,
        cost_authority,
    })
}

pub fn deny_only_private_worker_services(
    launch: WorkerLaunchConfig,
    assets: SharedAssetService,
    provider_policy: ProviderPolicy,
    profile_seed: u64,
) -> Result<SimPluginServices, ComponentHostError> {
    let clock: Arc<dyn clock::SystemClock> = Arc::new(clock::RealSystemClock);
    let cost_issuer = Arc::new(
        ProviderCostAcceptanceIssuer::generate(clock.utc_now())
            .map_err(component_boundary_error)?,
    );
    let cost_authority = Arc::new(ProviderCostApprovalAuthority::new(
        cost_issuer,
        clock.clone(),
    ));
    let broker = PluginCapabilityBroker::new_with_provider_cost_acceptance(
        assets,
        ModelStore::new(ParserLimits::default()).map_err(component_boundary_error)?,
        provider_policy,
        cost_authority
            .verifier()
            .map_err(component_boundary_error)?,
        Arc::new(DenyOnlyProviderActuator),
        Arc::new(DenyOnlyCredentialActuator),
        clock,
        PluginRngPolicy::new(
            RngProfileVersion::V2,
            RngAlgorithm::Philox4x32_10,
            profile_seed,
        ),
    );
    let receipt_issuer = Arc::new(
        ProviderResultReceiptIssuer::generate(Instant::now()).map_err(component_boundary_error)?,
    );
    let receipt_lifetime = Duration::from_secs(5 * 60);
    let principal_id = launch.profile_id.0.to_string();
    let private_worker_executor = PrivateWorkerPluginExecutor::new_with_provider_authorities(
        launch,
        broker.clone(),
        principal_id.clone(),
        receipt_issuer.clone(),
        receipt_lifetime,
        cost_authority.clone(),
    )?;
    let boundary = ComponentExecutionBoundary::private_worker(private_worker_executor.clone());
    Ok(SimPluginServices {
        boundary,
        private_worker_executor,
        broker,
        principal_id,
        receipt_issuer,
        receipt_lifetime,
        cost_authority,
    })
}

struct DenyOnlyProviderActuator;

impl ProviderRequestActuator for DenyOnlyProviderActuator {
    fn execute(
        &self,
        _request: &AuthorizedProviderRequest,
        _secret: Option<&SecretValue>,
        _body: &[u8],
        _context: &PluginServiceOperationContext<'_>,
    ) -> Result<Vec<u8>, PluginServiceActuatorError> {
        Err(PluginServiceActuatorError::new(
            "headless provider actuation is unavailable without a separately owned actuator",
        ))
    }
}

struct DenyOnlyCredentialActuator;

impl CredentialPresenceActuator for DenyOnlyCredentialActuator {
    fn is_present(
        &self,
        _request: &AuthorizedCredentialPresenceRequest,
        _context: &PluginServiceOperationContext<'_>,
    ) -> Result<bool, PluginServiceActuatorError> {
        Ok(false)
    }

    fn read_for_provider(
        &self,
        _request: &AuthorizedCredentialPresenceRequest,
        _context: &PluginServiceOperationContext<'_>,
    ) -> Result<Option<SecretValue>, PluginServiceActuatorError> {
        Ok(None)
    }
}

struct CredentialCommand {
    secret_id: String,
    response: async_channel::Sender<Result<Option<Vec<u8>>, String>>,
}

#[derive(Clone)]
struct CredentialBridge {
    commands: async_channel::Sender<CredentialCommand>,
}

impl CredentialBridge {
    async fn read(
        &self,
        secret_id: &str,
        check_active: impl Fn() -> Result<(), PluginServiceActuatorError>,
        executor: &BackgroundExecutor,
    ) -> Result<Option<Vec<u8>>, PluginServiceActuatorError> {
        run_plugin_operation(
            async {
                let (response, result) = async_channel::bounded(1);
                self.commands
                    .send(CredentialCommand {
                        secret_id: secret_id.to_owned(),
                        response,
                    })
                    .await
                    .map_err(|_| {
                        PluginServiceActuatorError::new("credential bridge is unavailable")
                    })?;
                result
                    .recv()
                    .await
                    .map_err(|_| {
                        PluginServiceActuatorError::new("credential response is unavailable")
                    })?
                    .map_err(PluginServiceActuatorError::new)
            },
            check_active,
            executor,
        )
        .await
    }
}

#[cfg(not(test))]
fn credential_bridge(cx: &mut App) -> CredentialBridge {
    let credentials = zed_credentials_provider::global(cx);
    let (commands, receiver) = async_channel::bounded::<CredentialCommand>(64);
    cx.spawn(async move |cx| {
        while let Ok(command) = receiver.recv().await {
            if command.response.is_closed() {
                continue;
            }
            // The platform lookup may outlive its caller, so keep lookups serialized.
            let result = credentials
                .read_credentials(&command.secret_id, cx)
                .await
                .map(|credential| credential.map(|(_, secret)| secret))
                .map_err(|error| error.to_string());
            if command.response.send(result).await.is_err() {
                continue;
            }
        }
    })
    .detach();
    CredentialBridge { commands }
}

#[cfg(not(test))]
struct SimCredentialActuator {
    credentials: CredentialBridge,
    executor: BackgroundExecutor,
}

#[cfg(not(test))]
impl CredentialPresenceActuator for SimCredentialActuator {
    fn is_present(
        &self,
        request: &AuthorizedCredentialPresenceRequest,
        context: &PluginServiceOperationContext<'_>,
    ) -> Result<bool, PluginServiceActuatorError> {
        check_context(context)?;
        let present = smol::block_on(self.credentials.read(
            request.secret_id().as_str(),
            || check_context(context),
            &self.executor,
        ))?
        .is_some();
        check_context(context)?;
        Ok(present)
    }

    fn read_for_provider(
        &self,
        request: &AuthorizedCredentialPresenceRequest,
        context: &PluginServiceOperationContext<'_>,
    ) -> Result<Option<SecretValue>, PluginServiceActuatorError> {
        check_context(context)?;
        let secret = smol::block_on(self.credentials.read(
            request.secret_id().as_str(),
            || check_context(context),
            &self.executor,
        ))?
        .map(SecretValue::new);
        check_context(context)?;
        Ok(secret)
    }
}

#[cfg(not(test))]
struct SimProviderActuator {
    client: Arc<dyn HttpClient>,
    executor: BackgroundExecutor,
}

#[cfg(not(test))]
impl ProviderRequestActuator for SimProviderActuator {
    fn execute(
        &self,
        request: &AuthorizedProviderRequest,
        secret: Option<&SecretValue>,
        body: &[u8],
        context: &PluginServiceOperationContext<'_>,
    ) -> Result<Vec<u8>, PluginServiceActuatorError> {
        check_context(context)?;
        let mut builder = Request::builder()
            .method(http::Method::POST)
            .uri(request.endpoint())
            .header(http::header::CONTENT_TYPE, "application/octet-stream")
            .header("x-zed-sim-provider", request.provider());
        if let Some(idempotency_key) = request.idempotency_key_sha256() {
            builder = builder.header("idempotency-key", idempotency_key);
        }
        if let Some(secret) = secret {
            let authorization = secret.expose_to(|bytes| {
                let mut value = Vec::with_capacity(bytes.len().saturating_add(7));
                value.extend_from_slice(b"Bearer ");
                value.extend_from_slice(bytes);
                http::HeaderValue::from_bytes(&value)
            });
            builder = builder.header(
                http::header::AUTHORIZATION,
                authorization.map_err(|_| {
                    PluginServiceActuatorError::new(
                        "provider credential cannot be represented as an authorization header",
                    )
                })?,
            );
        } else if request.secret_id().is_some() {
            return Err(PluginServiceActuatorError::new(
                "authorized provider credential is unavailable",
            ));
        }
        let provider_request = builder
            .body(AsyncBody::from(body.to_vec()))
            .map_err(component_actuator_error)?;
        let mut response = block_on_provider_operation(
            self.client.send(provider_request),
            context,
            &self.executor,
        )?;
        if !response.status().is_success() {
            return Err(PluginServiceActuatorError::new(format!(
                "provider returned HTTP status {}",
                response.status().as_u16()
            )));
        }
        let maximum = context.maximum_response_bytes();
        let read_limit = maximum.saturating_add(1);
        let mut bytes = Vec::new();
        block_on_provider_operation(
            response.body_mut().take(read_limit).read_to_end(&mut bytes),
            context,
            &self.executor,
        )?;
        if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > maximum {
            return Err(PluginServiceActuatorError::new(
                "provider response exceeds the invocation bound",
            ));
        }
        check_context(context)?;
        Ok(bytes)
    }
}

#[cfg(not(test))]
fn block_on_provider_operation<T, E>(
    operation: impl Future<Output = Result<T, E>>,
    context: &PluginServiceOperationContext<'_>,
    executor: &BackgroundExecutor,
) -> Result<T, PluginServiceActuatorError>
where
    E: std::fmt::Display,
{
    smol::block_on(run_plugin_operation(
        operation,
        || check_context(context),
        executor,
    ))
}

async fn run_plugin_operation<T, E>(
    operation: impl Future<Output = Result<T, E>>,
    check_active: impl Fn() -> Result<(), PluginServiceActuatorError>,
    executor: &BackgroundExecutor,
) -> Result<T, PluginServiceActuatorError>
where
    E: std::fmt::Display,
{
    check_active()?;
    let result = smol::future::race(
        async { operation.await.map_err(component_actuator_error) },
        async {
            loop {
                check_active()?;
                executor.timer(Duration::from_millis(5)).await;
            }
        },
    )
    .await;
    check_active()?;
    result
}

#[cfg(not(test))]
fn check_context(
    context: &PluginServiceOperationContext<'_>,
) -> Result<(), PluginServiceActuatorError> {
    context
        .check_active()
        .map_err(|error| PluginServiceActuatorError::new(error.to_string()))
}

fn component_boundary_error(error: impl std::fmt::Display) -> ComponentHostError {
    ComponentHostError::ExecutionBoundary(error.to_string())
}

fn component_actuator_error(error: impl std::fmt::Display) -> PluginServiceActuatorError {
    PluginServiceActuatorError::new(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::{CredentialBridge, CredentialCommand, PluginServiceActuatorError};
    use gpui::TestAppContext;
    use sim_types::CancellationToken;
    use std::time::Duration;

    #[gpui::test]
    async fn native_sim_credential_request_cancellation_closes_reply(cx: &mut TestAppContext) {
        let executor = &cx.background_executor;
        let (commands, pending) = async_channel::bounded(1);
        let bridge = CredentialBridge { commands };
        let cancellation = CancellationToken::default();
        let operation = bridge.read(
            "fixture-credential",
            || {
                cancellation
                    .check()
                    .map_err(|error| PluginServiceActuatorError::new(error.to_string()))
            },
            executor,
        );
        let (result, command) = futures::join!(
            smol::future::race(operation, async {
                executor.timer(Duration::from_secs(1)).await;
                Err(PluginServiceActuatorError::new(
                    "credential fixture timed out",
                ))
            }),
            async {
                let command = pending.recv().await.expect("credential command");
                assert!(cancellation.cancel());
                command
            },
        );
        assert_eq!(
            result.expect_err("cancelled credential lookup").message(),
            "operation was cancelled"
        );
        assert!(command.response.is_closed());

        let (result, ()) = futures::join!(
            bridge.read("fixture-credential", || Ok(()), executor),
            async {
                let command = pending.recv().await.expect("retry credential command");
                assert_eq!(command.secret_id, "fixture-credential");
                command
                    .response
                    .send(Ok(Some(vec![42])))
                    .await
                    .expect("credential response");
            },
        );
        assert_eq!(result.expect("credential retry"), Some(vec![42]));
    }

    #[gpui::test]
    async fn native_sim_credential_request_deadline_bounds_full_queue(cx: &mut TestAppContext) {
        let executor = &cx.background_executor;
        let (commands, pending) = async_channel::bounded(1);
        let (response, _queued_reply) = async_channel::bounded(1);
        assert!(
            commands
                .try_send(CredentialCommand {
                    secret_id: "already-queued".to_owned(),
                    response,
                })
                .is_ok()
        );
        let bridge = CredentialBridge { commands };
        let deadline = executor.now() + Duration::from_millis(20);
        let operation = bridge.read(
            "fixture-credential",
            || {
                if executor.now() >= deadline {
                    return Err(PluginServiceActuatorError::new(
                        "credential fixture deadline exceeded",
                    ));
                }
                Ok(())
            },
            executor,
        );
        let result = smol::future::race(operation, async {
            executor.timer(Duration::from_secs(1)).await;
            Err(PluginServiceActuatorError::new(
                "credential fixture timed out",
            ))
        })
        .await;
        assert_eq!(
            result.expect_err("expired credential lookup").message(),
            "credential fixture deadline exceeded"
        );
        assert_eq!(
            pending.try_recv().expect("original command").secret_id,
            "already-queued"
        );
        assert!(matches!(
            pending.try_recv(),
            Err(async_channel::TryRecvError::Empty)
        ));
    }
}
