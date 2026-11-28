use crate::{
    task_actor::{MacOsCoverageTaskParent, OriginalTaskActor},
    task_artifact::{CoverageTaskReportReservation, SealedCoverageTaskReport},
    task_completion::{
        MAX_TASK_BUILD_INVOCATION_BYTES, TASK_COMPLETION_TOKEN_ENV, TaskBuildInvocation,
        exit_with_observed_task_status, run_coverage_workload,
    },
};
use futures_lite::{AsyncReadExt as _, AsyncWriteExt as _, future};
use smol::net::unix::{UnixListener, UnixStream};
use std::{
    ffi::{OsStr, OsString},
    fs::{self, Permissions},
    io,
    net::Shutdown,
    os::{
        fd::AsRawFd as _,
        unix::{
            fs::PermissionsExt as _,
            process::{CommandExt as _, ExitStatusExt as _},
        },
    },
    path::{Component, Path, PathBuf},
    process::{Command, ExitStatus},
    time::Duration,
};

const COVERAGE_COMMAND: &str = "--observe-coverage-task";
const COVERAGE_REGISTRATION: [u8; 4] = *b"CV1\0";
const ACKNOWLEDGED: [u8; 1] = [1];
const REGISTRATION_TIMEOUT: Duration = Duration::from_secs(10);
const COMPLETION_TIMEOUT: Duration = Duration::from_secs(30 * 60);

pub struct MacOsCoverageTaskCompletion {
    listener: UnixListener,
    directory: tempfile::TempDir,
    token: [u8; 64],
}

impl MacOsCoverageTaskCompletion {
    pub fn bind() -> io::Result<Self> {
        let mut random = [0; 32];
        getrandom::fill(&mut random)
            .map_err(|_| io::Error::other("Cannot issue Coverage Task token"))?;
        let hex = b"0123456789abcdef";
        let token = std::array::from_fn(|index| {
            let byte = random[index / 2];
            let nybble = if index % 2 == 0 { byte >> 4 } else { byte & 15 };
            hex[usize::from(nybble)]
        });
        let directory = tempfile::Builder::new()
            .prefix("zed-cov-")
            .tempdir_in("/tmp")?;
        fs::set_permissions(directory.path(), Permissions::from_mode(0o700))?;
        let socket = directory.path().join("completion");
        let listener = UnixListener::bind(&socket)?;
        fs::set_permissions(socket, Permissions::from_mode(0o600))?;
        Ok(Self {
            listener,
            directory,
            token,
        })
    }

    pub fn helper_arguments(&self) -> io::Result<Vec<String>> {
        let socket = self.directory.path().join("completion");
        let socket = socket.to_str().ok_or_else(invalid_completion)?;
        Ok(vec![
            COVERAGE_COMMAND.into(),
            "--socket".into(),
            socket.into(),
        ])
    }

    pub fn helper_token(&self) -> String {
        String::from_utf8_lossy(&self.token).into_owned()
    }

    pub async fn observe(
        self,
        actor: OriginalTaskActor,
        invocation: TaskBuildInvocation,
        report: CoverageTaskReportReservation,
    ) -> io::Result<MacOsCoverageTaskReceipt> {
        report.validate_invocation(&invocation)?;
        let request = invocation.encode_helper_environment()?;
        let (mut actor, mut connection) = until_deadline(REGISTRATION_TIMEOUT, async {
            let (mut connection, _) = self.listener.accept().await?;
            let mut actor = actor.authenticate_peer(&connection)?;
            let mut mode = [0; 4];
            connection.read_exact(&mut mode).await?;
            let mut token = [0; 64];
            connection.read_exact(&mut token).await?;
            if mode != COVERAGE_REGISTRATION || token != self.token {
                return Err(invalid_completion());
            }
            actor.revalidate()?;
            connection
                .write_all(&(request.len() as u32).to_be_bytes())
                .await?;
            connection.write_all(request.as_bytes()).await?;
            Ok((actor, connection))
        })
        .await?;

        until_deadline(COMPLETION_TIMEOUT, async {
            let mut token = [0; 64];
            let mut status = [0; 4];
            connection.read_exact(&mut token).await?;
            connection.read_exact(&mut status).await?;
            let reported = ExitStatus::from_raw(i32::from_be_bytes(status));
            if token != self.token
                || (reported.code().is_none() && reported.signal().is_none())
                || connection.read(&mut [0]).await? != 0
            {
                return Err(invalid_completion());
            }
            actor.revalidate()?;
            let output = if reported.success() {
                Some(smol::unblock(move || report.seal()).await?)
            } else {
                None
            };
            actor.revalidate()?;
            connection.write_all(&ACKNOWLEDGED).await?;
            Ok(MacOsCoverageTaskReceipt { reported, output })
        })
        .await
    }
}

pub struct MacOsCoverageTaskReceipt {
    reported: ExitStatus,
    output: Option<SealedCoverageTaskReport>,
}

impl MacOsCoverageTaskReceipt {
    pub fn verify_exit(
        self,
        status: ExitStatus,
    ) -> io::Result<(ExitStatus, Option<SealedCoverageTaskReport>)> {
        if (self.reported.code(), self.reported.signal()) != (status.code(), status.signal()) {
            return Err(invalid_completion());
        }
        Ok((status, self.output))
    }
}

pub fn run_macos_coverage_task_helper_if_invoked() {
    let mut arguments = std::env::args_os().skip(1);
    if arguments.next().as_deref() != Some(OsStr::new(COVERAGE_COMMAND)) {
        return;
    }
    match coverage_socket(arguments)
        .and_then(|socket| smol::block_on(run_macos_coverage_task(&socket)))
    {
        Ok(status) => exit_with_observed_task_status(status),
        Err(error) => {
            eprintln!("Coverage Task helper failed ({:?})", error.kind());
            std::process::exit(1);
        }
    }
}

fn coverage_socket(mut arguments: impl Iterator<Item = OsString>) -> io::Result<PathBuf> {
    if arguments.next().as_deref() != Some(OsStr::new("--socket")) {
        return Err(invalid_completion());
    }
    let path = PathBuf::from(arguments.next().ok_or_else(invalid_completion)?);
    if arguments.next().is_some()
        || !path.is_absolute()
        || path.file_name().is_none()
        || path
            .components()
            .any(|component| component == Component::ParentDir)
        || !path
            .to_str()
            .is_some_and(|name| name.len() < 104 && !name.chars().any(char::is_control))
    {
        return Err(invalid_completion());
    }
    Ok(path)
}

pub async fn run_macos_coverage_task(socket: &Path) -> io::Result<ExitStatus> {
    let token = std::env::var(TASK_COMPLETION_TOKEN_ENV).map_err(|_| invalid_completion())?;
    if token.len() != 64 || !token.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(invalid_completion());
    }
    let (mut connection, parent, invocation) = until_deadline(REGISTRATION_TIMEOUT, async {
        let mut connection = UnixStream::connect(socket).await?;
        let parent = MacOsCoverageTaskParent::authenticate(connection.as_raw_fd())?;
        connection.write_all(&COVERAGE_REGISTRATION).await?;
        connection.write_all(token.as_bytes()).await?;
        let mut length = [0; 4];
        connection.read_exact(&mut length).await?;
        let length = u32::from_be_bytes(length) as usize;
        if !(1..=MAX_TASK_BUILD_INVOCATION_BYTES).contains(&length) {
            return Err(invalid_completion());
        }
        let mut request = vec![0; length];
        connection.read_exact(&mut request).await?;
        let invocation: TaskBuildInvocation =
            serde_json::from_slice(&request).map_err(|_| invalid_completion())?;
        invocation.validate()?;
        parent.revalidate()?;
        Ok((connection, parent, invocation))
    })
    .await?;

    let mut command = Command::new(invocation.program());
    command
        .args(invocation.arguments())
        .current_dir(invocation.working_directory())
        .env_clear()
        .envs(invocation.environment())
        .process_group(0);
    // Delegate terminal input and job-control signals to the workload group.
    unsafe {
        command.pre_exec(|| {
            if libc::isatty(libc::STDIN_FILENO) != 1 {
                return Ok(());
            }
            let previous = libc::signal(libc::SIGTTOU, libc::SIG_IGN);
            if previous == libc::SIG_ERR {
                return Err(io::Error::last_os_error());
            }
            let result = libc::tcsetpgrp(libc::STDIN_FILENO, libc::getpid());
            let error = io::Error::last_os_error();
            if libc::signal(libc::SIGTTOU, previous) == libc::SIG_ERR {
                return Err(io::Error::last_os_error());
            }
            if result == 0 { Ok(()) } else { Err(error) }
        });
    }
    let status = run_coverage_workload(
        command,
        async {
            match connection.read(&mut [0]).await {
                Ok(0) => io::Error::new(
                    io::ErrorKind::Interrupted,
                    "Coverage Task observer disconnected",
                ),
                Ok(_) => invalid_completion(),
                Err(error) => error,
            }
        },
        |child| {
            let group = libc::pid_t::try_from(child.id()).map_err(io::Error::other)?;
            if unsafe { libc::killpg(group, libc::SIGKILL) } == 0 {
                Ok(())
            } else {
                Err(io::Error::last_os_error())
            }
        },
    )
    .await?;
    parent.revalidate()?;
    until_deadline(REGISTRATION_TIMEOUT, async {
        connection.write_all(token.as_bytes()).await?;
        connection
            .write_all(&status.into_raw().to_be_bytes())
            .await?;
        connection.shutdown(Shutdown::Write)?;
        let mut ack = [0; 1];
        connection.read_exact(&mut ack).await?;
        if ack != ACKNOWLEDGED {
            return Err(invalid_completion());
        }
        Ok(status)
    })
    .await
}

#[expect(
    clippy::disallowed_methods,
    reason = "The native helper must enforce IPC deadlines outside the GPUI process"
)]
async fn until_deadline<T>(
    timeout: Duration,
    result: impl Future<Output = io::Result<T>>,
) -> io::Result<T> {
    future::race(result, async {
        smol::Timer::after(timeout).await;
        Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "Coverage Task observation timed out",
        ))
    })
    .await
}

fn invalid_completion() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "Invalid Coverage Task completion",
    )
}
