use super::{
    MAX_TASK_BUILD_INVOCATION_BYTES, TASK_COMPLETION_TOKEN_ENV, TaskBuildInvocation,
    run_coverage_workload,
};
use crate::task_artifact::{CoverageTaskReportReservation, SealedCoverageTaskReport};
use std::{
    fs::File,
    io::{self, Read as _, Write as _},
    os::windows::{
        fs::OpenOptionsExt as _,
        io::{AsHandle as _, AsRawHandle as _, FromRawHandle as _, OwnedHandle},
        process::ExitStatusExt as _,
    },
    process::{Child, Command, ExitStatus},
    ptr::{null, null_mut},
    time::{Duration, Instant},
};
use windows_sys::Win32::{
    Foundation::{
        ERROR_PIPE_CONNECTED, ERROR_PIPE_LISTENING, FILETIME, HANDLE, INVALID_HANDLE_VALUE,
        WAIT_OBJECT_0, WAIT_TIMEOUT,
    },
    Storage::FileSystem::{
        FILE_FLAG_FIRST_PIPE_INSTANCE, PIPE_ACCESS_DUPLEX, SECURITY_IDENTIFICATION,
    },
    System::{
        Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW,
            TH32CS_SNAPPROCESS,
        },
        Pipes::{
            ConnectNamedPipe, CreateNamedPipeW, GetNamedPipeClientProcessId,
            GetNamedPipeServerProcessId, PIPE_NOWAIT, PIPE_REJECT_REMOTE_CLIENTS, PeekNamedPipe,
            SetNamedPipeHandleState,
        },
        Threading::{
            GetCurrentProcess, GetExitCodeProcess, GetProcessTimes, OpenProcess,
            PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE, QueryFullProcessImageNameW,
            WaitForSingleObject,
        },
    },
};

const REGISTRATION: &[u8; 4] = b"CV1\0";
const ACKNOWLEDGED: u8 = 1;
const REGISTRATION_LIMIT: Duration = Duration::from_secs(10);
const COMPLETION_LIMIT: Duration = Duration::from_secs(30 * 60);
const PIPE_BUFFER_BYTES: u32 = 64 * 1024;
const CONTROL_BUFFER_BYTES: u32 = 4096;

fn rejected() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "Invalid Coverage Task peer or receipt",
    )
}

fn checked(success: i32) -> io::Result<()> {
    if success == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn image(process: HANDLE) -> io::Result<Vec<u16>> {
    let mut path = vec![0; 32768];
    let mut size = path.len() as u32;
    checked(unsafe { QueryFullProcessImageNameW(process, 0, path.as_mut_ptr(), &mut size) })?;
    path.truncate(size as usize);
    Ok(path)
}

fn creation_time(process: HANDLE) -> io::Result<u64> {
    let mut created = FILETIME::default();
    checked(unsafe {
        GetProcessTimes(
            process,
            &mut created,
            &mut FILETIME::default(),
            &mut FILETIME::default(),
            &mut FILETIME::default(),
        )
    })?;
    Ok((u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime))
}

fn require_live(process: HANDLE) -> io::Result<()> {
    if unsafe { WaitForSingleObject(process, 0) } != WAIT_TIMEOUT {
        return Err(rejected());
    }
    Ok(())
}

fn open_process(id: u32) -> io::Result<OwnedHandle> {
    let handle = unsafe {
        OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE,
            0,
            id,
        )
    };
    if handle.is_null() {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { OwnedHandle::from_raw_handle(handle) })
}

fn authenticate_parent(pipe: &File) -> io::Result<OwnedHandle> {
    let mut server = 0;
    checked(unsafe { GetNamedPipeServerProcessId(pipe.as_raw_handle(), &mut server) })?;
    let parent = open_process(server)?;
    let handle = parent.as_raw_handle();
    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
    if snapshot == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }
    let snapshot = unsafe { OwnedHandle::from_raw_handle(snapshot) };
    let mut entry = PROCESSENTRY32W {
        dwSize: size_of::<PROCESSENTRY32W>() as u32,
        ..Default::default()
    };
    checked(unsafe { Process32FirstW(snapshot.as_raw_handle(), &mut entry) })?;
    while entry.th32ProcessID != std::process::id() {
        checked(unsafe { Process32NextW(snapshot.as_raw_handle(), &mut entry) })?;
    }

    // A recorded parent PID can be reused after exit. Pin the server process
    // through the exchange and reject a replacement younger than this helper.
    let current = unsafe { GetCurrentProcess() };
    if entry.th32ParentProcessID != server
        || creation_time(handle)? > creation_time(current)?
        || image(handle)? != image(current)?
    {
        return Err(rejected());
    }
    require_live(handle)?;
    Ok(parent)
}

fn random_id() -> io::Result<String> {
    let mut bytes = [0; 32];
    getrandom::fill(&mut bytes)
        .map_err(|_| io::Error::other("Cannot issue Coverage Task identity"))?;
    Ok(bytes.iter().map(|byte| format!("{byte:02x}")).collect())
}

fn pipe_name(id: &str) -> io::Result<String> {
    if id.len() != 64 || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(rejected());
    }
    Ok(format!(r"\\.\pipe\copper-coverage-{id}"))
}

#[expect(
    clippy::disallowed_methods,
    reason = "The native helper runs outside GPUI"
)]
async fn poll_again(deadline: Instant) -> io::Result<()> {
    if Instant::now() >= deadline {
        return Err(io::ErrorKind::TimedOut.into());
    }
    smol::Timer::after(Duration::from_millis(10)).await;
    Ok(())
}

struct Pipe(File);

impl Pipe {
    fn require_closed(&self) -> io::Result<()> {
        match self.available() {
            Err(error) if error.kind() == io::ErrorKind::BrokenPipe => Ok(()),
            Err(error) => Err(error),
            Ok(_) => Err(rejected()),
        }
    }

    fn available(&self) -> io::Result<usize> {
        let mut count = 0;
        checked(unsafe {
            PeekNamedPipe(
                self.0.as_raw_handle(),
                null_mut(),
                0,
                null_mut(),
                &mut count,
                null_mut(),
            )
        })?;
        Ok(count as usize)
    }

    async fn receive(&mut self, mut buffer: &mut [u8], deadline: Instant) -> io::Result<()> {
        while !buffer.is_empty() {
            if Instant::now() >= deadline {
                return Err(io::ErrorKind::TimedOut.into());
            }
            let count = self.available()?.min(buffer.len());
            if count == 0 {
                poll_again(deadline).await?;
                continue;
            }
            let (ready, rest) = buffer.split_at_mut(count);
            self.0.read_exact(ready)?;
            buffer = rest;
        }
        Ok(())
    }

    async fn send(&mut self, mut bytes: &[u8], deadline: Instant) -> io::Result<()> {
        while !bytes.is_empty() {
            if Instant::now() >= deadline {
                return Err(io::ErrorKind::TimedOut.into());
            }
            // A nonblocking write larger than the available pipe quota can
            // return zero even when the receiver is draining the other end.
            let chunk = bytes.len().min(CONTROL_BUFFER_BYTES as usize);
            let written = self.0.write(&bytes[..chunk])?;
            if written == 0 {
                poll_again(deadline).await?;
            }
            bytes = &bytes[written..];
        }
        Ok(())
    }

    async fn interrupted(&self, parent: &OwnedHandle, deadline: Instant) -> io::Error {
        loop {
            if require_live(parent.as_raw_handle()).is_err() || !matches!(self.available(), Ok(0)) {
                return io::Error::new(
                    io::ErrorKind::Interrupted,
                    "Coverage Task owner disconnected",
                );
            }
            if let Err(error) = poll_again(deadline).await {
                return error;
            }
        }
    }
}

pub struct WindowsTaskActor {
    id: u32,
    process: OwnedHandle,
}

impl WindowsTaskActor {
    fn from_std_child(child: &Child) -> io::Result<Self> {
        Ok(Self {
            id: child.id(),
            process: child.as_handle().try_clone_to_owned()?,
        })
    }

    pub fn from_smol_child(child: &mut smol::process::Child) -> io::Result<Self> {
        // smol does not expose a borrowed Windows process handle. Check the
        // original child after opening the PID so a reused PID cannot qualify.
        let id = child.id();
        let process = open_process(id)?;
        if child.try_status()?.is_some() {
            return Err(rejected());
        }
        require_live(process.as_raw_handle())?;
        Ok(Self { id, process })
    }

    fn try_exit(&self) -> io::Result<Option<ExitStatus>> {
        let handle = self.process.as_raw_handle();
        match unsafe { WaitForSingleObject(handle, 0) } {
            WAIT_TIMEOUT => Ok(None),
            WAIT_OBJECT_0 => {
                let mut code = 0;
                checked(unsafe { GetExitCodeProcess(handle, &mut code) })?;
                Ok(Some(ExitStatus::from_raw(code)))
            }
            _ => Err(io::Error::last_os_error()),
        }
    }
}

pub struct WindowsCoverageTaskReceipt {
    status: ExitStatus,
    output: Option<SealedCoverageTaskReport>,
}

impl WindowsCoverageTaskReceipt {
    pub fn verify_exit(
        self,
        actual: ExitStatus,
    ) -> io::Result<(ExitStatus, Option<SealedCoverageTaskReport>)> {
        if self.status != actual {
            return Err(rejected());
        }
        Ok((actual, self.output))
    }
}

pub struct WindowsCoverageTaskCompletion {
    pipe: Pipe,
    id: String,
    token: String,
}

impl WindowsCoverageTaskCompletion {
    pub fn bind() -> io::Result<Self> {
        let id = random_id()?;
        let name: Vec<u16> = pipe_name(&id)?.encode_utf16().chain([0]).collect();
        let pipe = unsafe {
            CreateNamedPipeW(
                name.as_ptr(),
                PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE,
                PIPE_NOWAIT | PIPE_REJECT_REMOTE_CLIENTS,
                1,
                PIPE_BUFFER_BYTES,
                CONTROL_BUFFER_BYTES,
                0,
                null(),
            )
        };
        if pipe == INVALID_HANDLE_VALUE {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            pipe: Pipe(unsafe { File::from_raw_handle(pipe) }),
            id,
            token: random_id()?,
        })
    }

    pub fn helper_arguments(&self) -> [&str; 3] {
        ["observe-coverage-task", "--pipe", &self.id]
    }

    pub fn helper_token(&self) -> &str {
        &self.token
    }

    async fn register(&mut self, child: &WindowsTaskActor, deadline: Instant) -> io::Result<()> {
        loop {
            require_live(child.process.as_raw_handle())?;
            if unsafe { ConnectNamedPipe(self.pipe.0.as_raw_handle(), null_mut()) } == 0 {
                let error = io::Error::last_os_error();
                match error.raw_os_error().map(|code| code as u32) {
                    Some(ERROR_PIPE_CONNECTED) => break,
                    Some(ERROR_PIPE_LISTENING) => {}
                    _ => return Err(error),
                }
            }
            poll_again(deadline).await?;
        }
        let mut client = 0;
        checked(unsafe { GetNamedPipeClientProcessId(self.pipe.0.as_raw_handle(), &mut client) })?;
        if client != child.id
            || image(child.process.as_raw_handle())? != image(unsafe { GetCurrentProcess() })?
        {
            return Err(rejected());
        }
        let mut mode = [0; 4];
        let mut token = [0; 64];
        self.pipe.receive(&mut mode, deadline).await?;
        self.pipe.receive(&mut token, deadline).await?;
        if &mode != REGISTRATION || token != self.token.as_bytes() || self.pipe.available()? != 0 {
            return Err(rejected());
        }
        require_live(child.process.as_raw_handle())
    }

    pub async fn observe(
        self,
        child: &mut Child,
        invocation: &TaskBuildInvocation,
        report: CoverageTaskReportReservation,
    ) -> io::Result<(ExitStatus, Option<SealedCoverageTaskReport>)> {
        let actor = WindowsTaskActor::from_std_child(child)?;
        let receipt = self.observe_terminal(actor, invocation, report).await?;
        receipt.verify_exit(child.try_wait()?.ok_or_else(rejected)?)
    }

    pub async fn observe_terminal(
        self,
        actor: WindowsTaskActor,
        invocation: &TaskBuildInvocation,
        report: CoverageTaskReportReservation,
    ) -> io::Result<WindowsCoverageTaskReceipt> {
        report.validate_invocation(invocation)?;
        let status = self.wait_for_exit(&actor, invocation).await?;
        let output = if status.success() {
            Some(smol::unblock(move || report.seal()).await?)
        } else {
            None
        };
        Ok(WindowsCoverageTaskReceipt { status, output })
    }

    async fn wait_for_exit(
        mut self,
        child: &WindowsTaskActor,
        invocation: &TaskBuildInvocation,
    ) -> io::Result<ExitStatus> {
        let request = invocation.encode_helper_environment()?;
        let deadline = Instant::now() + REGISTRATION_LIMIT;
        self.register(child, deadline).await?;
        self.pipe
            .send(&(request.len() as u32).to_be_bytes(), deadline)
            .await?;
        self.pipe.send(request.as_bytes(), deadline).await?;

        let deadline = Instant::now() + COMPLETION_LIMIT;
        let mut token = [0; 64];
        let mut code = [0; 4];
        self.pipe.receive(&mut token, deadline).await?;
        self.pipe.receive(&mut code, deadline).await?;
        if token != self.token.as_bytes() || self.pipe.available()? != 0 {
            return Err(rejected());
        }
        require_live(child.process.as_raw_handle())?;
        let deadline = Instant::now() + REGISTRATION_LIMIT;
        self.pipe.send(&[ACKNOWLEDGED], deadline).await?;
        loop {
            if let Some(status) = child.try_exit()? {
                self.pipe.require_closed()?;
                if status.code() != Some(i32::from_be_bytes(code)) {
                    return Err(rejected());
                }
                return Ok(status);
            }
            poll_again(deadline).await?;
        }
    }
}

async fn connect(id: &str, token: &str) -> io::Result<(Pipe, OwnedHandle, TaskBuildInvocation)> {
    if token.len() != 64 || !token.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(rejected());
    }
    let file = File::options()
        .read(true)
        .write(true)
        .security_qos_flags(SECURITY_IDENTIFICATION)
        .open(pipe_name(id)?)?;
    let parent = authenticate_parent(&file)?;
    checked(unsafe {
        SetNamedPipeHandleState(file.as_raw_handle(), &PIPE_NOWAIT, null(), null())
    })?;
    let mut pipe = Pipe(file);
    let deadline = Instant::now() + REGISTRATION_LIMIT;
    pipe.send(REGISTRATION, deadline).await?;
    pipe.send(token.as_bytes(), deadline).await?;
    let mut length = [0; 4];
    pipe.receive(&mut length, deadline).await?;
    let length = u32::from_be_bytes(length) as usize;
    if !(1..=MAX_TASK_BUILD_INVOCATION_BYTES).contains(&length) {
        return Err(rejected());
    }
    let mut request = vec![0; length];
    pipe.receive(&mut request, deadline).await?;
    let invocation: TaskBuildInvocation =
        serde_json::from_slice(&request).map_err(|_| rejected())?;
    invocation.validate()?;
    require_live(parent.as_raw_handle())?;
    Ok((pipe, parent, invocation))
}

pub async fn run_windows_coverage_task(id: &str) -> io::Result<ExitStatus> {
    let token = std::env::var(TASK_COMPLETION_TOKEN_ENV).map_err(|_| rejected())?;
    let (mut pipe, parent, invocation) = connect(id, &token).await?;
    // A Windows batch file would route the frozen arguments through cmd.exe.
    if !invocation
        .program()
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("exe"))
    {
        return Err(rejected());
    }
    let mut command = Command::new(invocation.program());
    command
        .args(invocation.arguments())
        .current_dir(invocation.working_directory())
        .env_clear()
        .envs(invocation.environment());
    let status = run_coverage_workload(
        command,
        pipe.interrupted(&parent, Instant::now() + COMPLETION_LIMIT),
        smol::process::Child::kill,
    )
    .await?;
    require_live(parent.as_raw_handle())?;
    let deadline = Instant::now() + REGISTRATION_LIMIT;
    pipe.send(token.as_bytes(), deadline).await?;
    pipe.send(&status.code().ok_or_else(rejected)?.to_be_bytes(), deadline)
        .await?;
    let mut ack = [0];
    pipe.receive(&mut ack, deadline).await?;
    if ack != [ACKNOWLEDGED] {
        return Err(rejected());
    }
    Ok(status)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::BTreeMap, path::Path, process::Stdio};

    const FIXTURE: &str = "task_completion::windows::tests::coverage_task_completion_process";
    const ROLE: &str = "COPPER_TEST_COVERAGE_ROLE";
    const ENDPOINT: &str = "COPPER_TEST_COVERAGE_PIPE";

    #[test]
    fn coverage_task_completion_process() {
        let Ok(role) = std::env::var(ROLE) else {
            return;
        };
        if role == "workload" {
            assert!(std::env::var_os(TASK_COMPLETION_TOKEN_ENV).is_none());
            assert!(std::env::var_os(ENDPOINT).is_none());
            assert_eq!(
                std::env::var("PRIVATE_VALUE").expect("literal value"),
                "%PATH% & café"
            );
            let mut args = std::env::args()
                .skip_while(|a| a != "--")
                .skip(1)
                .collect::<Vec<_>>();
            if args.len() == 5 {
                let path = args.pop().expect("report path");
                std::fs::write(path, b"{}").expect("report bytes");
            }
            assert_eq!(args, ["", "a b", "%PATH% & café", "a\"b\\"]);
            if std::env::var_os("HOLD_CHILD").is_some() {
                let guard = File::create_new("held").expect("create workload lock");
                guard.lock().expect("hold resource until exit");
                std::fs::write("started", b"held").expect("announce held resource");
                std::thread::sleep(Duration::from_secs(60));
                panic!("the released host failed to stop its child");
            }
            std::fs::write("started", b"workload").expect("write marker in selected cwd");
            std::process::exit(
                std::env::var("EXIT")
                    .expect("exit code")
                    .parse()
                    .expect("number"),
            );
        }
        let id = std::env::var(ENDPOINT).expect("session pipe");
        let result = smol::block_on(async {
            if role == "helper" {
                return run_windows_coverage_task(&id)
                    .await
                    .map(|status| status.code().expect("exit"));
            }
            let token = std::env::var(TASK_COMPLETION_TOKEN_ENV).expect("session token");
            let (mut pipe, _parent, _invocation) = connect(&id, &token).await?;
            let mut reply = token.into_bytes();
            reply.extend_from_slice(&0_i32.to_be_bytes());
            match role.as_str() {
                "replay" => reply.extend_from_within(..),
                "false_exit" | "late_replay" => {}
                "wrong_receipt" => reply[0] ^= 1,
                _ => panic!("unexpected test role"),
            }
            let deadline = Instant::now() + REGISTRATION_LIMIT;
            pipe.send(&reply, deadline).await?;
            pipe.receive(&mut [0], deadline).await?;
            if role == "late_replay" {
                pipe.send(&reply, deadline).await?;
                return Ok(0);
            }
            Ok::<_, io::Error>(7)
        });
        match result {
            Ok(code) => std::process::exit(code),
            Err(error) => {
                eprintln!("fixture refused: {error:?}");
                std::process::exit(91);
            }
        }
    }

    fn helper(session: &WindowsCoverageTaskCompletion, role: &str) -> Child {
        spawn_image(
            &std::env::current_exe().expect("fixture image"),
            session,
            role,
        )
    }

    fn helper_command(
        image: &Path,
        session: &WindowsCoverageTaskCompletion,
        role: &str,
    ) -> Command {
        let mut command = Command::new(image);
        command
            .args(["--exact", FIXTURE, "--nocapture"])
            .env(
                ROLE,
                if role == "wrong_token" {
                    "helper"
                } else {
                    role
                },
            )
            .env(ENDPOINT, &session.id)
            .env(TASK_COMPLETION_TOKEN_ENV, session.helper_token());
        if role == "wrong_token" {
            let expired = WindowsCoverageTaskCompletion::bind().expect("prior session");
            command.env(TASK_COMPLETION_TOKEN_ENV, expired.helper_token());
        }
        command
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "The pipe observer must borrow the original std Child from its spawn owner"
    )]
    fn spawn_image(image: &Path, session: &WindowsCoverageTaskCompletion, role: &str) -> Child {
        helper_command(image, session, role)
            .stdout(Stdio::null())
            .spawn()
            .expect("spawn helper")
    }

    fn invocation(cwd: &Path, code: i32) -> TaskBuildInvocation {
        let mut environment = BTreeMap::from([
            (ROLE.into(), "workload".into()),
            ("EXIT".into(), code.to_string()),
            ("PRIVATE_VALUE".into(), "%PATH% & café".into()),
        ]);
        if let Ok(root) = std::env::var("SystemRoot") {
            environment.insert("SystemRoot".into(), root);
        }
        TaskBuildInvocation::new(
            std::env::current_exe().expect("fixture image"),
            [
                "--exact",
                FIXTURE,
                "--nocapture",
                "--",
                "",
                "a b",
                "%PATH% & café",
                "a\"b\\",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
            cwd.to_path_buf(),
            environment,
        )
        .expect("frozen invocation")
    }

    #[test]
    fn coverage_task_completion_restricts_endpoints_to_local_session_names() {
        for name in [
            "",
            "ab",
            r"\\other\pipe\coverage",
            &"g".repeat(64),
            &"0".repeat(65),
        ] {
            assert!(pipe_name(name).is_err());
        }
    }

    fn assert_report_removed(path: &Path) {
        assert!(!path.try_exists().expect("report cleanup"));
        assert!(
            !path
                .parent()
                .expect("directory")
                .try_exists()
                .expect("directory cleanup")
        );
    }

    #[test]
    fn coverage_task_completion_binds_the_async_terminal_child_and_cross_checks_its_exit()
    -> io::Result<()> {
        smol::block_on(async {
            for (code, mismatch) in [(0, false), (7, false), (0, true)] {
                let directory = tempfile::tempdir()?;
                let session = WindowsCoverageTaskCompletion::bind()?;
                let report = CoverageTaskReportReservation::new(2)?;
                let path = report.path();
                let mut request = invocation(directory.path(), code);
                request
                    .arguments
                    .push(path.to_str().expect("report path").to_owned());
                let command = helper_command(&std::env::current_exe()?, &session, "helper");
                let mut child = smol::process::Command::from(command)
                    .stdout(Stdio::null())
                    .kill_on_drop(true)
                    .spawn()?;
                let actor = WindowsTaskActor::from_smol_child(&mut child)?;
                let (receipt, actual) = futures_lite::future::zip(
                    session.observe_terminal(actor, &request, report),
                    child.status(),
                )
                .await;
                let actual = actual?;
                assert_eq!(actual.code(), Some(code));
                assert!(WindowsTaskActor::from_smol_child(&mut child).is_err());
                if mismatch {
                    assert!(
                        matches!(receipt?.verify_exit(ExitStatus::from_raw(7)), Err(error) if error.kind() == io::ErrorKind::PermissionDenied)
                    );
                } else {
                    let (_, output) = receipt?.verify_exit(actual)?;
                    assert_eq!(
                        output.map(|report| report.read()).transpose()?,
                        (code == 0).then(|| b"{}".to_vec())
                    );
                }
                assert_report_removed(&path);
            }
            Ok(())
        })
    }

    #[test]
    fn coverage_task_completion_only_admits_the_reserved_report_on_success() {
        for (code, limit) in [(0, 2), (7, 2), (0, 1)] {
            let directory = tempfile::tempdir().expect("selected cwd");
            let session = WindowsCoverageTaskCompletion::bind().expect("bind");
            let report = CoverageTaskReportReservation::new(limit).expect("reserve");
            let path = report.path();
            let mut request = invocation(directory.path(), code);
            request
                .arguments
                .push(path.to_str().expect("report path").to_owned());
            let mut child = helper(&session, "helper");
            let result = smol::block_on(session.observe(&mut child, &request, report));
            let actual = child.wait().expect("reap helper");
            assert_eq!(actual.code(), Some(code));
            if limit == 1 {
                assert!(result.is_err());
            } else {
                let (status, output) = result.expect("coverage receipt");
                assert_eq!(actual, status);
                assert_eq!(
                    output.map(|report| report.read().expect("verified bytes")),
                    (code == 0).then(|| b"{}".to_vec())
                );
            }
            assert_report_removed(&path);
        }
    }

    #[test]
    fn coverage_task_completion_denies_wrong_or_nonempty_output_before_launch() {
        for count in [0, 1, 2] {
            let directory = tempfile::tempdir().expect("selected cwd");
            let session = WindowsCoverageTaskCompletion::bind().expect("bind");
            let report = CoverageTaskReportReservation::new(128).expect("reserve");
            let path = report.path();
            let mut request = invocation(directory.path(), 0);
            for _ in 0..count {
                request
                    .arguments
                    .push(path.to_str().expect("report path").to_owned());
            }
            if count == 1 {
                std::fs::write(&path, b"already present").expect("prepopulate");
            }
            let mut child = helper(&session, "helper");
            let result = smol::block_on(session.observe(&mut child, &request, report));
            assert_eq!(child.wait().expect("helper exit").code(), Some(91));
            assert!(matches!(result, Err(e) if e.kind() == io::ErrorKind::InvalidInput));
            assert!(
                !directory
                    .path()
                    .join("started")
                    .try_exists()
                    .expect("workload marker")
            );
            assert_report_removed(&path);
        }
    }

    #[test]
    fn coverage_task_completion_rejects_writers_links_and_changed_sealed_bytes() {
        assert!(CoverageTaskReportReservation::new(0).is_err());
        assert!(CoverageTaskReportReservation::new(32 * 1024 * 1024 + 1).is_err());
        let empty = CoverageTaskReportReservation::new(128).expect("reserve");
        assert!(empty.seal().is_err());
        let report = CoverageTaskReportReservation::new(128).expect("reserve");
        let path = report.path();
        assert!(std::fs::remove_file(&path).is_err());
        assert!(std::fs::rename(&path, path.with_extension("other")).is_err());
        std::fs::write(&path, b"{}").expect("collector output");
        let writer = File::options()
            .write(true)
            .open(&path)
            .expect("held writer");
        assert!(report.seal().is_err());
        drop(writer);
        assert_report_removed(&path);
        let report = CoverageTaskReportReservation::new(128).expect("reserve");
        let path = report.path();
        std::fs::write(&path, b"{}").expect("collector output");
        let alias = path.with_extension("link");
        match std::fs::hard_link(&path, &alias) {
            Ok(()) => assert!(report.seal().is_err()),
            Err(error) if matches!(error.raw_os_error(), Some(5 | 32)) => drop(report),
            Err(error) => panic!("unexpected link error: {error}"),
        }
        assert_report_removed(&path);
        let report = CoverageTaskReportReservation::new(128).expect("reserve");
        let path = report.path();
        std::fs::write(&path, b"{}").expect("collector output");
        let sealed = report.seal().expect("seal");
        std::fs::write(&path, b"[]").expect("same-size replacement");
        assert!(sealed.read().is_err());
        assert_report_removed(&path);
    }

    #[test]
    fn coverage_task_completion_transfers_a_request_larger_than_the_pipe() {
        let directory = tempfile::tempdir().expect("selected cwd");
        let session = WindowsCoverageTaskCompletion::bind().expect("bind");
        let mut request = invocation(directory.path(), 0);
        for index in 0..4 {
            request
                .environment
                .insert(format!("PAYLOAD_{index}"), "\u{1}".repeat(3000));
        }
        assert!(
            request.encode_helper_environment().expect("request").len()
                > PIPE_BUFFER_BYTES as usize
        );
        let mut child = helper(&session, "helper");
        let result = smol::block_on(session.wait_for_exit(
            &WindowsTaskActor::from_std_child(&child).expect("child handle"),
            &request,
        ));
        let actual = child.wait().expect("helper exit");
        assert!(result.expect("complete request").success());
        assert!(actual.success());
        assert!(directory.path().join("started").is_file());
    }

    #[test]
    fn coverage_task_completion_refuses_a_pipe_outside_the_parent() {
        let session = WindowsCoverageTaskCompletion::bind().expect("bind");
        let result = smol::block_on(connect(&session.id, &session.token));
        assert!(matches!(result, Err(error) if error.kind() == io::ErrorKind::PermissionDenied));
        session
            .pipe
            .require_closed()
            .expect("no registration leaked");
    }

    #[test]
    fn coverage_task_completion_denies_a_different_process_image() {
        let directory = tempfile::tempdir().expect("selected cwd");
        let copy = directory.path().join("other.exe");
        std::fs::copy(std::env::current_exe().expect("image"), &copy).expect("copy fixture image");
        let session = WindowsCoverageTaskCompletion::bind().expect("bind");
        let mut child = spawn_image(&copy, &session, "helper");
        let result = smol::block_on(session.wait_for_exit(
            &WindowsTaskActor::from_std_child(&child).expect("child handle"),
            &invocation(directory.path(), 0),
        ));
        assert_eq!(child.wait().expect("helper exit").code(), Some(91));
        assert!(result.is_err());
        assert!(!directory.path().join("started").exists());
    }

    #[test]
    fn coverage_task_completion_dropping_the_host_stops_the_workload() {
        let directory = tempfile::tempdir().expect("selected cwd");
        let session = WindowsCoverageTaskCompletion::bind().expect("bind");
        let mut child = helper(&session, "helper");
        let mut request = invocation(directory.path(), 0);
        request.environment.insert("HOLD_CHILD".into(), "1".into());
        let report = CoverageTaskReportReservation::new(128).expect("reserve");
        let path = report.path();
        request
            .arguments
            .push(path.to_str().expect("report path").to_owned());
        let guard = smol::block_on(async {
            let deadline = Instant::now() + REGISTRATION_LIMIT;
            let watch = async {
                while !directory
                    .path()
                    .join("started")
                    .try_exists()
                    .expect("inspect start")
                {
                    poll_again(deadline).await.expect("workload start");
                }
                let file = File::open(directory.path().join("held")).expect("child resource");
                assert_eq!(std::fs::read(&path).expect("in-flight report"), b"{}");
                assert!(matches!(
                    file.try_lock(),
                    Err(std::fs::TryLockError::WouldBlock)
                ));
                file
            };
            let observe = async {
                let result = session
                    .observe(&mut child, &request, report)
                    .await
                    .map(|(status, _)| status);
                panic!("workload returned before observer drop: {result:?}");
            };
            futures_lite::future::race(watch, observe).await
        });
        let deadline = Instant::now() + REGISTRATION_LIMIT;
        let status = loop {
            if let Some(status) = child.try_wait().expect("poll helper") {
                break status;
            }
            assert!(Instant::now() < deadline, "helper survived host loss");
            std::thread::sleep(Duration::from_millis(10));
        };
        assert_eq!(status.code(), Some(91));
        guard.try_lock().expect("workload released its lock");
        assert_report_removed(&path);
    }

    #[test]
    fn coverage_task_completion_matches_actual_child_exit() {
        for code in [0, 7] {
            let directory = tempfile::tempdir().expect("selected cwd");
            let session = WindowsCoverageTaskCompletion::bind().expect("bind");
            let mut child = helper(&session, "helper");
            let result = smol::block_on(session.wait_for_exit(
                &WindowsTaskActor::from_std_child(&child).expect("child handle"),
                &invocation(directory.path(), code),
            ));
            let actual = child.wait().expect("reap helper");
            assert_eq!(result.expect("actual coverage receipt"), actual);
            assert_eq!(actual.code(), Some(code));
            assert!(directory.path().join("started").is_file());
        }
    }

    #[test]
    fn coverage_task_completion_denies_expired_session_and_invalid_receipts() {
        for role in [
            "wrong_token",
            "wrong_receipt",
            "false_exit",
            "replay",
            "late_replay",
        ] {
            let directory = tempfile::tempdir().expect("selected cwd");
            let session = WindowsCoverageTaskCompletion::bind().expect("bind");
            let mut child = helper(&session, role);
            let result = smol::block_on(session.wait_for_exit(
                &WindowsTaskActor::from_std_child(&child).expect("child handle"),
                &invocation(directory.path(), 0),
            ));
            let actual = child.wait().expect("reap helper");
            assert_eq!(
                result.expect_err(role).kind(),
                io::ErrorKind::PermissionDenied,
                "{role}"
            );
            assert_eq!(
                actual.code(),
                Some(match role {
                    "false_exit" => 7,
                    "late_replay" => 0,
                    _ => 91,
                }),
                "{role}"
            );
            assert!(!directory.path().join("started").exists());
        }
    }

    #[test]
    fn coverage_task_completion_denies_another_live_helper_with_the_same_token() {
        let directory = tempfile::tempdir().expect("selected cwd");
        let session = WindowsCoverageTaskCompletion::bind().expect("bind");
        let other = WindowsCoverageTaskCompletion::bind().expect("other endpoint");
        let mut expected = helper(&other, "helper");
        let mut wrong = helper(&session, "helper");
        let result = smol::block_on(session.wait_for_exit(
            &WindowsTaskActor::from_std_child(&expected).expect("child handle"),
            &invocation(directory.path(), 0),
        ));
        drop(other);
        assert_eq!(wrong.wait().expect("wrong child exit").code(), Some(91));
        assert_eq!(
            expected.wait().expect("original child exit").code(),
            Some(91)
        );
        assert_eq!(
            result.expect_err("wrong child").kind(),
            io::ErrorKind::PermissionDenied
        );
        assert!(!directory.path().join("started").exists());
    }
}
