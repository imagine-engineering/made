#![cfg(target_os = "macos")]

use std::{
    fs::{self, File},
    io::{self, Write},
    mem,
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd},
        unix::{
            fs::{FileExt as _, MetadataExt as _},
            net::{UnixListener, UnixStream},
        },
    },
    path::{Path, PathBuf},
    process::ExitStatus,
    time::{Duration, Instant},
};

use native_task_helper::task_actor::{MacOsTaskCodeDirectory, MacOsTaskImage, OriginalTaskActor};
use sha2::{Digest as _, Sha256};
use smol::process::{Child, Command};

const DEADLINE: Duration = Duration::from_secs(5);
const CS_OPS_STATUS: u32 = 0;
const CS_OPS_CDHASH: u32 = 5;
const CS_OPS_PIDOFFSET: u32 = 6;
const CS_VALID: u32 = 1;
const LC_CODE_SIGNATURE: u32 = 0x1d;

const CHILD_SOURCE: &str = r#"
#include <dlfcn.h>
#include <fcntl.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#ifdef FIXTURE_LIBRARY
int fixture_function(void) { return 12; }
#else
int main(int argc, char **argv) {
    if (argc < 2) return 90;
    if (argc > 3 && dlopen(argv[3], RTLD_NOW | RTLD_LOCAL) == NULL) return 91;
    struct sockaddr_un endpoint = {.sun_family = AF_UNIX};
    if (strlen(argv[1]) >= sizeof(endpoint.sun_path)) return 92;
    strcpy(endpoint.sun_path, argv[1]);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0 || fcntl(fd, F_SETFD, FD_CLOEXEC) != 0 ||
        connect(fd, (struct sockaddr *)&endpoint, sizeof(endpoint)) != 0) return 93;
    char command;
    if (read(fd, &command, 1) != 1) return 94;
    if (command == 'E' && argc > 2) {
        execl(argv[2], argv[2], argv[1], (char *)0);
        return 95;
    }
    return command == 'Q' ? FIXTURE_EXIT : 96;
}
#endif
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct AuditToken([u32; 8]);

#[link(name = "bsm")]
unsafe extern "C" {
    fn audit_token_to_pid(token: AuditToken) -> libc::pid_t;
    fn audit_token_to_pidversion(token: AuditToken) -> libc::c_int;
    fn audit_token_to_euid(token: AuditToken) -> libc::uid_t;
}

unsafe extern "C" {
    fn csops_audittoken(
        pid: libc::pid_t,
        operation: libc::c_uint,
        output: *mut libc::c_void,
        size: libc::size_t,
        token: *mut AuditToken,
    ) -> libc::c_int;
}

struct Fixture {
    directory: tempfile::TempDir,
    listener: UnixListener,
    endpoint: PathBuf,
}

struct StandardFixtureChild(std::process::Child);

impl Drop for StandardFixtureChild {
    fn drop(&mut self) {
        match self.0.try_wait() {
            Ok(Some(_)) => return,
            Err(error) => {
                eprintln!("Failed to check the standard child fixture: {error}");
                return;
            }
            Ok(None) => {}
        }
        if let Err(error) = self.0.kill() {
            eprintln!("Failed to kill the standard child fixture: {error}");
        }
        if let Err(error) = self.0.wait() {
            eprintln!("Failed to reap the standard child fixture: {error}");
        }
    }
}

impl Fixture {
    fn new() -> io::Result<Self> {
        let directory = tempfile::tempdir_in("/private/tmp")?;
        let endpoint = directory.path().join("actor.sock");
        let listener = UnixListener::bind(&endpoint)?;
        fs::write(directory.path().join("actor.c"), CHILD_SOURCE)?;
        Ok(Self {
            directory,
            listener,
            endpoint,
        })
    }

    fn build(&self, name: &str, arguments: &[&str]) -> io::Result<PathBuf> {
        let file = self.directory.path().join(name);
        let mut compiler = Command::new("/usr/bin/xcrun");
        compiler
            .args(["clang", "-std=gnu17", "-Wall", "-Wextra", "-Werror"])
            .args(arguments)
            .arg(self.directory.path().join("actor.c"))
            .arg("-o")
            .arg(&file);
        run(&mut compiler)?;
        sign(&file)?;
        Ok(file)
    }

    fn spawn(&self, executable: &Path, arguments: &[&Path]) -> io::Result<(Child, UnixStream)> {
        Ok((self.launch(executable, arguments)?, self.accept()?))
    }

    fn launch(&self, executable: &Path, arguments: &[&Path]) -> io::Result<Child> {
        Command::new(executable)
            .arg(&self.endpoint)
            .args(arguments)
            .kill_on_drop(true)
            .reap_on_drop(true)
            .spawn()
    }

    fn accept(&self) -> io::Result<UnixStream> {
        let mut descriptor = libc::pollfd {
            fd: self.listener.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // The fixture child connects before waiting for a command.
        match unsafe { libc::poll(&mut descriptor, 1, DEADLINE.as_millis() as i32) } {
            1 if descriptor.revents & libc::POLLIN != 0 => {
                self.listener.accept().map(|(stream, _)| stream)
            }
            -1 => Err(io::Error::last_os_error()),
            _ => Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "signed fixture never connected",
            )),
        }
    }
}

fn run(command: &mut Command) -> io::Result<()> {
    let output = smol::block_on(command.output())?;
    if output.status.success() {
        return Ok(());
    }
    Err(io::Error::other(format!(
        "{command:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    )))
}

fn sign(image: &Path) -> io::Result<()> {
    run(Command::new("/usr/bin/codesign")
        .args(["--force", "--sign", "-"])
        .arg(image))?;
    run(Command::new("/usr/bin/codesign")
        .args(["--verify", "--strict"])
        .arg(image))
}

fn peer_token(peer: &UnixStream, child: &Child) -> io::Result<AuditToken> {
    let mut token = AuditToken([0; 8]);
    let mut size = mem::size_of::<AuditToken>() as libc::socklen_t;
    if unsafe {
        libc::getsockopt(
            peer.as_raw_fd(),
            libc::SOL_LOCAL,
            libc::LOCAL_PEERTOKEN,
            (&mut token as *mut AuditToken).cast(),
            &mut size,
        )
    } != 0
    {
        return Err(io::Error::last_os_error());
    }
    assert_eq!(size as usize, mem::size_of::<AuditToken>());
    assert_eq!(unsafe { audit_token_to_pid(token) }, child.id() as i32);
    assert_eq!(unsafe { audit_token_to_euid(token) }, unsafe {
        libc::geteuid()
    });
    assert_ne!(unsafe { audit_token_to_pidversion(token) }, 0);
    Ok(token)
}

fn cdhash(process_id: u32, mut token: AuditToken) -> io::Result<[u8; 20]> {
    let mut hash = [0_u8; 20];
    if unsafe {
        csops_audittoken(
            process_id as i32,
            CS_OPS_CDHASH,
            hash.as_mut_ptr().cast(),
            hash.len(),
            &mut token,
        )
    } != 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(hash)
}

fn main_image(child: &Child, mut token: AuditToken) -> io::Result<(u64, [u8; 20])> {
    let mut flags = 0_u32;
    let mut offset = 0_i64;
    let process_id = child.id();
    if unsafe {
        csops_audittoken(
            process_id as i32,
            CS_OPS_STATUS,
            (&mut flags as *mut u32).cast(),
            mem::size_of_val(&flags),
            &mut token,
        ) != 0
            || csops_audittoken(
                process_id as i32,
                CS_OPS_PIDOFFSET,
                (&mut offset as *mut i64).cast(),
                mem::size_of_val(&offset),
                &mut token,
            ) != 0
    } {
        return Err(io::Error::last_os_error());
    }
    assert_eq!(flags & CS_VALID, CS_VALID);
    let offset = offset.try_into().map_err(io::Error::other)?;
    Ok((offset, cdhash(process_id, token)?))
}

fn bytes_at(file: &File, offset: u64, size: usize) -> io::Result<Vec<u8>> {
    if size > 1024 * 1024 {
        return Err(io::Error::other("signed fixture read exceeds its bound"));
    }
    let mut bytes = vec![0; size];
    file.read_exact_at(&mut bytes, offset)?;
    Ok(bytes)
}

fn word(bytes: &[u8], offset: usize, big_endian: bool) -> io::Result<u32> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| io::Error::other("fixture word overflow"))?;
    let bytes = bytes
        .get(offset..end)
        .ok_or_else(|| io::Error::other("missing fixture word"))?;
    let bytes = bytes.try_into().map_err(io::Error::other)?;
    Ok(if big_endian {
        u32::from_be_bytes(bytes)
    } else {
        u32::from_le_bytes(bytes)
    })
}

fn fixture_code_directory(file: &File, slice_offset: u64) -> io::Result<[u8; 20]> {
    // The controlled clang fixtures use a 64-bit little-endian Mach-O and one SHA-256 CodeDirectory.
    let header = bytes_at(file, slice_offset, 32)?;
    assert_eq!(word(&header, 0, false)?, 0xfeed_facf);
    let commands = bytes_at(file, slice_offset + 32, word(&header, 20, false)? as usize)?;
    let mut offset = 0;
    for _ in 0..word(&header, 16, false)? {
        let command = word(&commands, offset, false)?;
        let size = word(&commands, offset + 4, false)? as usize;
        if size < 8 || size > commands.len().saturating_sub(offset) {
            return Err(io::Error::other("invalid signed fixture load command"));
        }
        if command == LC_CODE_SIGNATURE && size >= 16 {
            let signature_offset = word(&commands, offset + 8, false)?;
            let signature_size = word(&commands, offset + 12, false)?;
            let signature = bytes_at(
                file,
                slice_offset + u64::from(signature_offset),
                signature_size as usize,
            )?;
            assert_eq!(word(&signature, 0, true)?, 0xfade_0cc0);
            for index in 0..word(&signature, 8, true)? as usize {
                let slot = 12 + index * 8;
                if word(&signature, slot, true)? != 0 {
                    continue;
                }
                let location = word(&signature, slot + 4, true)? as usize;
                assert_eq!(word(&signature, location, true)?, 0xfade_0c02);
                let length = word(&signature, location + 4, true)? as usize;
                let directory = signature.get(location..location + length).ok_or_else(|| {
                    io::Error::other("signed fixture CodeDirectory is incomplete")
                })?;
                assert_eq!(directory.get(37), Some(&2));
                return Sha256::digest(directory)[..20]
                    .try_into()
                    .map_err(io::Error::other);
            }
        }
        offset += size;
    }
    Err(io::Error::other(
        "no primary CodeDirectory in the signed fixture",
    ))
}

fn admitted_image(file: File, slice_offsets: &[u64]) -> io::Result<MacOsTaskImage> {
    MacOsTaskImage::from_retained_file(file, |retained| {
        slice_offsets
            .iter()
            .map(|&slice_offset| {
                Ok(MacOsTaskCodeDirectory {
                    slice_offset,
                    cdhash: fixture_code_directory(retained, slice_offset)?,
                })
            })
            .collect()
    })
}

#[expect(
    clippy::disallowed_methods,
    reason = "The libtest fixture waits on a real OS child outside the GPUI scheduler"
)]
fn finish(mut child: Child, mut peer: UnixStream) -> io::Result<ExitStatus> {
    peer.write_all(b"Q")?;
    smol::block_on(futures_lite::future::race(child.status(), async {
        smol::Timer::after(DEADLINE).await;
        Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "original fixture did not exit",
        ))
    }))
}

fn watch_exec(child: &Child) -> io::Result<OwnedFd> {
    let descriptor = unsafe { libc::kqueue() };
    if descriptor < 0 {
        return Err(io::Error::last_os_error());
    }
    let queue = unsafe { OwnedFd::from_raw_fd(descriptor) };
    if unsafe { libc::fcntl(queue.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let registration = libc::kevent {
        ident: child.id() as libc::uintptr_t,
        filter: libc::EVFILT_PROC,
        flags: libc::EV_ADD | libc::EV_ONESHOT,
        fflags: libc::NOTE_EXEC,
        data: 0,
        udata: std::ptr::null_mut(),
    };
    if unsafe {
        libc::kevent(
            queue.as_raw_fd(),
            &registration,
            1,
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
        )
    } != 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(queue)
}

#[test]
#[ignore = "requires native Xcode signing and a real macOS child process"]
#[expect(
    clippy::disallowed_methods,
    reason = "This test must exercise the std Child used by the PTY spawn owner"
)]
fn standard_child_is_pinned_before_the_owner_wait() -> io::Result<()> {
    let fixture = Fixture::new()?;
    let executable = fixture.build("standard", &["-DFIXTURE_EXIT=81"])?;
    let image = admitted_image(File::open(&executable)?, &[0])?;
    let mut child = StandardFixtureChild(
        std::process::Command::new(executable)
            .arg(&fixture.endpoint)
            .spawn()?,
    );
    let actor = OriginalTaskActor::from_macos_std_child(&mut child.0, &image)?;
    let mut peer = fixture.accept()?;
    let mut actor = actor.authenticate_peer(&peer)?;
    actor.revalidate()?;
    peer.write_all(b"Q")?;
    let deadline = Instant::now() + DEADLINE;
    let outcome = loop {
        if let Some(outcome) = child.0.try_wait()? {
            break outcome;
        }
        if Instant::now() >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "standard child fixture did not exit",
            ));
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    assert_eq!(outcome.code(), Some(81));
    assert_eq!(
        actor
            .revalidate()
            .expect_err("original child exited")
            .kind(),
        io::ErrorKind::NotConnected
    );
    assert!(
        matches!(OriginalTaskActor::from_macos_std_child(&mut child.0, &image),
        Err(error) if error.kind() == io::ErrorKind::NotConnected)
    );
    Ok(())
}

#[test]
#[ignore = "requires native Xcode signing and a real macOS child process"]
fn retained_main_matches_after_path_replacement() -> io::Result<()> {
    let fixture = Fixture::new()?;
    let executable = fixture.build("original", &["-DFIXTURE_EXIT=0"])?;
    let replacement = fixture.build("replacement", &["-DFIXTURE_EXIT=81"])?;
    let retained = File::open(&executable)?;
    let image = admitted_image(retained.try_clone()?, &[0])?;
    let mut child = fixture.launch(&executable, &[])?;
    let actor = OriginalTaskActor::from_macos_smol_child(&mut child, &image)?;
    let peer = fixture.accept()?;
    let mut actor = actor.authenticate_peer(&peer)?;
    let token = peer_token(&peer, &child)?;
    let (offset, original) = main_image(&child, token)?;
    assert_eq!(original, fixture_code_directory(&retained, offset)?);
    fs::rename(replacement, &executable)?;
    let replaced = File::open(&executable)?;
    assert_ne!(retained.metadata()?.ino(), replaced.metadata()?.ino());
    assert_ne!(original, fixture_code_directory(&replaced, offset)?);
    assert_eq!(main_image(&child, token)?, (offset, original));
    assert_eq!(original, fixture_code_directory(&retained, offset)?);
    assert_eq!(
        actor.revalidate().expect_err("replaced admission").kind(),
        io::ErrorKind::PermissionDenied
    );
    assert!(finish(child, peer)?.success());
    Ok(())
}

#[test]
#[ignore = "requires native Xcode signing and a real macOS child process"]
fn foreign_and_reaped_child_audit_tokens_are_rejected() -> io::Result<()> {
    let fixture = Fixture::new()?;
    let executable = fixture.build("original", &["-DFIXTURE_EXIT=0"])?;
    let other = fixture.build("other", &["-DFIXTURE_EXIT=81"])?;
    let image = admitted_image(File::open(&executable)?, &[0])?;
    let mut child = fixture.launch(&executable, &[])?;
    let wrong_actor = OriginalTaskActor::from_macos_smol_child(&mut child, &image)?;
    let actor = OriginalTaskActor::from_macos_smol_child(&mut child, &image)?;
    let peer = fixture.accept()?;
    let (other_child, other_peer) = fixture.spawn(&other, &[])?;
    assert!(
        matches!(wrong_actor.authenticate_peer(&other_peer), Err(error) if error.kind() == io::ErrorKind::PermissionDenied)
    );
    let mut actor = actor.authenticate_peer(&peer)?;
    let token = peer_token(&peer, &child)?;
    let other_token = peer_token(&other_peer, &other_child)?;
    let process_id = child.id();
    assert_ne!(
        cdhash(process_id, token)?,
        cdhash(other_child.id(), other_token)?
    );
    assert_eq!(
        cdhash(process_id, other_token)
            .expect_err("foreign audit token")
            .raw_os_error(),
        Some(libc::ESRCH)
    );
    assert!(finish(child, peer)?.success());
    assert_eq!(
        actor
            .revalidate()
            .expect_err("original child exited")
            .kind(),
        io::ErrorKind::NotConnected
    );
    assert_eq!(
        cdhash(process_id, token)
            .expect_err("reaped child")
            .raw_os_error(),
        Some(libc::ESRCH)
    );
    assert_eq!(finish(other_child, other_peer)?.code(), Some(81));
    Ok(())
}

#[test]
#[ignore = "requires native Xcode signing and a real macOS child process"]
fn original_child_exec_changes_the_kernel_image() -> io::Result<()> {
    let fixture = Fixture::new()?;
    let executable = fixture.build("original", &["-DFIXTURE_EXIT=0"])?;
    let next = fixture.build("next", &["-DFIXTURE_EXIT=81"])?;
    let image = admitted_image(File::open(&executable)?, &[0])?;
    let mut child = fixture.launch(&executable, &[&next])?;
    let actor = OriginalTaskActor::from_macos_smol_child(&mut child, &image)?;
    let mut peer = fixture.accept()?;
    let mut actor = actor.authenticate_peer(&peer)?;
    let before = main_image(&child, peer_token(&peer, &child)?)?;
    let queue = watch_exec(&child)?;
    peer.write_all(b"E")?;
    let mut event = mem::MaybeUninit::<libc::kevent>::uninit();
    let timeout = libc::timespec {
        tv_sec: DEADLINE.as_secs() as libc::time_t,
        tv_nsec: 0,
    };
    let ready = unsafe {
        libc::kevent(
            queue.as_raw_fd(),
            std::ptr::null(),
            0,
            event.as_mut_ptr(),
            1,
            &timeout,
        )
    };
    assert_eq!(ready, 1, "the original child must emit an exec event");
    let event = unsafe { event.assume_init() };
    let child_identity = event.ident;
    let filter = event.filter;
    assert_eq!(child_identity, child.id() as libc::uintptr_t);
    assert_eq!(filter, libc::EVFILT_PROC);
    assert_eq!(event.flags & libc::EV_ERROR, 0);
    assert_eq!(event.fflags & libc::NOTE_EXEC, libc::NOTE_EXEC);
    let peer = fixture.accept()?;
    let (offset, after) = main_image(&child, peer_token(&peer, &child)?)?;
    assert_ne!(after, before.1);
    assert_eq!(after, fixture_code_directory(&File::open(next)?, offset)?);
    assert_eq!(
        actor
            .revalidate()
            .expect_err("exec retires admission")
            .kind(),
        io::ErrorKind::PermissionDenied
    );
    assert_eq!(finish(child, peer)?.code(), Some(81));
    Ok(())
}

#[test]
#[ignore = "requires native Xcode signing and a real macOS child process"]
fn original_child_exec_to_same_image_retires_admission() -> io::Result<()> {
    let fixture = Fixture::new()?;
    let executable = fixture.build("original", &["-DFIXTURE_EXIT=0"])?;
    let image = admitted_image(File::open(&executable)?, &[0])?;
    let mut child = fixture.launch(&executable, &[&executable])?;
    let actor = OriginalTaskActor::from_macos_smol_child(&mut child, &image)?;
    let mut peer = fixture.accept()?;
    let mut actor = actor.authenticate_peer(&peer)?;
    let before = main_image(&child, peer_token(&peer, &child)?)?;
    peer.write_all(b"E")?;
    let peer = fixture.accept()?;
    assert_eq!(main_image(&child, peer_token(&peer, &child)?)?, before);
    for _ in 0..2 {
        assert_eq!(
            actor
                .revalidate()
                .expect_err("exec retires admission")
                .kind(),
            io::ErrorKind::PermissionDenied
        );
    }
    assert!(finish(child, peer)?.success());
    Ok(())
}

#[test]
#[ignore = "requires native Xcode signing and a real macOS child process"]
fn loaded_library_does_not_substitute_for_main_image() -> io::Result<()> {
    let fixture = Fixture::new()?;
    let executable = fixture.build("main", &["-DFIXTURE_EXIT=0"])?;
    let library = fixture.build("approved.dylib", &["-dynamiclib", "-DFIXTURE_LIBRARY"])?;
    let wrong_image = admitted_image(File::open(&library)?, &[0])?;
    let mut child = fixture.launch(&executable, &[&executable, &library])?;
    let wrong_actor = OriginalTaskActor::from_macos_smol_child(&mut child, &wrong_image)?;
    let peer = fixture.accept()?;
    assert!(
        matches!(wrong_actor.authenticate_peer(&peer), Err(error) if error.kind() == io::ErrorKind::PermissionDenied)
    );
    let (offset, actual) = main_image(&child, peer_token(&peer, &child)?)?;
    assert_eq!(
        actual,
        fixture_code_directory(&File::open(executable)?, offset)?
    );
    assert_ne!(actual, fixture_code_directory(&File::open(library)?, 0)?);
    assert!(finish(child, peer)?.success());
    Ok(())
}

#[test]
#[ignore = "requires native Xcode clang, lipo, signing and a real macOS child process"]
fn universal_main_matches_the_kernel_selected_slice() -> io::Result<()> {
    let fixture = Fixture::new()?;
    let arm = fixture.build("arm", &["-arch", "arm64", "-DFIXTURE_EXIT=0"])?;
    let intel = fixture.build("intel", &["-arch", "x86_64", "-DFIXTURE_EXIT=0"])?;
    let universal = fixture.directory.path().join("universal");
    run(Command::new("/usr/bin/xcrun")
        .args(["lipo", "-create"])
        .args([arm, intel])
        .arg("-output")
        .arg(&universal))?;
    sign(&universal)?;
    let retained = File::open(&universal)?;
    let header = bytes_at(&retained, 0, 48)?;
    assert_eq!(word(&header, 0, true)?, 0xcafe_babe);
    assert_eq!(word(&header, 4, true)?, 2);
    let slice_offsets = [
        word(&header, 16, true)?.into(),
        word(&header, 36, true)?.into(),
    ];
    let image = admitted_image(retained.try_clone()?, &slice_offsets)?;
    let mut child = fixture.launch(&universal, &[])?;
    let actor = OriginalTaskActor::from_macos_smol_child(&mut child, &image)?;
    let peer = fixture.accept()?;
    let mut actor = actor.authenticate_peer(&peer)?;
    let (offset, actual) = main_image(&child, peer_token(&peer, &child)?)?;
    assert!(
        offset > 0,
        "a universal selected slice must follow the fat header"
    );
    assert_eq!(actual, fixture_code_directory(&retained, offset)?);
    let foreign_offset = slice_offsets
        .into_iter()
        .find(|slice| *slice != offset)
        .ok_or_else(|| io::Error::other("fixture must have two slices"))?;
    let wrong_slice = MacOsTaskImage::from_retained_file(retained, |_| {
        Ok(vec![MacOsTaskCodeDirectory {
            slice_offset: foreign_offset,
            cdhash: actual,
        }])
    })?;
    let wrong_actor = OriginalTaskActor::from_macos_smol_child(&mut child, &wrong_slice)?;
    assert!(
        matches!(wrong_actor.authenticate_peer(&peer), Err(error) if error.kind() == io::ErrorKind::PermissionDenied)
    );
    actor.revalidate()?;
    assert!(finish(child, peer)?.success());
    Ok(())
}

#[test]
#[ignore = "requires native Xcode signing and a real macOS child process"]
fn running_host_seal_rejects_another_signed_executable() -> io::Result<()> {
    let fixture = Fixture::new()?;
    let executable = fixture.build("other-signed-executable", &["-DFIXTURE_EXIT=0"])?;
    let host = std::env::current_exe()?;
    let trusted = MacOsTaskImage::from_running_host(File::open(host)?, fixture_code_directory)?;
    trusted.revalidate_running_host()?;
    let other = MacOsTaskImage::from_running_host(File::open(executable)?, fixture_code_directory);
    assert!(matches!(other, Err(error) if error.kind() == io::ErrorKind::PermissionDenied));
    Ok(())
}
