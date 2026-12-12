use crate::task_completion::TaskBuildInvocation;
use sha2::{Digest as _, Sha256};
use std::{
    io,
    path::{Path, PathBuf},
};

#[cfg(unix)]
use std::{
    fs::{self, File, Metadata},
    os::unix::fs::{FileExt as _, MetadataExt as _, OpenOptionsExt as _, PermissionsExt as _},
};
#[cfg(windows)]
mod windows;
#[cfg(windows)]
use windows::{TaskArtifactDirectory, TaskArtifactFile};

const MAX_COVERAGE_BYTES: usize = 32 * 1024 * 1024;

#[cfg(unix)]
pub(crate) struct TaskArtifactDirectory {
    directory: tempfile::TempDir,
    identity: Metadata,
}

#[cfg(unix)]
impl TaskArtifactDirectory {
    pub(crate) fn new(prefix: &str) -> io::Result<Self> {
        let directory = tempfile::Builder::new().prefix(prefix).tempdir_in("/tmp")?;
        fs::set_permissions(directory.path(), fs::Permissions::from_mode(0o700))?;
        let identity = fs::symlink_metadata(directory.path())?;
        Ok(Self {
            directory,
            identity,
        })
    }

    pub(crate) fn path(&self, name: &str) -> PathBuf {
        self.directory.path().join(name)
    }

    fn validate(&self) -> io::Result<()> {
        let current = fs::symlink_metadata(self.directory.path())?;
        if !current.is_dir()
            || current.dev() != self.identity.dev()
            || current.ino() != self.identity.ino()
            || current.mode() & 0o077 != 0
        {
            return Err(io::Error::other("Native Task artifact directory changed"));
        }
        Ok(())
    }
}

#[cfg(unix)]
pub(crate) struct TaskArtifactFile {
    file: File,
    pub(crate) name: &'static str,
    label: &'static str,
    byte_limit: usize,
}

#[cfg(unix)]
impl TaskArtifactFile {
    pub(crate) fn reserve(
        directory: &TaskArtifactDirectory,
        name: &'static str,
        label: &'static str,
        byte_limit: usize,
    ) -> io::Result<Self> {
        let file = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(directory.path(name))?;
        Ok(Self {
            file,
            name,
            label,
            byte_limit,
        })
    }

    pub(crate) fn checked_metadata(
        &self,
        directory: &TaskArtifactDirectory,
    ) -> io::Result<Metadata> {
        directory.validate()?;
        let named = fs::symlink_metadata(directory.path(self.name))?;
        let held = self.file.metadata()?;
        if !named.is_file()
            || named.nlink() != 1
            || named.mode() & 0o077 != 0
            || !same_artifact_version(&named, &held)
        {
            return Err(io::Error::other(format!("{} was replaced", self.label)));
        }
        Ok(held)
    }

    pub(crate) fn read_version(
        &self,
        directory: &TaskArtifactDirectory,
        before: &Metadata,
    ) -> io::Result<Vec<u8>> {
        let length = usize::try_from(before.len())
            .ok()
            .filter(|length| (1..=self.byte_limit).contains(length))
            .ok_or_else(|| {
                io::Error::other(format!("{} is empty or exceeds its limit", self.label))
            })?;
        let mut bytes = vec![0; length];
        self.file.read_exact_at(&mut bytes, 0)?;
        if !same_artifact_version(before, &self.checked_metadata(directory)?) {
            return Err(io::Error::other(format!(
                "{} changed during read",
                self.label
            )));
        }
        Ok(bytes)
    }
}

#[cfg(unix)]
pub(crate) fn same_artifact_version(left: &Metadata, right: &Metadata) -> bool {
    left.dev() == right.dev()
        && left.ino() == right.ino()
        && left.len() == right.len()
        && left.ctime() == right.ctime()
        && left.ctime_nsec() == right.ctime_nsec()
        && left.mtime() == right.mtime()
        && left.mtime_nsec() == right.mtime_nsec()
}

pub struct CoverageTaskReportReservation {
    // Windows pins both names until their handles close, before TempDir cleanup.
    report: TaskArtifactFile,
    directory: TaskArtifactDirectory,
}

impl CoverageTaskReportReservation {
    pub fn new(byte_limit: usize) -> io::Result<Self> {
        if !(1..=MAX_COVERAGE_BYTES).contains(&byte_limit) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid Coverage Task report limit",
            ));
        }
        let directory = TaskArtifactDirectory::new("zed-coverage-report-")?;
        let report = TaskArtifactFile::reserve(
            &directory,
            "report.json",
            "Coverage Task report",
            byte_limit,
        )?;
        Ok(Self { directory, report })
    }

    pub fn path(&self) -> PathBuf {
        self.directory.path(self.report.name)
    }

    fn read_bytes(&self) -> io::Result<Vec<u8>> {
        let version = self.report.checked_metadata(&self.directory)?;
        self.report.read_version(&self.directory, &version)
    }

    pub(crate) fn validate_invocation(&self, invocation: &TaskBuildInvocation) -> io::Result<()> {
        if self.report.checked_metadata(&self.directory)?.len() != 0
            || !has_unique_path_argument(invocation, &self.path())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Coverage Task invocation does not own its empty report",
            ));
        }
        Ok(())
    }

    pub(crate) fn seal(self) -> io::Result<SealedCoverageTaskReport> {
        let digest = Sha256::digest(self.read_bytes()?).into();
        Ok(SealedCoverageTaskReport {
            reservation: self,
            digest,
        })
    }
}

pub(crate) fn has_unique_path_argument(invocation: &TaskBuildInvocation, path: &Path) -> bool {
    invocation
        .arguments()
        .iter()
        .filter(|argument| std::ffi::OsStr::new(argument) == path.as_os_str())
        .count()
        == 1
}

pub struct SealedCoverageTaskReport {
    reservation: CoverageTaskReportReservation,
    digest: [u8; 32],
}

impl SealedCoverageTaskReport {
    pub fn read(self) -> io::Result<Vec<u8>> {
        let bytes = self.reservation.read_bytes()?;
        let digest: [u8; 32] = Sha256::digest(&bytes).into();
        if digest != self.digest {
            return Err(io::Error::other("Sealed Coverage Task report changed"));
        }
        Ok(bytes)
    }
}
