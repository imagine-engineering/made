use std::{
    fs::{File, Metadata},
    io::{self, Read as _},
    os::windows::{
        fs::{MetadataExt as _, OpenOptionsExt as _},
        io::AsRawHandle as _,
    },
    path::{Path, PathBuf},
};
use windows_sys::Win32::Storage::FileSystem::{
    FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT,
    FILE_ID_INFO, FILE_SHARE_READ, FILE_SHARE_WRITE, FILE_STANDARD_INFO, FileIdInfo,
    FileStandardInfo, GetFileInformationByHandleEx,
};

fn changed() -> io::Error {
    io::Error::other("Coverage Task report or directory changed")
}

fn identity(file: &File) -> io::Result<(u64, [u8; 16])> {
    let mut id = FILE_ID_INFO::default();
    if unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FileIdInfo,
            (&raw mut id).cast(),
            size_of::<FILE_ID_INFO>() as u32,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok((id.VolumeSerialNumber, id.FileId.Identifier))
}

fn check_file(file: &File) -> io::Result<Metadata> {
    let mut info = FILE_STANDARD_INFO::default();
    if unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FileStandardInfo,
            (&raw mut info).cast(),
            size_of::<FILE_STANDARD_INFO>() as u32,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    let metadata = file.metadata()?;
    if info.DeletePending
        || info.NumberOfLinks != 1
        || !metadata.is_file()
        || metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
    {
        return Err(changed());
    }
    Ok(metadata)
}

fn open_directory(path: &Path) -> io::Result<File> {
    let directory = File::options()
        .read(true)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)?;
    let metadata = directory.metadata()?;
    if !metadata.is_dir() || metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(changed());
    }
    Ok(directory)
}

pub(super) struct TaskArtifactDirectory {
    handle: File,
    directory: tempfile::TempDir,
}

impl TaskArtifactDirectory {
    pub(super) fn new(prefix: &str) -> io::Result<Self> {
        let directory = tempfile::Builder::new().prefix(prefix).tempdir()?;
        let handle = open_directory(directory.path())?;
        Ok(Self { handle, directory })
    }

    pub(super) fn path(&self, name: &str) -> PathBuf {
        self.directory.path().join(name)
    }

    fn validate(&self) -> io::Result<()> {
        if identity(&self.handle)? != identity(&open_directory(self.directory.path())?)? {
            return Err(changed());
        }
        Ok(())
    }
}

pub(super) struct TaskArtifactFile {
    file: File,
    pub(super) name: &'static str,
    byte_limit: usize,
}

impl TaskArtifactFile {
    pub(super) fn reserve(
        directory: &TaskArtifactDirectory,
        name: &'static str,
        _label: &'static str,
        byte_limit: usize,
    ) -> io::Result<Self> {
        let path = directory.path(name);
        let created = File::options()
            .write(true)
            .create_new(true)
            .share_mode(FILE_SHARE_READ)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(&path)?;
        // Keep the name pinned while allowing the collector to write. Keeping
        // the creator's write access would prevent excluding writers at seal.
        let file = File::options()
            .read(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(&path)?;
        if identity(&created)? != identity(&file)? {
            return Err(changed());
        }
        drop(created);
        let report = Self {
            file,
            name,
            byte_limit,
        };
        report.checked_metadata(directory)?;
        Ok(report)
    }

    fn reader(&self, directory: &TaskArtifactDirectory) -> io::Result<File> {
        directory.validate()?;
        let reader = File::options()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(directory.path(self.name))?;
        if identity(&self.file)? != identity(&reader)? {
            return Err(changed());
        }
        Ok(reader)
    }

    pub(super) fn checked_metadata(
        &self,
        directory: &TaskArtifactDirectory,
    ) -> io::Result<Metadata> {
        check_file(&self.reader(directory)?)
    }

    pub(super) fn read_version(
        &self,
        directory: &TaskArtifactDirectory,
        before: &Metadata,
    ) -> io::Result<Vec<u8>> {
        let length = usize::try_from(before.len())
            .ok()
            .filter(|length| (1..=self.byte_limit).contains(length))
            .ok_or_else(|| {
                io::Error::other("Coverage Task report is empty or exceeds its limit")
            })?;
        let mut reader = self.reader(directory)?;
        let mut bytes = vec![0; length];
        reader.read_exact(&mut bytes)?;
        let after = self.checked_metadata(directory)?;
        if before.len() != after.len() || before.last_write_time() != after.last_write_time() {
            return Err(changed());
        }
        Ok(bytes)
    }
}
