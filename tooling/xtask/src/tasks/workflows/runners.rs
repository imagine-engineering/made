use gh_workflow::RunsOn;
use serde_json::json;

pub const MADE_CI_LINUX_ARM64: MadeRunner =
    MadeRunner::new("Linux", "ARM64", "made-ci-linux-arm64");
pub const MADE_CI_LINUX_X64: MadeRunner = MadeRunner::new("Linux", "X64", "made-ci-linux-x64");
pub const MADE_CI_MACOS_ARM64: MadeRunner =
    MadeRunner::new("macOS", "ARM64", "made-ci-macos-arm64");
pub const MADE_CI_WINDOWS_X64: MadeRunner =
    MadeRunner::new("Windows", "X64", "made-ci-windows-x64");

pub const MADE_RELEASE_LINUX_ARM64: MadeRunner =
    MadeRunner::new("Linux", "ARM64", "made-release-linux-arm64");
pub const MADE_RELEASE_LINUX_X64: MadeRunner =
    MadeRunner::new("Linux", "X64", "made-release-linux-x64");
pub const MADE_RELEASE_MACOS_ARM64: MadeRunner =
    MadeRunner::new("macOS", "ARM64", "made-release-macos-arm64");
pub const MADE_RELEASE_WINDOWS_X64: MadeRunner =
    MadeRunner::new("Windows", "X64", "made-release-windows-x64");

pub const MADE_MATRIX_RUNNER: MadeRunner = MadeRunner::new(
    "${{ matrix.runner_os }}",
    "${{ matrix.runner_arch }}",
    "${{ matrix.runner }}",
);

#[derive(Clone, Copy)]
pub struct MadeRunner {
    pub os: &'static str,
    pub arch: &'static str,
    pub label: &'static str,
}

impl MadeRunner {
    const fn new(os: &'static str, arch: &'static str, label: &'static str) -> Self {
        Self { os, arch, label }
    }
}

impl From<MadeRunner> for RunsOn {
    fn from(runner: MadeRunner) -> Self {
        json!(["self-hosted", runner.os, runner.arch, runner.label]).into()
    }
}

pub const LINUX_SMALL: Runner = Runner("namespace-profile-2x4-ubuntu-2404");
pub const LINUX_DEFAULT: Runner = LINUX_XL;
pub const LINUX_XL: Runner = Runner("namespace-profile-16x32-ubuntu-2204");
pub const LINUX_LARGE: Runner = Runner("namespace-profile-8x16-ubuntu-2204");
pub const LINUX_MEDIUM: Runner = Runner("namespace-profile-4x8-ubuntu-2204");

// Using Ubuntu 20.04 for minimal glibc version
pub const LINUX_X86_BUNDLER: Runner = Runner("namespace-profile-32x64-ubuntu-2004");
pub const LINUX_ARM_BUNDLER: Runner = Runner("namespace-profile-8x32-ubuntu-2004-arm-m4");

// Larger Ubuntu runner with glibc 2.39 for extension bundling
pub const LINUX_LARGE_RAM: Runner = Runner("namespace-profile-8x32-ubuntu-2404");

pub const MAC_DEFAULT: Runner = Runner("namespace-profile-mac-large");
pub const WINDOWS_DEFAULT: Runner = Runner("self-32vcpu-windows-2022");

pub struct Runner(&'static str);

impl Into<gh_workflow::RunsOn> for Runner {
    fn into(self) -> gh_workflow::RunsOn {
        self.0.into()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Arch {
    X86_64,
    AARCH64,
}

impl std::fmt::Display for Arch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Arch::X86_64 => write!(f, "x86_64"),
            Arch::AARCH64 => write!(f, "aarch64"),
        }
    }
}

impl Arch {
    pub fn linux_bundler(&self) -> Runner {
        match self {
            Arch::X86_64 => LINUX_X86_BUNDLER,
            Arch::AARCH64 => LINUX_ARM_BUNDLER,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Platform {
    Windows,
    Linux,
    Mac,
}

impl std::fmt::Display for Platform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Platform::Windows => write!(f, "windows"),
            Platform::Linux => write!(f, "linux"),
            Platform::Mac => write!(f, "mac"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReleaseChannel {
    Nightly,
}
