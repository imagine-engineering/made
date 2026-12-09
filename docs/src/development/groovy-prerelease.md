# Groovy prerelease preparation

The proposed first version is `0.1.0-rc.1` with tag `groovy-v0.1.0-rc.1`.
Groovy remains planned in the shared catalog. The prerelease requires approval
to enable its three targets and its separate `GROOVY_RELEASE_ENABLED` gate.
The release controller also requires successful exact-commit main-push CI.
The **Release Groovy** workflow accepts a base tag such as `groovy-v0.1.0` and
resolves it to `groovy-v0.1.0-rc.1`. Enter the full tag for a later candidate,
such as `groovy-v0.1.0-rc.2`. Choose **prerelease** and run from `main` after
the required CI passes. The workflow creates the tag on the dispatch commit
or reuses it if it already points to that commit. For a stable macOS release,
select **stable** and enter the base tag, such as `groovy-v0.1.0`.

The release includes signed and notarized macOS by default. Select **Include
unsigned Windows and Linux downloads** to add the manual-install packages.
Use tagless prerelease qualification to prepare all three packages for review.

| Platform            | Proposed asset                                               | Delivery                          |
| ------------------- | ------------------------------------------------------------ | --------------------------------- |
| macOS Apple Silicon | `groovy-v0.1.0-rc.1-macos-aarch64.dmg`                           | Developer ID signed and notarized |
| Windows x86_64      | `groovy-v0.1.0-rc.1-windows-x86_64-unsigned-manual-install.exe`  | Optional unsigned installer       |
| Linux x86_64        | `groovy-v0.1.0-rc.1-linux-x86_64-unsigned-manual-install.tar.gz` | Optional unsigned archive         |

The Windows and Linux assets are manual downloads. Only the signed macOS
asset can enter the Groovy preview update feed, if a Groovy update service
has been configured. Groovy uses the `jvm` updater namespace and the
`dev.ideflavors.jvm.preview` preview application identity.

## Install and set up {#install-and-set-up}

Compare the downloaded package's SHA-256 against the release checksum file.
On macOS and Linux, use `shasum -a 256 <file>` or `sha256sum <file>`. On Windows,
use `Get-FileHash -Algorithm SHA256 <file>` in PowerShell.

- On **macOS**, open the DMG and copy **Groovy Preview** to Applications. Launch
  the installed copy.
- On **Windows**, run the verified installer. It is unsigned, so Windows may
  identify it as an unknown publisher. Open **Groovy Preview** from Start.
- On **Linux**, extract the archive in a directory you own, and run
  `groovy-preview.app/bin/groovy`. Keep the archive's directory structure
  together. The archive contains a desktop entry and hicolor icons.

Install a JDK 21 or newer where the Java language server runs. Maven and
Gradle use the project wrappers and their own configured build JDK. In an
SSH, WSL or container project, configure tools and provider binaries on
the project host. See [Groovy setup and provider settings](./groovy.md).

## Provider delivery and notices {#provider-delivery-and-notices}

The release package inventory should exclude separately supplied language
servers, JDKs and build tools. Record the installed extension and provider
versions, original package hashes and notices during smoke testing.
Use only the approved provider versions for the qualification record.

| Provider         | Qualification binding and delivery                                                                                                                                                                                                                        |
| ---------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Java and JDTLS   | Java extension 6.8.30 and JDTLS 1.61.0. The extension and its Eclipse, Lombok, Gradle and Debug dependencies have separate terms. Retain the Eclipse inventory and each fetched component's notices before offering any bundled delivery.                 |
| Preferred Kotlin | Kotlin extension 0.3.5 with JetBrains Kotlin LSP 271.2085.0. The standalone package is alpha and includes closed-source components. Use the official provider distribution or a user-selected binary. Full-archive redistribution clearance remains open. |
| Alternate Kotlin | fwcd Kotlin language server 1.3.13 is experimental and user-selected. Keep its upstream MIT source notice and separately review the binary dependency notices before any bundled delivery.                                                                |
| Build tools      | Maven 3.9.16, Gradle 8.13 and Groovy companion 0.50.0 are the qualification versions. Use project wrappers and existing host-provider delivery. Review the companion's dependencies and notices before distributing it as a package component.            |

The [provider matrix](./groovy-provider-matrix.md) records the exact binaries,
license findings, and the fallback's open resource and platform gates.
The [Kotlin LSP release](https://github.com/Kotlin/kotlin-lsp/releases/tag/kotlin-lsp/v271.2085.0)
provides official standalone artifacts. The public source license does not
settle notice or redistribution requirements for that archive.

## Qualify an exact candidate {#qualify-an-exact-candidate}

Run from a clean isolated checkout on each packaging target. Supply the exact
candidate commit to the shared smoke script and use the indicated signing
policy. The Apple Silicon run needs a Developer ID Application certificate and
notarization access through the existing signing tooling. Never put signing
materials in the checkout or the evidence archive.

```sh
export RELEASE_VERSION=0.1.0-rc.1
cargo xtask bundle --product jvm --groovy-qualification --channel preview \
  --platform <platform> --target <triple> --signing <required-or-off>
python3 script/smoke-product-bundle --product jvm --groovy-qualification \
  --platform <platform> --target <triple> --commit-sha <candidate-commit>
```

Use `macos / aarch64-apple-darwin / required`,
`windows / x86_64-pc-windows-msvc / off` or
`linux / x86_64-unknown-linux-gnu / off`. In PowerShell set the version with
`$env:RELEASE_VERSION = '0.1.0-rc.1'` and run the commands on separate lines
without the shell continuation characters. Local receipts bind the package
and its SHA-256 to the candidate. This path acquires no GitHub release
authority.

Install each exact package into a disposable target environment and launch the
installed app with a fresh profile. Record identity, version, architecture,
icon and checksum. For macOS retain proof of signing, timestamp, notarization
and stapled tickets for the app and DMG. Record first-run setup and About
screenshots. Then run Java diagnostics and Java-to-Kotlin navigation, Kotlin
diagnostics and completion, and Maven and Gradle wrapper Tasks and dependency
tree on the documented fixtures. Capture provider versions and outcomes
before advertising each workflow. A package CLI smoke check on its own does
not qualify the editor workflows.

## Hosted qualification {#hosted-qualification}

GitHub can dispatch the standalone workflow after it is available on the
repository's default branch. Use the local qualification commands above
until then. After approval to use the repository's signing runner, select
**Release Groovy** and provide only the qualification version.

```sh
gh workflow run release_groovy.yml --repo imagine-engineering/made \
  --ref <approved-qualification-ref> -f qualification_version=0.1.0-rc.1
```

Leave the tag empty and keep the unsigned-downloads checkbox unchecked for
qualification. The example prepares all three targets, signing and notarizing
macOS. For stable qualification, enter a base version such as `0.1.0` and select
**stable** (`-f release_type=stable` on the command line). It prepares only signed
and notarized macOS. Both modes produce checksummed Actions artifacts and skip
the tag and release jobs. Verify the run's source commit before relying on its
artifacts. See [product release operation](./product-releases.md#qualify-packages-without-a-tag).
