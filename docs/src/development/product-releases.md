# Product releases

Use **Actions → Release Copper** or **Actions → Release Groovy** to publish a
stable release or prerelease for **Apple Silicon macOS**. A prerelease can also include unsigned Windows x86_64
and Linux x86_64 downloads for manual installation. The workflow creates the
tag, builds and verifies the selected packages, and publishes them on GitHub.
Required CI on `main` includes the release policy and signing contract tests.
Website refresh remains paused, including manual website dispatches.

## Eligibility and version selection

`products/flavors.toml` owns product IDs, release prefixes, supported targets,
required CI, package identities and updater namespaces. Copper (`rust`) uses
`copper-v<semver>`: `copper-v0.1.0` selects stable; `copper-v0.1.0-rc.1` selects
preview and marks the draft as a prerelease. Unknown, ambiguous and malformed
tags fail. Groovy (`jvm`) uses `groovy-v<semver>` with the same version rules.
Numeric version components must fit platform fields (0–65535).
Groovy and Forge remain planned and retain their independent release controls.
[Groovy prerelease preparation](./groovy-prerelease.md) describes its
standalone workflow and qualification modes.
Copper has no repository-variable enablement gate or replacement switch.

Before signing, the workflow verifies the dispatch commit, main ancestry,
repository identity and the latest successful same-repository **main-push CI for
that exact SHA** for every catalog-required workflow. A newer failed attempt
invalidates an earlier success. Wait for required CI to pass before dispatching.

An existing tag must point to the dispatch commit. Use a new version tag to
release a newer commit while keeping the existing tag in place.

The full semantic version reaches application, installer, remote-server and
updater metadata through `RELEASE_VERSION`. Stable and preview keep distinct
application IDs, data namespaces and installer IDs. Numeric macOS bundle fields
and Windows resources encode X.Y.Z. `ProductReleaseVersion`, display versions
and artifact names retain the complete semantic version. Dependency versions
are independent.

## One-time setup

Allow Actions to read workflow results. The `create_release_tag` and
`upload_release` jobs have `contents: write`. Signing jobs use repository
secrets or organization secrets explicitly allowed for this repository.
Environment-only secrets need a separately reviewed environment binding.

macOS needs an Apple Developer account, a Developer ID Application certificate
with its private key exported as base64 PKCS#12, and an App Store Connect
notarization API key. Configure the following GitHub secrets:

- `MACOS_SIGNING_IDENTITY`
- `MACOS_CERTIFICATE`
- `MACOS_CERTIFICATE_PASSWORD`
- `APPLE_NOTARIZATION_KEY`
- `APPLE_NOTARIZATION_KEY_ID`
- `APPLE_NOTARIZATION_ISSUER_ID`

## Prepare and publish

1. Wait for required CI to pass on the `main` commit you want to release.
2. On GitHub, open the product's release workflow under **Actions**, click
   **Run workflow**, and select `main`.
3. Enter the product's tag and choose its release type. **Prerelease** turns
   `copper-v0.1.2` into `copper-v0.1.2-rc.1`. Enter the full tag for a later
   candidate, such as `copper-v0.1.2-rc.2`. **Stable** uses the base tag as entered.
4. For a prerelease, optionally select **Include unsigned Windows and Linux
   downloads**. The checkbox defaults to off. Stable releases require signed
   packages and reject this option.
5. Click **Run workflow**. The workflow creates the resolved tag on the dispatch
   commit or reuses it if it already points to that commit. It publishes
   after every selected package passes platform smoke checks and every uploaded
   asset matches its verified SHA-256 checksum. The macOS DMG also passes
   signing and notarization checks. Open the run summary for the release link.
   Stable releases are marked **Latest**.

Published filenames start with the full tag. For example,
`copper-v0.1.2-rc.1-macos-aarch64.dmg` is listed under that same name in
`copper-v0.1.2-rc.1-SHA256SUMS`. Existing releases keep the filenames recorded
in their published checksums and download URLs.

The optional Windows installer and Linux archive have
`-unsigned-manual-install` in their filenames. Download them from GitHub
Releases for manual installation. They stay out of automatic update feeds, and
the signed macOS DMG remains eligible for macOS preview updates.

If a run fails after creating the tag, rerun the original workflow to keep its
commit. Rerun failed jobs after an upload failure to reuse the verified packages.
If the tag already has a matching verified published release, the workflow
returns its link.

## Qualify packages without a tag

Open either release workflow and select the source ref you want to qualify.
Leave the product tag empty and enter **Qualification version**. Choose
**stable** with a version like `0.1.2` to qualify signed and notarized Apple
Silicon macOS. Choose **prerelease** with a version like `0.1.2-rc.1` to also
qualify unsigned Windows and Linux manual-install packages. Leave **Include
unsigned Windows and Linux downloads** unchecked. It controls publication only.

Download the qualification packages and verification receipts from the run's
Actions artifacts. Qualification skips the tag and publication jobs.

## Safe retries and updater boundaries

The draft marker, plans and receipts bind product, tag, commit, version, channel
and platform scope. The upload job downloads the selected packages from the
same run. Before draft creation and every upload, the workflow rechecks the
remote tag, main ancestry, required CI and draft ownership. Uploads are bound to the same
release ID. Existing assets are reused only for identical GitHub SHA-256 digests.
Conflicting, unexpected, duplicate or incomplete assets stop the run; there is
no clobber or automatic deletion. Reviewed notes survive retries.

Rerun failed upload jobs with the original successful package artifacts. Fresh
signing can change timestamps and hashes, so a rebuilt package can conflict with
an earlier upload. Review such conflicts rather than replacing assets silently.
Immutability settings that prevent uploads fail with an actionable error. Keep
the release a mutable draft until preparation succeeds. GitHub has no atomic
conditional lock against concurrent human publication; do not publish mid-run.

Drafts never enter updater selection. Even after publication, Copper requires
the final verification marker and complete, digest-bearing package/evidence set.
Unsigned CI artifacts, unsigned manual downloads, and interrupted drafts are
ineligible. Releases with only a signed macOS package are eligible only for
`--platform macos`. Generic, Windows and Linux feeds require full-platform
signed releases. Stable and preview use separate feeds:

```sh
python3 script/product_release.py latest --product rust --channel preview --platform macos
```

Selection uses the catalog prefix and highest semantic version, never GitHub's
globally latest release. Groovy cannot become Copper's latest version. Drafts
use `make_latest=false`. The app retains `rust/<channel>` updater namespaces and
product-ID checks. A reviewed service at `ZED_PRODUCT_UPDATE_BASE_URL` remains
necessary; this change neither deploys one nor resumes website refresh.

## Non-publishing validation

```sh
python3 -m unittest discover -s script -p test_product_release.py
python3 -m unittest discover -s script -p test_refresh_website.py
python3 script/test-production-signing
cargo test -p xtask --locked
cargo xtask products --check
cargo xtask workflows
cargo xtask check-workflows
cargo fmt --all -- --check
./script/clippy --no-all-features -p xtask
```

Git fixtures use disposable local repositories. Policy tests use fake GitHub
responses and signature receipts; these are not hosted builds, actual signatures,
notarization or installed-application evidence. No live tag, workflow dispatch
or release operation is required for these checks.
