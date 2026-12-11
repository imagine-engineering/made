# Sim build and conformance inputs

These catalogs, policies and fixtures are tracked inputs to the existing Sim
runtime, CLI and conformance tests. They were copied from local agent planning
storage so that normal checkouts do not require `.agents/`. The original local
files remain unchanged. `COMFY-*` task/capability identifiers and upstream ComfyUI
names identify the original compatibility inventory; they are not UI branding.
First-party CLI catalog filenames now use `sim-cli-*`, consistently across owners.

Historical milestone documents and signed device receipts retain their recorded
states and provenance. Relocation does not recertify hardware, prove parity, or
turn old evidence into a current-source execution. The ownership scanner excludes
this `parity` fixture directory from production symbol discovery.

Only inputs used by tracked consumers and their Python imports are included.
Optional full catalog regeneration still requires the reviewed upstream ComfyUI
source checkout and planning inputs named by those tools. Those external sources
are not silently substituted. Use `python3 script/check-repository-inputs` to
verify tracked static include inputs and absence of `.agents/` from Git's index.

The CLI reconciliation filename/hash table binds the relocated `sim-cli-*`
catalogs. Inventory counts, task IDs and parity completion states are retained;
refreshing this table is not a new parity or live-service qualification.

Run `python3 crates/sim_test_support/parity/validate_node_closure.py` for the final
node closure gate. The runner checks every catalog row against the default
registry and the registry with the checked-in diffusion fixture. It checks
the default frontend projection and exercises the production prompt compiler
for absent and unavailable nodes.

The fresh `comfy-parity/val-node-closure-001.json` receipt under the Cargo
target directory records each profile's result and identifies missing
descriptors and pending source-behavior comparisons. The command exits
nonzero while either gap remains.

Run `python3 crates/sim_test_support/parity/validate_media.py` from a checkout
with the pinned source fixtures. The report under `target/comfy-parity/`
records which native media, node, runtime, and worker fixture checks ran. A
`partial` report records those results while leaving full catalog coverage,
visual application verification, and signed target codec qualification open.

### Video decode reference fixtures

Run the offline checker from a checkout with the pinned ComfyUI source tree.

```sh
cargo run --locked --offline -p sim_test_support \
  --bin generate_video_general_demux_decode_fixture -- --check
```

The nine files under `fixtures/video/general-demux-decode/inputs/` include six
decodable video clips, an audio-only MP4, a truncated MP4, and malformed bytes.
`reference.json` binds the inputs to observations from the FFmpeg 7.1
reference. The numeric hashes cover little-endian float32 RGB pixels in frame,
row, column, channel order, alpha in frame, row, column order, and trimmed
audio in channel, sample order. The VP9 clip contains varying alpha and the
AV1 clip has an undefined average frame rate.

For deliberate regeneration, run the adjacent `generate_reference.py` in
offline x86-64 Linux. Pass the Debian trixie FFmpeg 7.1.6 encoder
(`7.1.6-0+deb13u1`, x264 0.164.3108, libvpx 1.15.0, libaom 3.12.1) as
`--encoder`. Pass FFmpeg and ffprobe built from the signed FFmpeg 7.1
release as `--decoder` and `--probe`. The reference uses the H.264 and AAC
decoders, libvpx 1.15.0 for VP9 alpha, and dav1d 1.5.1 for AV1. Enable MOV
and Matroska demux, the pad, fillborders, scale, format, atrim and aresample
filters, and rawvideo and PCM float32 output. Generate in a temporary
destination, reproduce the exact inputs and hashes, and then run the Rust
generator without `--check` to update the manifest, oracle, and provenance.

The reference runs outside Sim. Signed target codec acceptance requires a
separate run through the retained codec actor with the real release package.
On x86-64 Linux GNU, set `COMFY_CERTIFIED_FFMPEG_7_1_PACKAGE_ROOT`,
`COMFY_CERTIFIED_FFMPEG_7_1_SIGNER`, and `COMFY_CERTIFIED_FFMPEG_7_1_PUBLIC_KEY_HEX`
to the reviewed package path and production public verification authority.

```sh
cargo test --locked -p sim_runtime --features hardware-certification --lib \
  native_video_codec_service::tests::certified_ffmpeg_7_1_goldens_match \
  -- --ignored --exact --nocapture
```

## Provider source oracles

Run a provider's `generate_source_contract.py --check` with the pinned ComfyUI
source checkout in the layout used by the generator. Generators that accept
`--source-root` can use that option to select the same pinned tree elsewhere.

The byte comparison includes captured dependency provenance. The reference
profile is Linux x86-64 with CPython 3.12.14, Torch 2.8.0+cpu, NumPy 1.26.4,
Pillow 12.3.0, aiohttp 3.11.8, and Pydantic 2.13.5. Run the checks with
network access disabled after installing the dependencies. A match verifies
the checked-in source fixture. Guest deployment, native media, and application
checks have separate acceptance criteria.

## Anthropic private worker recovery

Build the private plugin and native image test workers.

```sh
cargo build --locked -p sim_test_support \
  --bin sim_plugin_worker_fixture --bin sim_native_image_worker_fixture
```
Set `SIM_PROVIDER_PROCESS_WORKER` and `SIM_PROVIDER_CONTROLLER_WORKER` to their
absolute paths, respectively, and `SIM_PROVIDER_PROCESS_SCRATCH` to a new
directory path in an isolated profile. Run the test with network access denied.

```sh
cargo test --locked -p sim_plugin_host --features test-support \
  --test provider_component_conformance \
  anthropic_private_worker::compiled_anthropic_guest_recovers_after_private_worker_exit \
  -- --exact --ignored
```

The text-only fixture holds the canonical request body during a worker exit.
It checks that the interrupted attempt produces no result and that a fresh
attempt completes with the fixture's exact typed text. The test uses scripted
responses and fixture trust.

With a new scratch directory, exercise typed image input through the same
private worker and controller bridge.

```sh
cargo test --locked -p sim_plugin_host --features test-support \
  --test provider_component_conformance \
  anthropic_private_worker::native_claude_image_crosses_the_private_worker_as_typed_input \
  -- --exact --ignored
```

The test encodes the native image using the canonical Claude input adapter,
then checks the upload, request, cost, retries, and materialized text against
the scripted fixture. Production graph execution and release qualification
have separate acceptance criteria.

With a new scratch directory, run the native provider graph with a provider
authority that denies the request.

```sh
cargo test --locked -p sim_plugin_host --features test-support \
  --test provider_component_conformance \
  anthropic_private_worker::native_provider_graph_reports_canonical_authority_denial \
  -- --exact --ignored
```

The controller queues the graph through the real native image worker. The
attempt reports the canonical capability denial, the actuator receives no
request, and the output directory stays empty.

## SD15 model and sampler recovery in GPUI

Generate a fresh worker handoff from the pinned SD15 fixture, then run the
two phase-specific GPUI tests against that handoff.

```sh
mkdir -p target/comfy-parity &&
SIM_SD15_GPUI_EVIDENCE_DIR=$(mktemp -d "$PWD/target/comfy-parity/sd15-recovery.XXXXXXXX") &&
export SIM_SD15_GPUI_EVIDENCE_DIR &&
cargo test --locked -p sim_test_support --test native_diffusion_e2e val_native_e2e_002 -- --exact &&
cargo test --locked -p sim_ui --features test-support --test native_diffusion_interaction \
  val_recovery_003_gpui_ -- --ignored --test-threads=1
```

The fixture worker waits at the completed model or sampler boundary until the
test observes the corresponding progress over IPC. GPUI projects the real
worker interruption and issues an explicit retry. Each retry must commit the
same PNG bytes as the pinned worker run. The evidence directory retains the
model and sampler receipts and their PNGs. The SD15 end-to-end test writes
`comfy-parity/val-native-e2e-002.json` under `CARGO_TARGET_DIR`, using the
workspace's `target` directory when that variable is unset. Packaged desktop
fault trials and signed accelerator replacement have separate acceptance criteria.

## CUDA SDK header verification

Place the six reviewed headers from the Linux x86-64 wheels in the
`include/` directory under a local SDK fixture root.

| Wheel | Version | Headers |
| --- | --- | --- |
| `nvidia-cuda-runtime-cu12` | `12.2.140` | `cuda.h` |
| `nvidia-cuda-nvrtc-cu12` | `12.2.91` | `nvrtc.h` |
| `nvidia-cublas-cu12` | `12.2.5.6` | `cublasLt.h` |
| `nvidia-cudnn-cu12` | `9.0.0.312` | `cudnn_v9.h`, `cudnn_graph_v9.h`, `cudnn_version_v9.h` |

With Python 3.10 or newer, run
`script/package-sim-backend-cuda --verify-sdk "$SDK_ROOT"` to check those
raw header digests and the reviewed declarations. Run
`script/package-sim-backend-cuda --self-test` for the local package structure
and kernel digest checks. Device readiness requires a supported GPU and the
release-qualified package.

## Quantized autograd source oracle

Use an isolated CPython 3.12 environment on macOS arm64 and the pinned
ComfyUI source tree. Install the exact PyTorch 2.10.0 build 2 for
`cp312-none-macosx_11_0_arm64` and comfy-kitchen 0.2.16 wheels with
`pip install --no-compile`. Install their runtime dependencies and
`packaging==25.0`. Keep the two original wheels in a local directory. The
oracle verifies their archive hashes and the installed wheel payloads,
including Python source and native libraries.

```sh
"$COMFY_ORACLE_PYTHON" -I -B \
  crates/sim_test_support/parity/oracles/generate_quant_linear_oracle.py \
  --wheel-dir "$SIM_QUANT_ORACLE_WHEELS"
```

Run the oracle with network access denied. The check compares the entire
generated fixture, including all 22 original-source numerical cases.

## Sampler and native boundary validation

The sampler all-target suite checks the native compute closure against two
live patch conformance receipts. Run these commands from the same checkout
with the pinned ComfyUI sources:

```sh
cargo test --locked -p sim_model val_patch_001
cargo test --locked -p sim_model --test patch_adapters
cargo test --locked -p sim_sampler --all-targets
```

Both model commands write to this checkout's `target/comfy-parity/`, including
when Cargo build products are directed elsewhere by `CARGO_TARGET_DIR`. The
sampler suite checks the receipts against their current producers and the
cataloged contract digests.

Run `cargo test --locked -p sim_test_support val_native_boundary_001` for the
native image worker foundation and local release-boundary fixture. Both write
to `target/comfy-parity/` under the active Cargo target directory. The foundation
writes `val-native-boundary-foundation-001.json`. The release-boundary fixture
writes `val-native-boundary-001.json` and lists the outstanding release checks,
including inspection of the shipped binaries and signatures and execution with
OS-enforced network denial.
