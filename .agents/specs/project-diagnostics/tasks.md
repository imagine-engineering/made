# Implementation Plan: Project Diagnostics

## Approach

Reuse the existing Diagnostics editor, owner models and action receipts. The later cutover decision removes standalone Doctor and rollback while preserving historical evidence and session links. Qualify the Cargo/RustSec and Maven/OSV Maven workflows and the two pinned Rust and Java rules on supported local hosts. See Current verification evidence below for the tested progress and remaining gates.

## Dependency waves

The leaves in a wave have no unsatisfied task dependencies. User decisions still gate conditional work. Schedule the native desktop checks serially if they share one session.

- Wave 1 — 1.1, 2.1, 4.1
- Wave 2 — 1.2, 2.2, 3.1, 4.2, 4.5
- Wave 3 — 1.3, 2.3, 3.2, 4.7, 6.1
- Wave 4 — 2.4, 4.6
- Wave 5 — 2.5, 3.3
- Wave 6 — 2.6, 2.8, 3.4, 3.5, 4.3
- Wave 7 — 4.4, 5.5, 5.6, 6.2
- Wave 8 — 5.1, 5.2, 7.1
- Wave 9 — 5.3, 7.2
- Wave 10 — 2.7, 7.3
- Wave 11 — 5.4

## Tasks

### Milestone 1: One diagnostics item and scoped project checks

- [ ] 1. Preserve editor entry and navigation
  - [ ] 1.1. Extend the existing Diagnostics item with project sections
    - Keep Deploy, the status route, source excerpts and warning actions on the existing item. Opening a section schedules no work.
    - _Requirements: 1.1, 4.1_
    - _Depends on: none_
    - _Reads: crates/diagnostics/src/items.rs, crates/diagnostics/src/diagnostics.rs, assets/keymaps/default-macos.json_
    - _Writes: crates/diagnostics/src/diagnostics.rs_
    - _Validation: Existing status/shortcut and warnings regressions preserve the item ID, focus and original source behavior._
  - [ ] 1.2. Add accessible findings navigation to the existing item
    - Reuse tree selection and detail-return conventions from Tests and Dependencies. Maintain scope and focus on narrow back navigation.
    - _Requirements: 1.2_
    - _Depends on: 1.1_
    - _Reads: crates/diagnostics/src/diagnostics.rs, crates/tasks_ui/src/test_explorer.rs, crates/language_tools/src/language_tool_tree.rs_
    - _Writes: crates/diagnostics/src/diagnostics.rs_
    - _Validation: A GPUI interaction returns focus and selection after detail and uses labels and state text at normal and narrow widths._
  - [ ] 1.3. Exercise the preserved language diagnostics route
    - _Requirements: 1.1, 1.2_
    - _Depends on: 1.2_
    - _Reads: crates/diagnostics/src/diagnostics.rs, crates/diagnostics/src/diagnostics_tests.rs_
    - _Writes: crates/diagnostics/src/diagnostics_tests.rs_
    - _Validation: Shortcut/status opens a shared ID and shows warnings, live refresh, diagnostic range jumps and stable selection._

- [ ] 2. Migrate scoped Doctor presentation and preserved history
  - [ ] 2.1. Bind project-health collection to the selected authority
    - Reuse Project's observed root and authority. Only correctly bound current results can populate the project checks.
    - _Requirements: 2.1, 2.2, 3.4_
    - _Depends on: none_
    - _Reads: crates/project/src/project.rs, crates/diagnostics/src/doctor.rs_
    - _Writes: crates/diagnostics/src/doctor.rs_
    - _Validation: Stale and disconnected host fixtures preserve old evidence as historical while a newer admitted operation keeps authority._
  - [ ] 2.2. Adapt cached Rust and JVM readiness to the project checks
    - Preserve declared versus observed evidence and separate JVM build/test from LSP runtimes. Use current owner data and no probing from tab open.
    - _Requirements: 2.1, 2.2, 4.1_
    - _Depends on: 2.1_
    - _Reads: crates/diagnostics/src/doctor.rs, crates/project/src/cargo_workspace_store.rs, crates/project/src/lsp_store.rs_
    - _Writes: crates/diagnostics/src/doctor.rs_
    - _Validation: Rust and JVM fixtures retain selected worktree and timestamps and call no language tool, network or provider when reading._
  - [ ] 2.3. Present cached project health in the existing tab
    - Expose evidence time, state and safe fallback toward the authoritative owner.
    - _Requirements: 1.2, 1.3, 2.1_
    - _Depends on: 1.2, 2.2_
    - _Reads: crates/diagnostics/src/doctor.rs, crates/diagnostics/src/diagnostics.rs_
    - _Writes: crates/diagnostics/src/diagnostics.rs_
    - _Validation: A user selects a scoped health row, reads its sustained evidence, opens its owner and returns to the selected row._
  - [x] 2.4. Retire standalone Doctor routing while preserving historical targets
    - The status button, shortcut and `/diagnostics` activate Project Diagnostics. Old preview settings do not revive Doctor. Historical receipts and session links read the existing retained evidence without running checks.
    - _Requirements: 2.3, 4.1_
    - _Depends on: 2.3_
    - _Reads: crates/diagnostics/src/doctor_view.rs, crates/diagnostics/src/diagnostics.rs, crates/feature_flags/src/flags.rs_
    - _Writes: crates/diagnostics/src/doctor_view.rs, crates/diagnostics/src/diagnostics.rs_
    - _Validation: Cutover fixtures with old preview flags route Audit dependencies to Security, preserve the existing active operation and leave execution idle on open._
  - [ ] 2.5. Bind native diagnostics open requests to the existing workspace item
    - Reveal the same item as Deploy in basic and expanded modes. Confirm focus in the originating workspace before acknowledging. The open handler never subscribes that conversation to evidence.
    - _Requirements: 1.1, 2.5, 2.7, 4.1_
    - _Depends on: 2.4_
    - _Reads: crates/agent/src/agent.rs, crates/agent_ui/src/agent_panel.rs, crates/diagnostics/src/diagnostics.rs_
    - _Writes: crates/agent_ui/src/agent_panel.rs_
    - _Validation: M1 exercises the shared item, repeat focus, wrong workspace, no desktop, originating conversation acknowledgement and zero check or evidence events._
  - [ ] 2.6. Preserve scoped history and interrupted receipt recovery
    - Keep `made.doctor.v1`, retention and validated original native session and turn links. Preserve saved command text and receipts without migration or replay.
    - _Requirements: 5.3_
    - _Depends on: 2.2, 2.5_
    - _Reads: crates/diagnostics/src/doctor.rs, crates/diagnostics/src/doctor_view.rs, crates/agent_ui/src/agent_panel.rs_
    - _Writes: crates/diagnostics/src/doctor.rs_
    - _Validation: M2 loads pre-cutover transcripts and saved fixtures with exact historical identities, rejects foreign targets and shows interrupted evidence with zero replay._
  - [ ] 2.7. Record cutover parity or approved retirement for each affected control
    - Bind each active command/menu/button, settings owner and receipt to an actual destination or explicit loss decision before changing default availability.
    - _Requirements: 2.4_
    - _Depends on: 2.6, 3.3, 5.3_
    - _Reads: crates/diagnostics/src/doctor_view.rs, crates/diagnostics/src/doctor_agent.rs, docs/src/doctor.md, .agents/specs/project-diagnostics/capability-disposition.md_
    - _Writes: .agents/specs/project-diagnostics/capability-disposition.md_
    - _Validation: The parity checklist maps each retiring entry to an action plus equivalent reviewed effects, cancellation and receipts. Unresolved loss stays pending._

  - [ ] 2.8. Cut over the built-in diagnostics command catalog and dispatch
    - Advertise and reserve `/diagnostics` for the local open action. Retire `/doctor` in the same change and handle typed retired input before recipe, skill or model routing. Preserve stored local output and existing scoped session-link formats.
    - _Requirements: 2.5, 2.6, 2.7_
    - _Depends on: 2.5_
    - _Reads: crates/agent/src/agent.rs, crates/agent/src/recipes.rs, crates/agent_ui/src/agent_panel.rs_
    - _Writes: crates/agent/src/agent.rs_
    - _Validation: M6 proves discovery and dispatch agree in new and restored native sessions, including collisions, restricted contexts, obsolete preview settings, local result recording and zero provider/tool calls._

### Milestone 2: One existing dependency audit

- [ ] 3. Reuse dependency graph and cache owners
  - [ ] 3.1. Expose one offline audit admission through the existing matcher
    - Admit the owner-bound Cargo or Maven graph. Keep versions, occurrence and provenance. Foxguard SCA is absent from this dispatch.
    - _Requirements: 3.1, 4.1_
    - _Depends on: 2.1_
    - _Reads: crates/diagnostics/src/doctor_dependencies.rs, crates/project/src/cargo_workspace_store.rs, crates/project/src/jvm_project.rs_
    - _Writes: crates/diagnostics/src/doctor_dependencies.rs_
    - _Validation: Synthetic two-version owner graphs reach one audit dispatch and zero OSV batch or additional scanner calls._
  - [ ] 3.2. Report distinct advisory availability and cache states
    - Keep existing data identity, 24-hour staleness, expiry and local-authority checks. Show unsupported Gradle audit and remote cache for this slice.
    - _Requirements: 3.2, 3.4, 4.1_
    - _Depends on: 3.1_
    - _Reads: crates/diagnostics/src/doctor_dependencies.rs, docs/src/doctor.md_
    - _Writes: crates/diagnostics/src/doctor_dependencies.rs_
    - _Validation: Missing, expired, stale, partial, unsupported and complete-zero fixtures produce separate outcomes and no unreviewed refresh._
  - [ ] 3.3. Route Audit dependencies from the active consolidated item
    - Once preview activates, the item provides the sole audit control and reuses the existing reviewed owner action.
    - _Requirements: 2.3, 3.1, 3.2_
    - _Depends on: 2.4, 3.2_
    - _Reads: crates/diagnostics/src/diagnostics.rs, crates/diagnostics/src/doctor_dependencies.rs, crates/diagnostics/src/doctor_view.rs_
    - _Writes: crates/diagnostics/src/diagnostics.rs_
    - _Validation: The preview has one actionable audit; opening from owner surfaces does not dispatch before reviewed action._
  - [ ] 3.4. Link a supported Cargo occurrence to the audit
    - Preserve scoped Cargo graph selection. The link reveals Diagnostics without a separate audit operation.
    - _Requirements: 1.3, 3.1_
    - _Depends on: 3.3_
    - _Reads: crates/cargo_ui/src/cargo_panel.rs, crates/diagnostics/src/diagnostics.rs_
    - _Writes: crates/cargo_ui/src/cargo_panel.rs_
    - _Validation: A repeated or expired Cargo occurrence opens the scoped audit or the explained fallback and executes no checks._
  - [ ] 3.5. Link a supported Maven occurrence to the audit
    - Preserve Maven module and occurrence identity. Gradle still uses its own graph display.
    - _Requirements: 1.3, 3.1, 3.2_
    - _Depends on: 3.3_
    - _Reads: crates/jvm_ui/src/dependencies_panel.rs, crates/project/src/jvm_project.rs, crates/diagnostics/src/diagnostics.rs_
    - _Writes: crates/jvm_ui/src/dependencies_panel.rs_
    - _Validation: The Maven occurrence link reaches the correct scope. Unsupported Gradle audit keeps existing graph access and invokes no scan._

### Milestone 3: Scoped source evidence and desktop acceptance

- [ ] 4. Qualify the proposed local Foxguard path
  - [x] 4.1. Implement the restricted packaged rule entry point after D6
    - One fixed saved-source scan request for the pinned Rust and Java rules against bounded admitted files. Exclude upstream CLI, agent, SCA, external rules and downloads.
    - _Requirements: 3.3, 4.1, 4.4_
    - _Depends on: none_
    - _Reads: .agents/specs/project-diagnostics/security-checks.md, crates/native_task_helper/Cargo.toml_
    - _Writes: crates/project_diagnostics_scanner/Cargo.toml, crates/project_diagnostics_scanner/Cargo.lock, crates/project_diagnostics_scanner/src/main.rs_
    - _Validation: Target-contained positive/negative rule checks report exact ranges within the selected file and never execute project code or call the network._
  - [x] 4.2. Admit a bounded saved-file manifest in the Project owner
    - Collect only approved regular saved files. Bind the manifest to current worktree, trust, selected host, content and rule identity.
    - _Requirements: 2.2, 3.3, 3.4, 4.1, 4.4_
    - _Depends on: 4.1, 2.1_
    - _Reads: crates/project/src/project.rs, crates/diagnostics/src/doctor.rs, .agents/specs/project-diagnostics/security-checks.md_
    - _Writes: crates/project/src/project.rs, crates/project/src/project_diagnostics.rs_
    - _Validation: Manifest admission fixtures reject unrelated, symlinked, unsaved and stale inputs before any helper is called._
  - [ ] 4.3. Present source check evidence and validated location in Diagnostics
    - Add Check source to the existing tab. Open the affected line on validated saved bytes or report stale range. Preserve return selection.
    - _Requirements: 1.2, 1.3, 3.3, 3.4_
    - _Depends on: 3.3, 4.7_
    - _Reads: crates/project/src/project_diagnostics.rs, crates/diagnostics/src/diagnostics.rs_
    - _Writes: crates/diagnostics/src/diagnostics.rs_
    - _Validation: An admitted rule opens its exact line and the view identifies skipped, unavailable and stale runs without replacing current evidence._
  - [ ] 4.4. Require current targeted evidence in the existing recheck owner
    - Resolve only the named covered check or reviewed removal with current input and owner evidence. Unrelated findings can remain.
    - _Requirements: 3.4, 3.5_
    - _Depends on: 2.6, 3.2, 4.7_
    - _Reads: crates/diagnostics/src/doctor.rs, crates/diagnostics/src/doctor_dependencies.rs, crates/project/src/project_diagnostics.rs_
    - _Writes: crates/diagnostics/src/doctor.rs_
    - _Validation: Relevant targeted clearance, actual covered removal, unrelated results, exclusions and mismatched owner receipts remain distinguishable._
  - [ ] 4.5. Record license and notices for the exact selected build
    - Record pin, allowed rules/primitives, built dependency and grammar provenance, terms, notices and source obligations after the distribution decision.
    - _Requirements: 4.4_
    - _Depends on: 4.1_
    - _Reads: .agents/specs/project-diagnostics/security-checks.md, crates/project_diagnostics_scanner/Cargo.toml, crates/diagnostics/Cargo.toml_
    - _Writes: third_party/project-diagnostics-scanner/NOTICE.md_
    - _Validation: Reviewed per-artifact manifest reconciles the actual shipped components with applicable pinned terms and notices._
  - [ ] 4.6. Package the qualified local macOS helper for each exercised flavor
    - Reuse the product bundle and sign the restricted helper alongside the approved desktop preview artifacts. Other targets remain unsupported until separately qualified.
    - _Requirements: 3.3, 4.4_
    - _Depends on: 4.5, 4.7_
    - _Reads: products/flavors.toml, script/bundle-mac, script/smoke-product-bundle_
    - _Writes: script/bundle-mac_
    - _Validation: Copper and Groovy local artifacts contain the expected executable and notices. Invalid/missing helper still opens Diagnostics and no installer is required._

  - [ ] 4.7. Manage the contained helper process for an admitted manifest
    - Start only the selected fixed helper. Bound its results and mark cancellation unconfirmed until the owner observes termination. Guard against late-result races at completion.
    - _Requirements: 2.2, 3.3, 3.4, 4.1, 4.4_
    - _Depends on: 4.2_
    - _Reads: crates/project/src/project_diagnostics.rs, crates/project_diagnostics_scanner/src/main.rs_
    - _Writes: crates/project/src/project_diagnostics.rs_
    - _Validation: Real helper read/egress/process checks prove the boundary. Deadline, disconnect and late-result fixtures produce incomplete or historical receipts._

- [ ] 5. Verify the integrated local preview and document handoff
  - [ ] 5.1. Verify the native Copper shortcut journey
    - Open an actual disposable Cargo project via shortcut. Reach real rust-analyzer, migrated Rust readiness and static finding from the same tab.
    - _Requirements: 1.1, 1.2, 1.3, 2.1, 3.3, 5.1_
    - _Depends on: 1.3, 3.4, 4.3, 4.4, 4.6_
    - _Reads: .agents/specs/project-diagnostics/product-verification.md, crates/diagnostics/src/diagnostics_tests.rs_
    - _Writes: none_
    - _Validation: V1 records the same tab and source/owner links, exact evidence and keyboard return in the actual Copper build._
  - [ ] 5.2. Verify the native Groovy shortcut journey
    - Open an actual disposable Maven project via shortcut. Reach real JDTLS, the migrated build JDK check and static source evidence, with Dependency and Tests handoff.
    - _Requirements: 1.1, 1.2, 1.3, 2.1, 3.3, 5.2_
    - _Depends on: 1.3, 3.5, 4.3, 4.4, 4.6_
    - _Reads: .agents/specs/project-diagnostics/product-verification.md, crates/tasks_ui/src/test_explorer.rs_
    - _Writes: none_
    - _Validation: V2 records real JDTLS/Maven/Test scope and a matched narrow state. Claims are limited to the JVM-enabled tested build._
  - [ ] 5.3. Verify native reopening, cancellation and exact owner targets across the preview
    - Open scoped dependency, test and valid session targets. Reopen both disposable workspaces with compatible old and interrupted receipts.
    - _Requirements: 1.3, 4.1, 5.3_
    - _Depends on: 2.6, 5.1, 5.2, 5.5, 5.6_
    - _Reads: .agents/specs/project-diagnostics/product-verification.md, crates/diagnostics/src/doctor.rs, crates/agent_ui/src/agent_panel.rs_
    - _Writes: none_
    - _Validation: V4 shows return focus, exact target or documented fallback, authorized history and zero replay, attachment and model sends on open._
  - [ ] 5.4. Document the live command and surviving compatibility routes
    - Update Doctor and Agent Panel help to show `/diagnostics`, the status button and shortcut, separate check and model actions, plus access to historical sessions. Retire instructions that invite a new `/doctor` invocation.
    - _Requirements: 2.4, 2.6, 2.7, 4.4, 5.3_
    - _Depends on: 2.7, 5.3_
    - _Reads: docs/src/doctor.md, docs/src/ai/agent-panel.md, .agents/specs/project-diagnostics/capability-disposition.md, .agents/specs/project-diagnostics/decisions.md_
    - _Writes: docs/src/doctor.md, docs/src/ai/agent-panel.md_
    - _Validation: Audit remaining old-name references for historical, compatibility or negative-test use. The documented live entry and existing owner handoffs match qualifying evidence._
  - [ ] 5.5. Qualify the built-in command cutover in Copper
    - Run the Copper desktop acceptance case through discovery, shared item focus and reopening a pre-cutover receipt and conversation link.
    - _Requirements: 1.1, 2.5, 2.6, 2.7, 5.3_
    - _Depends on: 1.3, 2.6, 2.8_
    - _Reads: .agents/specs/project-diagnostics/product-verification.md, crates/agent_ui/src/agent_panel.rs_
    - _Writes: none_
    - _Validation: V6 records native catalog, workspace item ID, unchanged historic transcript and linked session/turn, plus zero check, attach, tool or model requests._
  - [ ] 5.6. Qualify the built-in command cutover in Groovy
    - Run the Groovy desktop acceptance case through discovery, shared item focus and reopening a pre-cutover receipt and conversation link.
    - _Requirements: 1.1, 2.5, 2.6, 2.7, 5.3_
    - _Depends on: 1.3, 2.6, 2.8_
    - _Reads: .agents/specs/project-diagnostics/product-verification.md, crates/agent_ui/src/agent_panel.rs_
    - _Writes: none_
    - _Validation: V7 records the same assertions in a real JVM-enabled Groovy build with the original Groovy history target._

### Milestone 4: Optional evidence follow-ups

- [ ] 6. Add bounded local interchange after D8
  - [ ] 6.1. Normalize selected local SARIF at the evidence boundary
    - Accept only the defined schema subset, bounded paths and ranges. Keep imported provenance distinct from local execution.
    - _Requirements: 4.3_
    - _Depends on: 4.2_
    - _Reads: .agents/specs/project-diagnostics/security-checks.md, crates/project/src/project_diagnostics.rs_
    - _Writes: crates/project/src/project_diagnostics_sarif.rs, crates/project/src/project.rs_
    - _Validation: S5 rejects out-of-scope and ambiguous inputs, never resolves a finding from imported results alone, and round-trips supported evidence._
  - [ ] 6.2. Present bounded report import and export in the evidence view
    - Invoke the existing file selection handling and show external origin and scope separately. No network.
    - _Requirements: 4.1, 4.3_
    - _Depends on: 6.1, 4.3_
    - _Reads: crates/project/src/project_diagnostics_sarif.rs, crates/diagnostics/src/diagnostics.rs_
    - _Writes: crates/diagnostics/src/diagnostics.rs_
    - _Validation: GPUI evidence selection shows exact imported provenance and a bounded export with no implicit source inclusion._

- [ ] 7. Add explicit native evidence sharing after D7
  - [ ] 7.1. Preview a scoped redacted evidence selection
    - Bind the exact selection and current project authority before exposing an attachment action.
    - _Requirements: 4.2_
    - _Depends on: 2.6, 4.4_
    - _Reads: crates/diagnostics/src/doctor_agent.rs, crates/diagnostics/src/doctor.rs_
    - _Writes: crates/diagnostics/src/doctor_agent.rs_
    - _Validation: Unselected sentinels, secrets and stale data are excluded and stale admission is refused._
  - [ ] 7.2. Attach only reviewed evidence to the existing native session
    - Keep local attach separate from provider send and validate the recipient session. No replay or automatic model request.
    - _Requirements: 4.2_
    - _Depends on: 2.5, 7.1_
    - _Reads: crates/agent_ui/src/agent_panel.rs, crates/diagnostics/src/doctor_agent.rs_
    - _Writes: crates/agent_ui/src/agent_panel.rs_
    - _Validation: Local attachment reaches the intended thread only. Wrong project, revoked trust and reopening cannot attach or submit._
  - [x] 7.3. Revalidate the reviewed recipient before evidence submission
    - Reuse the restricted native provider path. Attach does not grant endpoint authority; unsupported confinement leaves the editor handoff.
    - _Requirements: 4.1, 4.2_
    - _Depends on: 2.8, 7.2_
    - _Reads: crates/agent/src/agent.rs, crates/diagnostics/src/doctor_agent.rs_
    - _Writes: crates/agent/src/agent.rs_
    - _Validation: S4 uses a controlled endpoint and verifies exact previewed payload, refusal after consent changes, and no fallback provider._
