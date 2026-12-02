# Design: Project Diagnostics

## Overview

Extend the existing editor tab rather than building a new surface. Diagnostics owns presentation and scoped check admission. The current Project, Cargo/JVM, Tests/Tasks, Settings, Debugger, Profiles and native-agent authorities keep their effects, identities and receipts. Reuse Made's existing dependency audit. Adapt only pinned defensive static source rules that fill the local source-check gap. The proposal waits for user review.

## Existing context

- [Read-only inventory](research.md) records the Made worktree, live dev tip, unchanged dirty files, exact upstream source and test anchors by product.
- [Made Doctor](../../../docs/src/doctor.md) and the historical `made-doctor` requirements/design/tasks in the main checkout document the already implemented operations and their approvals. Keep those records. The new [capability matrix](capability-disposition.md) records which current jobs move, merge, stay or need an explicit removal.
- [Diagnostics](../../../crates/diagnostics/src/diagnostics.rs) and [status item](../../../crates/diagnostics/src/items.rs) already converge on `diagnostics::Deploy`. [Tests](../../../crates/tasks_ui/src/test_explorer.rs), [Dependencies](../../../crates/jvm_ui/src/dependencies_panel.rs), and [LanguageToolTreeHost](../../../crates/language_tools/src/language_tool_tree.rs) provide reusable navigation and focus patterns. Preserve existing editor diagnostics and source ranges.

## Design decisions

### Same tab and current owners

Keep the status-bar action and shortcuts. Extend the tab with Language diagnostics, Project checks and Security. Preserve scoped worktree selection, focus after an action, warning-only behavior and valid owner links. Use normal split and narrow back-to-tree layouts. Open selectors without executing operations. [Product experience and verification](product-verification.md)

### Scoped migration and cutover

Read existing owner snapshots for passive checks. Security exposes the single existing audit workflow. The cutover removes the standalone Doctor route and preview toggle. Retirement and settings handoffs require named owner actions, effect and receipt parity or approved loss. Keep existing non-slash action identities where the migration protects keymaps or other known callers. Retain `made.doctor.v1`, historical transcript text, receipt identity and authorized session links by product and scope without replay. [Doctor migration and rollout matrix](doctor-migration.md)

### Built-in agent entry at cutover

The [native command catalog and dispatcher](../../../crates/agent/src/agent.rs) own the sole `/diagnostics` entry. Activate discovery, dispatch and retirement together. Handle the exact retired spelling locally before it can fall through to recipe, skill or model dispatch. Reserve the new unqualified name for the built-in action. Update current help and discovery while preserving persisted command text and receipts. The command uses the same Project Diagnostics item with or without obsolete preview settings.

The [Agent Panel](../../../crates/agent_ui/src/agent_panel.rs) binds the open request to the originating built-in conversation and workspace, reveals the shared item even from a zoomed dock, and acknowledges only after successful focus. Repeated invocations reuse the item and preserve its selection. Use the existing view's default section on first open. Report a failed reveal locally if the target is unavailable. Opening creates no check admission, tool call, attachment subscription or provider request. External, isolated and restricted proposal sessions do not gain a desktop command.

### Shared check and evidence admission

Use current project authority, graph realization and audit cache matching. Each owning operation emits selected scope, provenance, outcomes and coverage. Prefer a platform-qualified bundled restricted Foxguard helper for one Rust and one Java rule. Keep the helper versioned and bounded. Compare packaged helper versus embedded library, known license grants versus per-artifact obligations, and required egress/read scope. Reject stale or unknown authority. No new cross-source deduplication, no additional dependency audit, no network in offline checks. Optional native attach/send and SARIF are scoped follow-ups. [Pinned security and status contract](security-checks.md) · [Decisions](decisions.md)

### Property 1: Authority cannot transfer

_For any_ worktree, host or input generation change after admission, an old result may remain historical but cannot supply current evidence, complete a new operation or silently change host.

**Validates: Requirement 2.2, 3.4, 4.1**

### Property 2: Single ownership under migration

_For any_ supported project and active rollout configuration, an explicit audit reaches at most one existing audit dispatcher. Changing configuration reaches zero. The existing graph's occurrences remain distinct and no Foxguard advisory request runs.

**Validates: Requirement 2.3, 3.1**

### Property 3: Targeted resolution

_For any_ recheck where the target was outside reported coverage, a receipt is stale or an input was merely excluded or unreadable, the target cannot be marked resolved. A complete relevant report may contain other findings. A reviewed removal requires current scope and matching evidence.

**Validates: Requirement 3.4, 3.5**

### Property 4: Confined evidence

_For any_ admitted source result or optional provider submission, safe source navigation remains bound to the selected worktree and verified input. A recipient gets only the previewed approved payload. An artifact or linked content cannot expand the scope.

**Validates: Requirement 3.3, 4.1, 4.2, 4.3**

### Property 5: History cannot replay effects

_For any_ compatible retained record, reopening preserves authorized identity and yields zero new approvals, attachments, model submissions or replays.

**Validates: Requirement 5.3**

### Property 6: Command invocation is navigation-only

_For any_ invocation of the built-in diagnostics command, the only effects are revealing the existing workspace item and recording the local outcome. There is no authority to collect, attach, send or execute. The retired input has no navigation or provider effect.

**Validates: Requirement 2.5, 2.6, 2.7, 4.1**

## Requirements traceability

| Requirement | Design element | Verification |
| --- | --- | --- |
| 1.1 | Existing Deploy and status item | M4, V1 and V2 assert the same item, warning control and jump. |
| 1.2 | Compact tree and narrow detail return | V1/V2 keyboard and visual checks and V5 accessibility fixture. |
| 1.3 | Existing exact owner targets and honest fallback | V2 dependency/test and V4 same project conversation cases. |
| 2.1 | Scoped cached collector and product adapters | M3 and V1/V2 with distinct Rust/JVM inputs. |
| 2.2 | Selected host and evidence binding | Property 1, M3 and V5 stale/remote/nonfallback cases. |
| 2.3 | Single audit entry | Property 2, M1 including obsolete preview settings. |
| 2.4 | Owner parity or explicit retirement | M5 with caller/action inventory, current admission and receipts. |
| 2.5 | Session-bound desktop reveal and acknowledgement | Property 6, M1, V6 Copper and V7 Groovy. |
| 2.6 | Atomic discovery and dispatch cutover | Property 6, M6, V6 and V7 including retired input and obsolete preview settings. |
| 2.7 | Navigation-only command boundary | Property 6, M1/M6, V6 and V7 with owner and provider counters. |
| 3.1 | Existing audit owner | Property 2, S1 and V3 with single-dispatch fixtures. |
| 3.2 | Cache and capability status | S1 and S3 missing, stale, expired and unsupported cases. |
| 3.3 | Scoped static helper and source locations | Property 4, S2 and V3 real helper with path boundaries. |
| 3.4 | Owner run state transitions | Properties 1/3, S2/S3 and V3 late and incomplete cases. |
| 3.5 | Current targeted coverage and owner checks | Property 3, S3/V3 unrelated findings, exclusion and removal cases. |
| 4.1 | Offline admission and effect-owned requests | Properties 1/4, S2/S4 and V5 egress and stale consent. |
| 4.2 | Explicit attach then reviewed send | Property 4, S4/V4 follow-up with a loopback endpoint capture. |
| 4.3 | Local SARIF adapter | Property 4, S5 malformed and round-trip fixtures. |
| 4.4 | Per-target availability and notices | S6, V5 real packaged host and not-supported fallback. |
| 5.1 | Copper existing shortcut and selected evidence | V1 disposable Cargo desktop acceptance. |
| 5.2 | Groovy existing shortcut and selected evidence | V2 real JVM-enabled Maven desktop acceptance. |
| 5.3 | Scoped history retention | Property 5, M2/V4 interruption and reopening, V6/V7 pre-cutover links. |

## Testing strategy

Use existing diagnostics, Doctor, dependency and Tests regressions first. Add only focused authority, no-replay, static-helper and typed output cases where the existing suite cannot exercise the changed boundary. V1/V2 then use the real GPUI shortcut, disposable fixtures, language providers and bundled helper. A synthetic advisory can establish matching logic, not feed freshness. Groovy preview and local desktop tests do not qualify a release or a remote host. Ship only after relevant artifact, license and host gates are evidenced. The [product](product-verification.md#verification-matrix), [migration](doctor-migration.md#acceptance-and-verification-matrix), and [security](security-checks.md#verification-matrix) matrices detail the proposed checks.
