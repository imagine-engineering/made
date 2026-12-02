# Requirements: Project Diagnostics

**Status** Revised planning draft for user review. This revision records the requested slash-command cutover and awaits approval before implementation. Other product, retirement and distribution decisions remain in [the decision list](decisions.md).

## Problem

Copper and Groovy users can open language diagnostics and Doctor separately, then have to reconstruct what applies to their project, which tool owns the evidence, and what action is safe. Put project-relevant health and selected defensive checks into the existing **Project Diagnostics** tab with one workflow per job.

## Scope

### In scope

- Existing status-bar entry and ⌘⇧M, language errors and warnings, code excerpts and source navigation. At cutover, `/diagnostics` is the sole built-in slash command for the view in Copper and Groovy.
- Scoped project and host readiness, existing dependency advisories, and a proposed local static source gap filled by one verified Rust rule and one Java rule.
- Migration of project Doctor evidence and existing action handoffs, a compatibility and retirement decision for each overlap, and verifiable check outcomes.
- A local Cargo/RustSec path in Copper and an admitted Maven/OSV Maven path in Groovy's JVM-enabled build. Later follow-ups for bounded SARIF and optional evidence sharing have their own acceptance and gates.

### Out of scope

- Additional audit or resolution engines, new finding-level deduplication, automatic fixes or uploads, third-party scanner installation, externally scheduled scanning, and offensive or dynamic assessment.
- Account-wide model choices, general integration management, and application-wide restart as diagnosis. Their owner workflows remain available subject to the migration and retirement decisions.
- Gradle advisory qualification, remote scanner deployment and static configuration or additional language rules are beyond the proposed first slice.

[Doctor migration](doctor-migration.md) · [Native defensive checks](security-checks.md) · [Product acceptance](product-verification.md) · [Capability matrix](capability-disposition.md)

## Requirements

### Requirement 1: One entry and preserved navigation

**User story** As a developer, I want the status bar and shortcut to open one project view, so that I can move from a finding to its evidence without losing my place.

#### Acceptance criteria

1. **1.1** WHEN a user opens Project Diagnostics via its status item or existing workspace shortcut THEN Made SHALL reveal or reuse the same Diagnostics item with the existing errors, warning controls and source jumps.
2. **1.2** WHILE navigating the finding tree at normal or narrow width, Made SHALL expose labels, statuses and visible focus, support keyboard selection and restore the prior selection after returning from a finding detail or linked owner.
3. **1.3** WHEN a selected dependency, test or conversation has a verified owner target THEN Made SHALL open it at the finest reliable target. IF the exact target is unavailable, THEN Made SHALL explain the limitation and offer the closest scoped owner view.

### Requirement 2: Project scope and Doctor migration

**User story** As a project owner, I want the relevant facts and existing repair path for my particular project host, so that I can act on evidence that applies.

#### Acceptance criteria

1. **2.1** WHEN a user collects project checks THEN Made SHALL identify the selected project, worktree, execution host and evidence time. Copper SHALL distinguish Rust declarations from observed readiness. Groovy SHALL distinguish the project build/test JDK from the language-server JDK.
2. **2.2** IF the worktree or owner authority is ambiguous, revoked, disconnected or unsupported, THEN Made SHALL disclose the reason, require explicit selection when applicable and refuse implicit host substitution or current evidence from an old binding.
3. **2.3** WHEN a user opens Audit dependencies from any entry point THEN Made SHALL open or focus the existing Project Diagnostics tab on Security, preserve any known project, module and resolved occurrence, and dispatch zero jobs. Obsolete preview settings SHALL have no effect.
4. **2.4** WHEN retiring a Doctor control THEN Made SHALL retain an equivalent approved owner path with admission, cancellation and receipt parity or require explicit approval of the loss. Each overlap SHALL have one named operational owner.
5. **2.5** WHEN a user submits `/diagnostics` in an eligible built-in agent conversation in Copper or Groovy, THEN Made SHALL open or focus the same workspace Project Diagnostics tab used by the status-bar button and ⌘⇧M, and acknowledge the successful reveal locally in the originating conversation. IF the desktop cannot confirm the reveal, THEN Made SHALL report failure without claiming the tab opened.
6. **2.6** AT command cutover, Copper and Groovy's built-in agent SHALL advertise and accept only `/diagnostics` as the slash command for this view. IF a user submits the retired `/doctor` command, THEN Made SHALL handle it locally as retired and SHALL neither open the tab nor forward the command as a model request. Obsolete preview settings SHALL have no effect on discovery or dispatch.
7. **2.7** WHEN a user invokes `/diagnostics`, THEN Made SHALL limit its effects to opening or focusing the tab and recording the local acknowledgement or failure. Checks, scans, repairs, evidence attachments, permission grants and model requests SHALL require their own actions.

### Requirement 3: Defensive checks with one audit owner

**User story** As a developer, I want a single dependency audit and a separate source check, so that evidence is attributable to the right graph, tool and snapshot.

#### Acceptance criteria

1. **3.1** WHEN a local user runs Audit dependencies on an admitted supported graph THEN Made SHALL run the existing offline matching owner once for Cargo/RustSec or Maven/OSV Maven. It SHALL preserve resolved occurrences, versions, origins and introducing paths and SHALL dispatch zero additional Foxguard dependency scans.
2. **3.2** IF an advisory dataset is missing, stale, expired, coverage is incomplete or the host/graph is unsupported, THEN Made SHALL report that state and its scope. The first slice SHALL leave Gradle graph discovery with its owner and report Gradle advisory and remote cache limitations.
3. **3.3** WHEN a user explicitly runs Check source on a qualified host THEN Made SHALL analyze the admitted saved-file scope with the pinned authorized rules and open a finding at its verified project-relative source range. IF a path, content binding, engine or scope is unavailable, THEN Made SHALL report the limitation and refuse a misleading jump or fallback.
4. **3.4** WHEN a check completes, fails, is skipped, is cancelled or is interrupted THEN Made SHALL distinguish the actual outcome and coverage from successful complete zero results. A late result cannot replace evidence for a newer scope.
5. **3.5** WHEN the user verifies a selected finding THEN Made SHALL require a fresh, positively covered recheck for that target and relevant owner receipts where needed. Unrelated findings may remain. A reviewed removal requires evidence from the new complete manifest or graph, distinct from an exclusion or unreadable input.

### Requirement 4: Consent, interchange and release evidence

**User story** As a project owner, I want to know what may leave my machine and what runs on my project, so that I can make the relevant decision.

#### Acceptance criteria

1. **4.1** WHILE opening the tab or performing passive, offline audit or source checks, Made SHALL emit zero public network and provider requests. Before existing opt-in downloads, catalog lookup or GitHub reads, Made SHALL display and revalidate the destination, approved payload and effects.
2. **4.2** WHERE the optional follow-up evidence handoff is included, WHEN the user attaches evidence THEN Made SHALL retain only the approved redacted selection in the bound native session locally. Before any provider send it SHALL preview, confirm and revalidate the endpoint, scope, provider capability and effects. Opening an old record or session supplies no authority.
3. **4.3** WHERE local SARIF interchange is included, WHEN a selected report is imported or exported THEN Made SHALL validate and bound paths, ranges, payload and provenance. Imported evidence SHALL be distinguishable from execution observed locally.
4. **4.4** Before a target advertises the new scanner, Made SHALL have a per-artifact pinned build and license record, verified scope and cancellation, and real target evidence. A host without qualified support SHALL still provide existing editor diagnostics.

### Requirement 5: Product acceptance and compatibility

**User story** As a reviewer, I want a reproducible demonstration in both products, so that preview and packaging claims can be judged separately.

#### Acceptance criteria

1. **5.1** WHEN the Copper acceptance case opens Project Diagnostics via ⌘⇧M THEN the same tab SHALL lead to a real rust-analyzer diagnostic, migrated Cargo/Rust toolchain check and defensive security finding, with source or owner navigation and keyboard return.
2. **5.2** WHEN the Groovy acceptance case opens Project Diagnostics via ⌘⇧M THEN the same tab SHALL lead to a real JDTLS or qualified JVM language diagnostic, migrated project JDK check and defensive security finding on a real supported Maven project. The evidence SHALL name the host, providers and build.
3. **5.3** WHEN a project reopens after the command cutover with retained Doctor history, THEN existing transcript text, scoped receipts and session links SHALL remain readable under their current retention rules. A valid link SHALL reach its original native conversation and persisted turn when one exists. Links outside their authorized project or product SHALL be rejected. Opening history SHALL produce zero new checks, attachments, model requests or replay. Interrupted work SHALL remain visibly incomplete.

## Constraints

- Keep native editor diagnostics independent of agent, account and scanner availability. Additional diagnostic CLI or plugin installation is outside this experience.
- Preserve project trust, host authority, reviewed action effects, source-only proposal limitations and approved access boundaries.
- Keep existing Doctor approvals and records as historical evidence. New effects use current permission.
- Keep the earlier Made Doctor implementation and requirements as historical source. Migration, approval and evidence in this pack concern a new change.

## Open questions

[Decision list](decisions.md) covers first slice, command cutover and attachment, nonproject and investigation retirements, helper packaging/licensing, and later feature scope.
