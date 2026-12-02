---
title: Diagnostics - Errors and Warnings in Zed
description: View and navigate errors, warnings, and code diagnostics from language servers in Zed.
---

# Diagnostics

Zed gets its diagnostics from the language servers and supports both push and pull variants of the LSP which makes it compatible with all existing language servers.

## Project Diagnostics in Copper and Groovy

Open **Project Diagnostics** from the status bar, press ⌘⇧M, or enter
`/diagnostics` in the built-in agent. The command records a local
acknowledgement in the current conversation and keeps the existing tab.
Use a check's own control to collect evidence, and send model requests
separately. Older Doctor transcripts, receipts and conversation links
retain their original history.

**Project checks** and **Security** are available in the same tab. Select
the worktree before collecting. Project
checks read saved declarations and current or cached owner observations,
including the selected Rust toolchain or the project's build JDK. Use
**Current file** or **Project** in **Language diagnostics** to see the
corresponding language-server errors and warnings.

Use Up and Down to select a row, Left and Right to collapse and expand
groups, and Enter to open a finding's source or evidence. A source jump
opens the affected range. Return to Project Diagnostics to continue
from the selected finding. In a narrow editor, use **Show details**
to inspect the selected finding below the tree.

In **Project checks**, select a check and choose **Review for conversation…** to preview its
redacted evidence. **Attach locally** saves that selection in an existing
built-in conversation. To send it to a model, choose **Review provider send…**
and confirm the endpoint, model, and exact evidence. This action sends one
request and shows the response in that conversation.

In **Security**, **Audit dependencies** uses the existing dependency owner
and local advisory cache. This supports Cargo/RustSec and admitted
Maven/OSV Maven graphs on the local host. **Open dependency audit** in
Cargo or Dependencies carries the selected scope and any uniquely matched
resolved occurrence into Security. Opening Security leaves the current work
alone. Use the separate controls to review an audit, collect a graph, or
refresh advisories. The scope bar shows whether the audit ran, its finding
counts, and any coverage or freshness limits. The dependency inventory shows
resolved packages separately. Select a finding for its status and actions.
Press Enter to open dependency evidence. Press Enter again to close it with
the same row selected. **Show evidence** reveals source revisions, paths, and provenance.

Under **More security actions**, you can review an advisory refresh, manage
the cache, import or export SARIF, open retained history, or verify a repair.
During a refresh, the progress and **Cancel** controls appear above existing
findings. Gradle graph inspection remains in Dependencies.

If the selected Maven module lacks a reviewed inventory, choose **Review
inventory…**, enter a new report path within the worktree, and choose
**Review Maven inventory collection…**.
The preview shows the exact Maven command and output. Collection
uses the installed Maven and cached dependencies with normal host permissions.
Project Maven options, extensions, and POMs that require effective-mode proof
remain unsupported for this collection.

**Check source** analyzes up to 16 selected saved Rust or Java files in one
worktree with the bundled Apple silicon macOS scanner. Each file is limited
to 256 KiB. The Security tree shows coverage and findings per file. Open a
finding at its checked range or recheck its file while keeping observations
from the rest of the selection. The scanner runs the pinned Foxguard TLS
verification and weak-cipher rules. Use **Export source SARIF…** to export
the current bounded report.

In **Project checks**, use **Inspect retained history** to reopen a saved
receipt. A linked native session opens the original conversation. Both
routes display past evidence without rerunning it. See [Project checks and
retained history](./doctor.md).

# Regular diagnostics

By default, Zed displays all diagnostics as underlined text in the editor and the scrollbar.

Editor diagnostics could be filtered with the

```json [settings]
"diagnostics_max_severity": null
```

editor setting (possible values: `"off"`, `"error"`, `"warning"`, `"info"`, `"hint"`, `null` (default, all diagnostics)).

The scrollbar ones are configured with the

```json [settings]
"scrollbar": {
  "diagnostics": "all",
}
```

configuration (possible values: `"none"`, `"error"`, `"warning"`, `"information"`, `"all"` (default))

The diagnostics could be hovered to display a tooltip with a full, rendered diagnostic message.
Or, `editor::GoToDiagnostic` and `editor::GoToPreviousDiagnostic` could be used to navigate between diagnostics in the editor, showing a popover for the currently active diagnostic.

# Inline diagnostics (Error lens)

Zed supports showing diagnostics as a lens to the right of the code.
This is disabled by default, but can either be temporarily turned on (or off) using the editor menu, or permanently, using the

```json [settings]
"diagnostics": {
  "inline": {
    "enabled": true,
    "max_severity": null, // same values as the `diagnostics_max_severity` from the editor settings
  }
}
```

# Other UI places

## Project Panel

Project panel can have its entries coloured based on the severity of the diagnostics in the file.

To configure, use

```json [settings]
"project_panel": {
  "show_diagnostics": "all",
}
```

configuration (possible values: `"off"`, `"errors"`, `"all"` (default))

## Editor tabs

Similar to the project panel, editor tabs can be colorized with the

```json [settings]
"tabs": {
  "show_diagnostics": "off",
}
```

configuration (possible values: `"off"` (default), `"errors"`, `"all"`)
