# Project checks and retained history

Open [Project Diagnostics](./diagnostics.md) from the status bar, with ⌘⇧M, or
with `/diagnostics` in Copper or Groovy's built-in agent. Select **Project
checks** or **Security**. Opening the tab or following a dependency link
leaves check collection, audits, advisory refreshes, and model requests to
their own controls.

## Project checks

Choose the project worktree, then select **Collect project checks** to read
configuration and cached owner evidence. Use **Cancel** to stop a running
collection. Choose a result to inspect its evidence, time, and next action.
The selected project and host determine what can be observed. Results can
link to the saved declaration, [Dependencies](./diagnostics.md#project-diagnostics-in-copper-and-groovy),
[Tests](./tasks.md), or the existing owner of a recorded result.

Copper shows the selected Rust toolchain, saved declaration, and cached Cargo
and language-server evidence. For a trusted local project with an exact release
or dated pin, **Declared Rust components** compares the declaration with the
bounded inventory in the default user Rustup directory. A missing entry names
the component and links to the declaration. Custom inventories and moving
channels remain unverified. This check starts no manager, compiler, or network
operation.

Groovy distinguishes build JDK observations from the language-server runtime.
Checks include cached project import and wrapper evidence. **Passed** applies
to the stated observation. **Stale** identifies evidence that needs recollection.
**Not run**, **Blocked**, **Unsupported**, **Cancelled**, and **Unverified**
each retain their own meaning.

## Dependency evidence and verification

Use **Open dependency audit** on a Cargo or Maven row to open Security
at its project, module, and resolved occurrence when available. **Audit
dependencies** is the separate reviewed action for the local advisory cache.
RustSec revision lookup and archive download each retain their own review.
Refresh failure leaves existing data and its timestamps available. Data older
than 24 hours is stale. The offline host cache expires after 30 days and is
capped at 256 MiB.

For supplemental repository evidence, choose **More security actions →
GitHub security evidence…**. Select an
existing credential and the sources you want to read, then review the exact
requests before approving. The result identifies the repository, checkout
relevance, coverage, and freshness. The local dependency audit remains
available separately.

In **Dependency actions → Test evidence for dependency changes**, select an
existing case before reviewing the change. The review records its execution
configuration. After the change, approve and rerun that case, select its fresh
passing result, and verify the selected dependency using the current graph and
advisory data. For an exact local Rust case on macOS or Linux, a bounded libtest
report can identify the selected outcome. An ignored case, missing report, or
zero-match filter establishes only the process outcome.

For a selected Maven dependency and a JUnit case in the same module on macOS,
you can include a local JAR in the test review. The approval shows the exact
path and command. Diagnostics records its SHA-256 when the case's JVM reports
loading a class from that JAR and the archive stays unchanged during the test.
Diagnostics retains the digest with the test result. This observation leaves
registry provenance and dependency verification pending.

Use **Review Maven Central JAR reference…** to review one exact release download.
For a dependency with unknown origin, first confirm its exact public coordinate.
The approved request hashes the public JAR and discards its bytes without
installing it. When the same resolved occurrence has a current passing test
with a local JAR observation, Diagnostics shows whether the hashes match.
With that match in place, **Audit dependencies** previews a separate applicability
evaluation for the tested JAR against the retained OSV Maven data. Select the
dependency or advisory to inspect the match and its test receipt. The whole-project
coverage and the local JAR's repository origin remain separate.

For a Maven advisory upgrade on macOS, establish the tested JAR audit before
reviewing the version candidate. Collect the same module's offline graph in
Dependencies and review the Maven selected tree before and after the edit.
After editing, review the new release JAR reference, approve the same JUnit
case with the new local JAR, and select that result in **Compare evidence**.
**Verify selected dependency change** requires agreement on the introducing
paths, both tested JAR matches, and current OSV Maven data documenting the
fix. A mediated path omitted by the selected tree leaves verification
incomplete. The result covers the selected upgrade and named test.

To recheck a reviewed removal, record its baseline through **Review removal…**,
make the edit, collect a fresh graph for the same scope, then choose **Verify
removal**. Verification requires complete resolved coverage and absence of the
selected coordinate. In Groovy, select the module in **Dependencies** and use
**Collect offline graph**, then review a fresh Maven selected tree in Diagnostics
at each revision. The two sources must agree on the selected resolutions.
Origin and advisory coverage remain separate.

## Retained history

In **Project checks**, choose **Inspect retained history** and select the receipt.
Past Doctor records retain their original identifiers, redacted evidence, status,
and timestamps. A receipt's session link opens its original native conversation
when available for the project. Opening either link performs no check or replay.
Existing `/doctor` text and results remain part of historical conversations.

Receipts are retained in the product database for 30 days, within the limits
of 100 records and 5 MiB. Export, delete, and clear require explicit actions.
Clearing receipts leaves native conversations available. Interrupted work is
recorded as historical evidence.
