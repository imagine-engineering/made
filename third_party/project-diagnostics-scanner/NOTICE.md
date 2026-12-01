# Made Project Diagnostics scanner

The Apple silicon macOS helper links Foxguard 0.14.3 at commit
`1ac6039480ab62caaf8d5a244d713d1edf012c19` of
[0sec-labs/0security](https://github.com/0sec-labs/0security/tree/1ac6039480ab62caaf8d5a244d713d1edf012c19).
The pinned upstream notice attributes 0security to 0 Labs and Foxguard to
Peak Twilight. Made selects the MIT option for Foxguard. The original
attribution and permission notice are in [FOXGUARD-LICENSE-MIT](FOXGUARD-LICENSE-MIT).

| Rule | Foxguard entry point |
| --- | --- |
| `rs/tls-verify-disabled` | `rules::rust_lang::TlsVerifyDisabled` |
| `java/no-weak-crypto` | `rules::java_primitives::WeakCipher` |

The helper calls the pinned library parser and these two rules through its
in-memory API after entering the macOS sandbox. The project sends a bounded
manifest of selected saved source bytes and languages over a pipe. The helper
returns file indices, per-file coverage, rule IDs, ranges and static messages. The adapter discards Foxguard's snippets and dynamic descriptions.

The independent [helper lockfile](../../crates/project_diagnostics_scanner/Cargo.lock)
pins the scanner build, including Tree-sitter 0.25.10 and the Rust and Java
grammars. A separate lockfile keeps Foxguard's grammar versions independent
of Made's editor grammar versions. [Dependency notices](THIRD-PARTY-LICENSES.md)
include the Apple silicon dependency set and Foxguard's vendored grammar notices.

To refresh the notices, run Made's pinned `cargo-about` against the helper's
locked manifest and append the unchanged license texts under Foxguard's
`crates/foxguard/vendor` directory.

```sh
cargo about generate --locked --fail --target aarch64-apple-darwin \
  --manifest-path crates/project_diagnostics_scanner/Cargo.toml \
  --config script/licenses/zed-licenses.toml script/licenses/project-diagnostics.md.hbs
```

Project Diagnostics maintainers review the rule and lockfile changes and
rerun both desktop checks and containment qualification. Product release
maintains signing and artifact verification.
