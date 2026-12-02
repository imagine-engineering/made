use foxguard::{
    engine::parser::parse_file,
    rules::{Rule, java_primitives::WeakCipher, rust_lang::TlsVerifyDisabled},
};
use serde::{Deserialize, Serialize};
use std::io::{self, Read as _, Write as _};

const MAX_SOURCE_FILES: usize = 16;
const MAX_SOURCE_BYTES: usize = 256 * 1024;
const MAX_REQUEST_BYTES: u64 = 25 * 1024 * 1024;
const MAX_FINDINGS: usize = 256;

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Language {
    Rust,
    Java,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    language: Language,
    source: String,
}

#[derive(Serialize)]
struct Finding {
    rule: String,
    start: usize,
    end: usize,
    line: usize,
    message: &'static str,
}

#[derive(Serialize)]
struct Report {
    index: usize,
    complete: bool,
    findings: Vec<Finding>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    enter_sandbox()?;
    let mut out = io::stdout().lock();
    out.write_all(b"MADE-DIAGNOSTICS 2\n")?;
    out.flush()?;
    let mut input = Vec::new();
    io::stdin()
        .take(MAX_REQUEST_BYTES + 1)
        .read_to_end(&mut input)?;
    if input.len() as u64 > MAX_REQUEST_BYTES {
        return Err("source request exceeded its size limit".into());
    }
    let requests: Vec<Request> = serde_json::from_slice(&input)?;
    let reports = check_manifest(&requests)?;
    serde_json::to_writer(out, &reports)?;
    Ok(())
}

#[cfg(target_os = "macos")]
fn enter_sandbox() -> io::Result<()> {
    use std::ffi::{CStr, c_char, c_int};
    use std::ptr;

    #[link(name = "sandbox")]
    unsafe extern "C" {
        fn sandbox_init(profile: *const c_char, flags: u64, error: *mut *mut c_char) -> c_int;
        fn sandbox_free_error(error: *mut c_char);
    }

    // The loader has already mapped the signed helper and its system libraries.
    // Only inherited pipe descriptors are needed after this point.
    let profile = c"(version 1) (deny default) (allow sysctl-read)";
    let mut error = ptr::null_mut();
    // The profile is terminated and the error pointer is writable.
    let result = unsafe { sandbox_init(profile.as_ptr(), 0, &mut error) };
    if result == 0 {
        return Ok(());
    }
    let message = if error.is_null() {
        "Seatbelt could not be initialized".to_owned()
    } else {
        // Seatbelt owns a terminated string until sandbox_free_error.
        let message = unsafe { CStr::from_ptr(error) }
            .to_string_lossy()
            .into_owned();
        unsafe { sandbox_free_error(error) };
        message
    };
    Err(io::Error::other(message))
}

#[cfg(not(target_os = "macos"))]
fn enter_sandbox() -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "Scanner isolation is not qualified on this host",
    ))
}

fn check_manifest(requests: &[Request]) -> Result<Vec<Report>, Box<dyn std::error::Error>> {
    if requests.is_empty() || requests.len() > MAX_SOURCE_FILES {
        return Err("invalid source manifest size".into());
    }
    if requests
        .iter()
        .any(|request| request.source.len() > MAX_SOURCE_BYTES)
    {
        return Err("a source file exceeded its size limit".into());
    }
    let mut remaining = MAX_FINDINGS;
    requests
        .iter()
        .enumerate()
        .map(|(index, request)| {
            let report = check(index, request, remaining)?;
            remaining -= report.findings.len();
            Ok(report)
        })
        .collect()
}

fn check(
    index: usize,
    request: &Request,
    remaining: usize,
) -> Result<Report, Box<dyn std::error::Error>> {
    let (language, rule, message): (_, &dyn Rule, _) = match request.language {
        Language::Rust => (
            foxguard::Language::Rust,
            &TlsVerifyDisabled,
            "This call disables TLS certificate verification.",
        ),
        Language::Java => (
            foxguard::Language::Java,
            &WeakCipher,
            "This transformation uses an obsolete cipher or an insecure block mode.",
        ),
    };
    let source = &request.source;
    let tree = parse_file(source, language).ok_or("Foxguard returned no syntax tree")?;
    let reported = rule.check(source, &tree);
    let mut line_starts = vec![0];
    line_starts.extend(
        source
            .bytes()
            .enumerate()
            .filter_map(|(offset, byte)| (byte == b'\n').then_some(offset + 1)),
    );
    let offset = |line: usize, column: usize| {
        let line_index = line.checked_sub(1)?;
        let line_start = *line_starts.get(line_index)?;
        let line_end = line_starts.get(line).map_or(source.len(), |next| next - 1);
        let offset = line_start.checked_add(column.checked_sub(1)?)?;
        (offset <= line_end && source.is_char_boundary(offset)).then_some(offset)
    };
    let complete = !tree.root_node().has_error() && reported.len() <= remaining;
    let findings = reported
        .into_iter()
        .take(remaining)
        .map(|finding| {
            if finding.rule_id != rule.id() {
                return Err("Foxguard returned a finding outside the selected rule");
            }
            let start = offset(finding.line, finding.column)
                .ok_or("Foxguard returned an invalid start position")?;
            let end = offset(finding.end_line, finding.end_column)
                .filter(|end| *end > start)
                .ok_or("Foxguard returned an invalid end position")?;
            // Foxguard also returns literal snippets. Only source offsets and the
            // allowlisted static message may leave the helper.
            Ok(Finding {
                rule: finding.rule_id,
                start,
                end,
                line: finding.line,
                message,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Report {
        index,
        complete,
        findings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_only_admitted_rules_and_exact_ranges() {
        for (language, source, expected, rule) in [
            (
                Language::Rust,
                "fn f() {\n    client.danger_accept_invalid_certs(true);\n    client.danger_accept_invalid_certs(false);\n}",
                "client.danger_accept_invalid_certs(true)",
                "rs/tls-verify-disabled",
            ),
            (
                Language::Java,
                r#"class Example {
    void f() { Cipher.getInstance("DES"); Cipher.getInstance("AES/GCM/NoPadding"); }
}"#,
                r#"Cipher.getInstance("DES")"#,
                "java/no-weak-crypto",
            ),
        ] {
            let request = Request {
                language,
                source: source.into(),
            };
            let report = check(0, &request, MAX_FINDINGS).expect("parse fixture");
            assert!(report.complete);
            assert_eq!(report.findings.len(), 1);
            let finding = &report.findings[0];
            assert_eq!(finding.rule, rule);
            assert_eq!(finding.line, 2);
            assert_eq!(
                request.source.get(finding.start..finding.end),
                Some(expected)
            );
        }
    }

    #[test]
    fn mixed_manifest_preserves_per_file_coverage_at_the_shared_finding_limit() {
        let requests = [
            Request {
                language: Language::Rust,
                source: "fn example() { client.danger_accept_invalid_certs(true); }"
                    .repeat(MAX_FINDINGS),
            },
            Request {
                language: Language::Java,
                source: r#"class Fixture { void example() { Cipher.getInstance("DES"); } }"#.into(),
            },
            Request {
                language: Language::Rust,
                source: "fn example() {}".into(),
            },
        ];
        let reports = check_manifest(&requests).expect("mixed source manifest");
        assert_eq!(reports.len(), 3);
        assert!(reports[0].complete);
        assert_eq!(reports[0].findings.len(), MAX_FINDINGS);
        assert_eq!(reports[1].index, 1);
        assert!(!reports[1].complete);
        assert!(reports[1].findings.is_empty());
        assert!(reports[2].complete);
    }

    #[test]
    fn malformed_input_cannot_qualify_as_complete() {
        let request = Request {
            language: Language::Rust,
            source: "fn main( {".into(),
        };
        assert!(
            !check(0, &request, MAX_FINDINGS)
                .expect("parse fixture")
                .complete
        );
    }
}
