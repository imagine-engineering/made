use foxguard::{
    engine::parser::parse_file,
    rules::{Rule, java_primitives::WeakCipher, rust_lang::TlsVerifyDisabled},
};
use serde::{Deserialize, Serialize};
use std::io::{self, Read as _, Write as _};

const MAX_REQUEST_BYTES: u64 = 2 * 1024 * 1024;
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
    complete: bool,
    findings: Vec<Finding>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    enter_sandbox()?;
    let mut out = io::stdout().lock();
    out.write_all(b"MADE-DIAGNOSTICS 1\n")?;
    out.flush()?;
    let mut input = Vec::new();
    io::stdin()
        .take(MAX_REQUEST_BYTES + 1)
        .read_to_end(&mut input)?;
    if input.len() as u64 > MAX_REQUEST_BYTES {
        return Err("source request exceeded its size limit".into());
    }
    let request: Request = serde_json::from_slice(&input)?;
    let report = check(&request)?;
    serde_json::to_writer(out, &report)?;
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

fn check(request: &Request) -> Result<Report, Box<dyn std::error::Error>> {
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
    let complete = !tree.root_node().has_error() && reported.len() <= MAX_FINDINGS;
    let findings = reported
        .into_iter()
        .take(MAX_FINDINGS)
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
    Ok(Report { complete, findings })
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
            let report = check(&request).expect("parse fixture");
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
    fn malformed_input_cannot_qualify_as_complete() {
        let request = Request {
            language: Language::Rust,
            source: "fn main( {".into(),
        };
        assert!(!check(&request).expect("parse fixture").complete);
    }
}
