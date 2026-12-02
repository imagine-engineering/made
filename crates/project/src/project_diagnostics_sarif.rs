use anyhow::{Context as _, Result, ensure};
use serde_json::{Value, json};
use std::path::{Component, Path, PathBuf};

use crate::project_diagnostics::SourceCheck;

const MAX_REPORT_BYTES: usize = 512 * 1024;
const MAX_RESULTS: usize = 256;
const MAX_LINE: u64 = 10_000_000;

#[derive(Debug, PartialEq, Eq)]
pub struct ImportedFinding {
    pub tool: String,
    pub rule: String,
    pub path: PathBuf,
    pub line: u64,
    pub message: String,
}

pub async fn read_selected_report(
    filesystem: &dyn fs::Fs,
    path: &Path,
) -> Result<Vec<ImportedFinding>> {
    let directory = path.parent().context("Select a local SARIF file")?;
    let name = path.file_name().context("The SARIF file has no name")?;
    let root = filesystem.capture_confined_root(directory).await?;
    let report = filesystem
        .read_confined_file(&root, directory, Path::new(name), MAX_REPORT_BYTES)
        .await?;
    parse_report(&report.bytes)
}

fn safe_relative_uri(uri: &str) -> bool {
    !uri.is_empty()
        && uri.len() <= 512
        && !uri.contains(['\\', ':', '%', '?', '#'])
        && !uri.chars().any(char::is_control)
        && uri
            .split('/')
            .all(|part| !matches!(part, "" | "." | ".." | ".git"))
        && Path::new(uri)
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
}

fn bounded_string(value: &Value, max: usize) -> Result<String> {
    let text = value.as_str().context("Expected a SARIF text field")?;
    ensure!(
        !text.is_empty() && text.len() <= max && !text.chars().any(char::is_control),
        "The selected SARIF report contains an invalid or oversized text field"
    );
    Ok(text.to_owned())
}

fn parse_report(bytes: &[u8]) -> Result<Vec<ImportedFinding>> {
    ensure!(
        bytes.len() <= MAX_REPORT_BYTES,
        "Selected SARIF report exceeds the size limit"
    );
    let report: Value = serde_json::from_slice(bytes)?;
    ensure!(
        report["version"] == "2.1.0",
        "The report must use SARIF 2.1.0"
    );
    let runs = report["runs"].as_array().context("Missing SARIF runs")?;
    ensure!(
        runs.len() == 1,
        "Select a SARIF report with exactly one run"
    );
    let run = runs.first().context("The SARIF report has no run")?;
    ensure!(
        run.get("originalUriBaseIds").is_none()
            && run.get("externalPropertyFileReferences").is_none(),
        "External bases and properties are outside the supported SARIF subset"
    );
    let tool = bounded_string(&run["tool"]["driver"]["name"], 100)?;
    let results = run["results"].as_array().context("Missing SARIF results")?;
    ensure!(
        results.len() <= MAX_RESULTS,
        "Selected SARIF report exceeds the result limit"
    );
    results
        .iter()
        .map(|result| {
            ensure!(
                result.get("relatedLocations").is_none() && result.get("codeFlows").is_none(),
                "Related locations and code flows are outside the supported SARIF subset"
            );
            let locations = result["locations"]
                .as_array()
                .context("Missing SARIF locations")?;
            ensure!(
                locations.len() == 1,
                "Each imported finding must have one location"
            );
            let location =
                &locations.first().context("Missing SARIF location")?["physicalLocation"];
            let artifact = &location["artifactLocation"];
            ensure!(
                artifact.get("uriBaseId").is_none() && artifact.get("index").is_none(),
                "Only project-relative artifact URIs are supported"
            );
            let uri = artifact["uri"]
                .as_str()
                .context("Missing SARIF artifact URI")?;
            ensure!(
                safe_relative_uri(uri),
                "Unsafe or unsupported SARIF artifact URI"
            );
            let region = &location["region"];
            let line = region["startLine"]
                .as_u64()
                .context("Missing SARIF source line")?;
            ensure!((1..=MAX_LINE).contains(&line), "Invalid SARIF source line");
            if let Some(end) = region.get("endLine") {
                ensure!(
                    end.as_u64()
                        .is_some_and(|end| (line..=MAX_LINE).contains(&end)),
                    "Invalid SARIF end line"
                );
            }
            for field in ["startColumn", "endColumn"] {
                if let Some(column) = region.get(field) {
                    ensure!(
                        column
                            .as_u64()
                            .is_some_and(|column| (1..=MAX_LINE).contains(&column)),
                        "Invalid SARIF column"
                    );
                }
            }
            if let (Some(start), Some(end)) =
                (region["startColumn"].as_u64(), region["endColumn"].as_u64())
            {
                if region["endLine"].as_u64().unwrap_or(line) == line {
                    ensure!(end >= start, "Invalid SARIF column order");
                }
            }
            Ok(ImportedFinding {
                tool: tool.clone(),
                rule: bounded_string(&result["ruleId"], 100)?,
                message: bounded_string(&result["message"]["text"], 512)?,
                path: PathBuf::from(uri),
                line,
            })
        })
        .collect()
}

pub fn export_source_reports<'a>(
    reports: impl IntoIterator<Item = &'a SourceCheck>,
) -> Result<String> {
    let mut findings = Vec::new();
    let mut complete = true;
    for report in reports {
        complete &= report.complete;
        let path = report
            .path
            .path
            .as_std_path()
            .to_str()
            .context("The source path is not UTF-8")?;
        ensure!(
            safe_relative_uri(path),
            "A selected source path cannot be exported as SARIF"
        );
        ensure!(
            report.findings.len() <= MAX_RESULTS - findings.len(),
            "The exported SARIF would exceed the result limit. Check a smaller selection before exporting."
        );
        findings.extend(report.findings.iter().map(|finding| {
            json!({
                "ruleId": finding.rule,
                "message": {"text": finding.message},
                "locations": [{"physicalLocation": {
                    "artifactLocation": {"uri": path},
                    "region": {"startLine": finding.line},
                }}],
            })
        }));
    }
    let output = serde_json::to_string_pretty(&json!({
        "version": "2.1.0",
        "runs": [{
            "tool": {"driver": {"name": "Made Project Diagnostics"}},
            "properties": {"complete": complete},
            "results": findings,
        }],
    }))?;
    ensure!(
        output.len() <= MAX_REPORT_BYTES,
        "The exported SARIF would exceed the size limit"
    );
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(uri: &str, line: u64) -> Vec<u8> {
        serde_json::to_vec(&json!({
            "version": "2.1.0",
            "$schema": "https://example.invalid/sarif.json",
            "runs": [{
                "tool": {"driver": {"name": "Fixture scanner"}},
                "results": [{
                    "ruleId": "test/rule",
                    "message": {"text": "A bounded finding"},
                    "locations": [{"physicalLocation": {
                        "artifactLocation": {"uri": uri},
                        "region": {"startLine": line},
                    }}],
                }],
            }],
        }))
        .expect("serialize local fixture")
    }

    #[test]
    fn accepts_relative_lines_as_external_evidence() {
        let report = parse_report(&sample("src/Test.java", 3)).expect("bounded report");
        assert_eq!(report[0].tool, "Fixture scanner");
        assert_eq!(report[0].path, Path::new("src/Test.java"));
        assert_eq!(report[0].line, 3);
    }

    #[test]
    fn rejects_ambiguous_outside_and_oversize_inputs() {
        for path in [
            "../Test.java",
            "/src/Test.java",
            "src/%2e%2e/Test.java",
            "https://example.invalid/Test.java",
            "src/.git/Test.java",
            "src\\Test.java",
        ] {
            assert!(parse_report(&sample(path, 1)).is_err(), "{path}");
        }
        assert!(parse_report(&sample("file.rs", 0)).is_err());
        assert!(parse_report(&vec![b' '; MAX_REPORT_BYTES + 1]).is_err());
    }
}
