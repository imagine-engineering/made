use std::{
    collections::BTreeMap,
    panic::AssertUnwindSafe,
    sync::{Arc, LazyLock},
};

use graphite_core_types::{ProtoNodeIdentifier, registry::NODE_REGISTRY};
use graphite_editor::messages::portfolio::document::{
    DocumentMessageHandler, utility_types::error::EditorError,
};
use graphite_graph_craft::document::DocumentNodeImplementation;

use serde_json::Value;

use super::OriginalJson;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LegacyDocumentSchema {
    NetworkInterface,
    OriginalNetwork,
}

#[derive(Debug, thiserror::Error)]
pub enum LegacyInspectionError {
    #[error("The Graphite document exceeds its input byte budget.")]
    BudgetExceeded,
    #[error("The Graphite document does not identify a supported legacy layout.")]
    UnsupportedLayout,
    #[error("The Graphite document is not valid UTF-8: {0}")]
    Utf8(#[from] std::str::Utf8Error),
    #[error("The Graphite document JSON could not be read: {0}")]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Source(#[from] EditorError),
    #[error("The original Graphite document loader panicked.")]
    SourcePanic,
    #[error("The local Graphite node registry is unavailable.")]
    RegistryUnavailable,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LegacyNodeReplacement {
    pub target: &'static str,
    pub registered: bool,
}

// Graphite keeps NODE_REPLACEMENTS private. These are the compiled targets followed by
// their ordered aliases at 28ed22824fae8828756f6f4163db62f3585f21e0. They only
// describe the first identifier rewrite, before any port or topology migrations.
const NODE_REPLACEMENTS: &str = include_str!("legacy_node_replacements.tsv");

fn replacement_target(identifier: &str) -> Option<&'static str> {
    static TARGETS: LazyLock<BTreeMap<&str, &str>> = LazyLock::new(|| {
        NODE_REPLACEMENTS
            .lines()
            .filter_map(|line| line.split_once('\t'))
            .flat_map(|(target, names)| names.split('\t').map(move |alias| (alias, target)))
            .collect()
    });
    let base = identifier.split('<').next()?;
    TARGETS.get(base).copied().filter(|target| *target != base)
}

pub struct PreservedLegacyDocument {
    original_bytes: Arc<[u8]>,
    schema: LegacyDocumentSchema,
    build_hint: Option<String>,
    out_of_range_integers: usize,
    node_count: usize,
    unregistered_identifiers: BTreeMap<String, Option<LegacyNodeReplacement>>,
}

impl PreservedLegacyDocument {
    pub fn original_bytes(&self) -> &[u8] {
        &self.original_bytes
    }

    pub fn schema(&self) -> LegacyDocumentSchema {
        self.schema
    }

    pub fn build_hint(&self) -> Option<&str> {
        self.build_hint.as_deref()
    }

    pub fn out_of_range_integers(&self) -> usize {
        self.out_of_range_integers
    }

    pub fn node_count(&self) -> usize {
        self.node_count
    }

    pub fn unregistered_identifiers(&self) -> &BTreeMap<String, Option<LegacyNodeReplacement>> {
        &self.unregistered_identifiers
    }
}

// Graphite saturates unsigned inputs at i64::MAX during deserialization. Inspect
// the original network first, while an exact i64::MAX is still distinguishable.
fn out_of_range_integers(network: &Value) -> usize {
    fn count_inputs(inputs: Option<&Value>) -> usize {
        let Some(Value::Array(inputs)) = inputs else {
            return 0;
        };
        inputs
            .iter()
            .filter_map(|input| input.pointer("/Value/tagged_value")?.as_object())
            .filter(|tag| {
                tag.len() == 1
                    && ["U64", "U32", "I64", "Integer"].iter().any(|name| {
                        tag.get(*name)
                            .and_then(Value::as_u64)
                            .is_some_and(|number| i64::try_from(number).is_err())
                    })
            })
            .count()
    }

    fn count_node(node: &Value) -> usize {
        count_inputs(node.get("inputs"))
            + node
                .pointer("/implementation/Network")
                .map_or(0, out_of_range_integers)
    }

    let exports = count_inputs(network.get("exports").or_else(|| network.get("outputs")));
    let inputs: usize = match network.get("nodes") {
        Some(Value::Array(pairs)) => pairs
            .iter()
            .filter_map(|pair| pair.get(1))
            .map(count_node)
            .sum(),
        Some(Value::Object(nodes)) => nodes.values().map(count_node).sum(),
        _ => 0,
    };
    exports + inputs
}

pub fn inspect_legacy_document(
    bytes: &Arc<[u8]>,
    max_input_bytes: usize,
) -> Result<PreservedLegacyDocument, LegacyInspectionError> {
    if bytes.len() > max_input_bytes {
        return Err(LegacyInspectionError::BudgetExceeded);
    }
    let string = std::str::from_utf8(bytes)?;
    let OriginalJson(value) = serde_json::from_str(string)?;
    let fields = value
        .as_object()
        .ok_or(LegacyInspectionError::UnsupportedLayout)?;
    let schema = match (fields.get("network_interface"), fields.get("network")) {
        (Some(interface), None) if interface.is_object() => LegacyDocumentSchema::NetworkInterface,
        (None, Some(network)) if network.is_object() => LegacyDocumentSchema::OriginalNetwork,
        _ => return Err(LegacyInspectionError::UnsupportedLayout),
    };
    let build_hint = fields
        .get("commit_hash")
        .and_then(|value| value.as_str())
        .map(str::to_owned);
    let out_of_range_integers = match schema {
        LegacyDocumentSchema::NetworkInterface => value.pointer("/network_interface/network"),
        LegacyDocumentSchema::OriginalNetwork => value.get("network"),
    }
    .map_or(0, out_of_range_integers);
    drop(value);
    let document = std::panic::catch_unwind(AssertUnwindSafe(|| {
        DocumentMessageHandler::deserialize_document(string)
    }))
    .map_err(|_| LegacyInspectionError::SourcePanic)??;
    let registry = NODE_REGISTRY
        .lock()
        .map_err(|_| LegacyInspectionError::RegistryUnavailable)?;
    if registry.is_empty() {
        return Err(LegacyInspectionError::RegistryUnavailable);
    }

    let mut node_count = 0;
    let mut unregistered_identifiers = BTreeMap::new();
    let mut networks = vec![document.document_network()];
    while let Some(network) = networks.pop() {
        node_count += network.nodes.len();
        for node in network.nodes.values() {
            match &node.implementation {
                DocumentNodeImplementation::Network(network) => networks.push(network),
                DocumentNodeImplementation::ProtoNode(identifier)
                    if !registry.contains_key(identifier) =>
                {
                    unregistered_identifiers
                        .entry(identifier.as_str().to_owned())
                        .or_insert_with(|| {
                            replacement_target(identifier.as_str()).map(|target| {
                                LegacyNodeReplacement {
                                    target,
                                    registered: registry
                                        .get(&ProtoNodeIdentifier::new(target))
                                        .is_some_and(|constructors| !constructors.is_empty()),
                                }
                            })
                        });
                }
                _ => {}
            }
        }
    }
    Ok(PreservedLegacyDocument {
        original_bytes: bytes.clone(),
        schema,
        build_hint,
        out_of_range_integers,
        node_count,
        unregistered_identifiers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use graphite_editor::messages::portfolio::document::utility_types::network_interface::{
        NodeTemplate, NodeTemplateImplementation,
    };
    use graphite_graph_craft::document::NodeId;

    #[test]
    fn at_r06_1_inspects_pinned_legacy_and_preserves_unknown_source_fields() {
        let mut owner = DocumentMessageHandler::default();
        let identifier = "future_migration_fixture::UnknownNode";
        assert!(
            owner
                .network_interface
                .insert_node(
                    NodeId(81),
                    NodeTemplate {
                        implementation: NodeTemplateImplementation::ProtoNode(
                            ProtoNodeIdentifier::new(identifier)
                        ),
                        ..Default::default()
                    },
                    &[],
                )
                .is_none()
        );
        owner.commit_hash = "original-source-build".into();
        let mut value = serde_json::to_value(&owner).expect("pinned Graphite serializer");
        value["future_metadata"] = serde_json::json!({"name": "保存", "opaque": [0, 19, 82]});
        let mut raw = serde_json::to_vec_pretty(&value).expect("valid source JSON");
        raw.push(b'\n');
        let bytes = Arc::<[u8]>::from(raw.as_slice());
        let inspected =
            inspect_legacy_document(&bytes, 1024 * 1024).expect("open the pinned source layout");
        assert_eq!(inspected.schema(), LegacyDocumentSchema::NetworkInterface);
        assert_eq!(inspected.node_count(), owner.document_network().nodes.len());
        assert_eq!(inspected.build_hint(), Some("original-source-build"));
        assert_eq!(
            inspected.unregistered_identifiers().get(identifier),
            Some(&None)
        );
        assert_eq!(inspected.original_bytes(), raw);
    }

    #[test]
    fn at_r06_1_preserves_the_compiled_replacement_table_without_guessing_aliases() {
        use sha2::{Digest, Sha256};
        assert_eq!(
            format!(
                "{:x}",
                Sha256::digest(NODE_REPLACEMENTS.replace("\r\n", "\n"))
            ),
            "32f668ab11fedef8b4dc2441c9ecb38a468f1edbeacd68800002fb27aa5c6aa1"
        );
        let mut aliases = std::collections::BTreeSet::new();
        let mut targets = std::collections::BTreeSet::new();
        let mut identities = 0;
        for row in NODE_REPLACEMENTS.lines() {
            let (target, names) = row.split_once('\t').expect("target followed by aliases");
            assert!(!target.is_empty() && targets.insert(target));
            for alias in names.split('\t') {
                assert!(!alias.is_empty() && aliases.insert(alias));
                if alias == target {
                    identities += 1;
                    assert!(replacement_target(alias).is_none());
                } else {
                    assert_eq!(replacement_target(alias), Some(target));
                    assert_eq!(replacement_target(&format!("{alias}<T>")), Some(target));
                }
            }
        }
        assert_eq!((targets.len(), aliases.len(), identities), (166, 385, 10));
        for unknown in [
            "As u32",
            "math_nodes::asu32node",
            "future::math_nodes::AsU32Node",
            "brush_nodes::BrushNode",
            "math_nodes::AsU32NodeExtra",
        ] {
            assert_eq!(replacement_target(unknown), None);
        }
    }

    #[test]
    fn at_r06_1_reports_historical_identifiers_without_converting_their_inputs() {
        use graphite_graph_craft::document::{NodeInput, value::TaggedValue};
        let cases = [
            ("math_nodes::AsU32Node", "math_nodes::AsIntegerNode"),
            ("math_nodes::AsU64Node", "math_nodes::AsIntegerNode"),
            ("math_nodes::AsF64Node", "math_nodes::AsNumberNode"),
            (
                "math_nodes::HexToColorNode",
                "math_nodes::StringToColorNode",
            ),
            (
                "raster_nodes::adjustments::LuminanceNode",
                "raster_nodes::adjustments::DesaturateNode",
            ),
        ];
        let mut owner = DocumentMessageHandler::default();
        for (index, (identifier, _)) in cases.iter().enumerate() {
            let template = NodeTemplate {
                implementation: NodeTemplateImplementation::ProtoNode(ProtoNodeIdentifier::new(
                    identifier,
                )),
                inputs: vec![NodeInput::value(TaggedValue::Integer(31415926), false)],
                ..Default::default()
            };
            assert!(
                owner
                    .network_interface
                    .insert_node(NodeId(index as u64 + 1), template, &[])
                    .is_none()
            );
        }
        let mut document = serde_json::to_value(&owner).expect("serializer");
        document["unknown_legacy_value"] = serde_json::json!(u64::MAX);
        let original = serde_json::to_string(&document)
            .expect("opaque fields")
            .replacen(
                r#"{"Integer":31415926}"#,
                r#"{"U64":18446744073709551615}"#,
                1,
            );
        let loaded =
            DocumentMessageHandler::deserialize_document(&original).expect("pinned reader");
        let saturated = loaded
            .document_network()
            .nodes
            .values()
            .filter(|node| {
                node.inputs.first().and_then(NodeInput::as_value)
                    == Some(&TaggedValue::Integer(i64::MAX))
            })
            .count();
        assert_eq!(saturated, 1);
        let bytes: Arc<[u8]> = original.as_bytes().into();
        let inspected =
            inspect_legacy_document(&bytes, bytes.len()).expect("read historical document");
        assert_eq!(inspected.out_of_range_integers(), 1);
        assert_eq!(inspected.node_count(), cases.len());
        assert_eq!(inspected.unregistered_identifiers().len(), cases.len());
        for (alias, target) in cases {
            assert_eq!(
                inspected.unregistered_identifiers().get(alias),
                Some(&Some(LegacyNodeReplacement {
                    target,
                    registered: true
                }))
            );
        }
        assert_eq!(inspected.original_bytes(), original.as_bytes());
    }

    #[test]
    fn at_r06_1_detects_unsigned_overflow_in_historical_networks_and_nested_exports() {
        let integer =
            |value| serde_json::json!({"Value":{"tagged_value":{"U64":value},"exposed":true}});
        let huge = integer(u64::MAX);
        let network = serde_json::json!({
            "nodes":{"4":{
                "inputs":[integer(i64::MAX as u64), integer(u64::from(u32::MAX)), huge],
                "implementation":{"Network":{
                    "nodes":[[11,{"inputs":[integer(i64::MAX as u64 + 1)]}]],
                    "exports":[huge]
                }},
                "metadata":{"inputs":[huge]}
            }},
            "outputs":[huge]
        });
        assert_eq!(out_of_range_integers(&network), 4);
    }

    #[test]
    fn at_r06_1_reports_duplicate_unreadable_and_unrecognized_legacy_layouts() {
        let duplicate =
            Arc::<[u8]>::from(br#"{"network_interface":{},"network_interface":{}}"#.as_slice());
        assert!(
            matches!(inspect_legacy_document(&duplicate, 4096), Err(LegacyInspectionError::Json(error)) if error.to_string().contains("duplicate object key"))
        );
        let future =
            Arc::<[u8]>::from(br#"{"format_version":2,"graph":{},"field":[0,1]}"#.as_slice());
        assert!(matches!(
            inspect_legacy_document(&future, 4096),
            Err(LegacyInspectionError::UnsupportedLayout)
        ));
        let incomplete = Arc::<[u8]>::from(br#"{"network_interface":{}}"#.as_slice());
        assert!(matches!(
            inspect_legacy_document(&incomplete, 4096),
            Err(LegacyInspectionError::Source(_))
        ));
        assert!(matches!(
            inspect_legacy_document(&future, 1),
            Err(LegacyInspectionError::BudgetExceeded)
        ));
    }
}
