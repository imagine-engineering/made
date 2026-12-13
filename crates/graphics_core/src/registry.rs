use std::{collections::BTreeMap, fmt, sync::OnceLock};

use graphite_core_types::{
    Color, NodeIOTypes, ProtoNodeIdentifier, item, list,
    registry::{NODE_METADATA, NODE_REGISTRY, NodeMetadata},
};
use graphite_editor::messages::portfolio::document::{
    node_graph::{
        document_node_definitions::{
            DocumentNodeDefinition, collect_node_types, resolve_network_node_type,
        },
        utility_types::{FrontendNodeType, InputTypeConstraint},
    },
    utility_types::network_interface::{
        NodeNetworkTemplate, NodeTemplate, NodeTemplateImplementation, NodeTypePersistentMetadata,
    },
};
use graphite_graph_craft::document::{
    NodeId, NodeInput,
    value::{DVec2, TaggedValue},
};
use graphite_std::{Artboard, Graphic, Vector};

#[derive(Clone, Debug)]
pub struct RegisteredNode {
    pub metadata: NodeMetadata,
    pub signatures: Vec<NodeIOTypes>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegistryError {
    MetadataTablePoisoned,
    ConstructorTablePoisoned,
    MissingSourceNode,
    SourceCatalogUnavailable,
}

impl fmt::Display for RegistryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MetadataTablePoisoned => {
                formatter.write_str("The source node metadata table is poisoned")
            }
            Self::ConstructorTablePoisoned => {
                formatter.write_str("The source node constructor table is poisoned")
            }
            Self::MissingSourceNode => {
                formatter.write_str("The node is missing from the source registry")
            }
            Self::SourceCatalogUnavailable => {
                formatter.write_str("The pinned Graphite node catalog could not be loaded")
            }
        }
    }
}

impl std::error::Error for RegistryError {}

pub fn registered_node(identifier: &str) -> Result<RegisteredNode, RegistryError> {
    let identifier = ProtoNodeIdentifier::with_owned_string(identifier.to_owned());
    let metadata = {
        let metadata = NODE_METADATA
            .lock()
            .map_err(|_| RegistryError::MetadataTablePoisoned)?;
        metadata.get(&identifier).cloned()
    };
    let signatures = {
        let registry = NODE_REGISTRY
            .lock()
            .map_err(|_| RegistryError::ConstructorTablePoisoned)?;
        registry.get(&identifier).map(|constructors| {
            constructors
                .iter()
                .map(|(_, signature)| signature.clone())
                .collect()
        })
    };
    Ok(RegisteredNode {
        metadata: metadata.ok_or(RegistryError::MissingSourceNode)?,
        signatures: signatures.ok_or(RegistryError::MissingSourceNode)?,
    })
}

pub const CUSTOM_NODE_NAME: &str = "Custom Node";
pub const CUSTOM_NODE_IDENTIFIER: &str = "NETWORK:Custom Node";
pub(crate) const MERGE_NODE_NAME: &str = "Merge";
pub(crate) const MERGE_NODE_IDENTIFIER: &str = "NETWORK:Merge";
pub(crate) const ARTBOARD_NODE_NAME: &str = "Artboard";
pub(crate) const ARTBOARD_NODE_IDENTIFIER: &str = "NETWORK:Artboard";
pub(crate) const SPLIT_VEC2_NODE_NAME: &str = "Split Vec2";
pub(crate) const SPLIT_VEC2_NODE_IDENTIFIER: &str = "NETWORK:Split Vec2";
pub(crate) const SPLIT_CHANNELS_NODE_NAME: &str = "Split Channels";
pub(crate) const SPLIT_CHANNELS_NODE_IDENTIFIER: &str = "NETWORK:Split Channels";

pub(crate) fn split_channels_node_definition() -> Option<&'static DocumentNodeDefinition> {
    use graphite_raster_nodes::adjustments::{RedGreenBlueAlpha, extract_channel};
    use graphite_raster_types::{CPU, Raster};

    let definition = resolve_network_node_type(SPLIT_CHANNELS_NODE_NAME)?;
    let template = &definition.node_template;
    let NodeTemplateImplementation::Network(network) = &template.implementation else {
        return None;
    };
    let channels = [
        (NodeId(0), RedGreenBlueAlpha::Red),
        (NodeId(1), RedGreenBlueAlpha::Green),
        (NodeId(2), RedGreenBlueAlpha::Blue),
        (NodeId(3), RedGreenBlueAlpha::Alpha),
    ];
    if template.inputs.as_slice() != [NodeInput::type_default(list!(Raster<CPU>), true)]
        || template.output_names.as_slice() != ["", "Red", "Green", "Blue", "Alpha"]
        || !matches!(
            template.node_type_metadata,
            NodeTypePersistentMetadata::Node(_)
        )
        || network.reference.as_deref() != Some(SPLIT_CHANNELS_NODE_NAME)
        || !network.scope_injections.is_empty()
        || network.nodes.len() != channels.len()
        || network.exports.as_slice()
            != [
                NodeInput::value(TaggedValue::None, false),
                NodeInput::node(NodeId(0), 0),
                NodeInput::node(NodeId(1), 0),
                NodeInput::node(NodeId(2), 0),
                NodeInput::node(NodeId(3), 0),
            ]
    {
        return None;
    }
    channels.into_iter().all(|(id, channel)| {
        network.nodes.get(&id).is_some_and(|node| {
            matches!(&node.implementation,
                NodeTemplateImplementation::ProtoNode(identifier) if identifier == &extract_channel::IDENTIFIER)
                && node.inputs.as_slice() == [
                    NodeInput::import(list!(Raster<CPU>), 0),
                    NodeInput::value(TaggedValue::RedGreenBlueAlpha(channel), false),
                ]
        })
    }).then_some(definition)
}

pub(crate) fn split_vec2_node_definition() -> Option<&'static DocumentNodeDefinition> {
    use graphite_std::extract_xy::{XY, extract_xy};

    let definition = resolve_network_node_type(SPLIT_VEC2_NODE_NAME)?;
    let template = &definition.node_template;
    let NodeTemplateImplementation::Network(network) = &template.implementation else {
        return None;
    };
    if template.inputs.as_slice() != [NodeInput::value(TaggedValue::DVec2(DVec2::ZERO), true)]
        || template.output_names.as_slice() != ["", "X", "Y"]
        || !matches!(
            template.node_type_metadata,
            NodeTypePersistentMetadata::Node(_)
        )
        || network.reference.as_deref() != Some(SPLIT_VEC2_NODE_NAME)
        || !network.scope_injections.is_empty()
        || network.nodes.len() != 2
        || network.exports.as_slice()
            != [
                NodeInput::value(TaggedValue::None, false),
                NodeInput::node(NodeId(0), 0),
                NodeInput::node(NodeId(1), 0),
            ]
    {
        return None;
    }
    [(NodeId(0), XY::X), (NodeId(1), XY::Y)]
        .into_iter()
        .all(|(id, axis)| {
            network.nodes.get(&id).is_some_and(|node| {
                matches!(&node.implementation,
                    NodeTemplateImplementation::ProtoNode(identifier) if identifier == &extract_xy::IDENTIFIER)
                    && node.inputs.as_slice() == [
                        NodeInput::import(item!(DVec2), 0),
                        NodeInput::value(TaggedValue::XY(axis), false),
                    ]
            })
        })
        .then_some(definition)
}

pub(crate) const PATH_CONTENT_MONITOR: NodeId = NodeId(0);

pub(crate) fn path_node_definition() -> Option<&'static DocumentNodeDefinition> {
    let definition = resolve_network_node_type("Path")?;
    pinned_path_template(&definition.node_template).then_some(definition)
}

fn pinned_path_template(template: &NodeTemplate) -> bool {
    use graphite_graph_craft::{document::DocumentNodeMetadata, generic};
    use graphite_std::{
        memo,
        vector::{VectorModification, path_modify},
    };

    let NodeTemplateImplementation::Network(network) = &template.implementation else {
        return false;
    };
    let (Some(monitor), Some(modify)) = (
        network.nodes.get(&PATH_CONTENT_MONITOR),
        network.nodes.get(&NodeId(1)),
    ) else {
        return false;
    };
    template.inputs.as_slice()
        == [
            NodeInput::type_default(item!(Vector), true),
            NodeInput::value(TaggedValue::VectorModification(Default::default()), false),
        ]
        && template.output_names.as_slice() == ["Modified"]
        && network.reference.as_deref() == Some("Path")
        && network.scope_injections.is_empty()
        && network.nodes.len() == 2
        && network.exports.as_slice() == [NodeInput::node(NodeId(1), 0)]
        && monitor.implementation
            == NodeTemplateImplementation::ProtoNode(memo::monitor::IDENTIFIER)
        && monitor.skip_deduplication
        && monitor.call_argument == generic!(T)
        && monitor.inputs.as_slice() == [NodeInput::import(generic!(T), 0)]
        && modify.implementation == NodeTemplateImplementation::ProtoNode(path_modify::IDENTIFIER)
        && !modify.skip_deduplication
        && modify.call_argument == generic!(T)
        && modify.inputs.as_slice()
            == [
                NodeInput::node(PATH_CONTENT_MONITOR, 0),
                NodeInput::import(graphite_core_types::concrete!(VectorModification), 1),
                NodeInput::Reflection(DocumentNodeMetadata::DocumentNodePath),
            ]
}

pub(crate) fn custom_node_definition() -> Option<&'static DocumentNodeDefinition> {
    let definition = resolve_network_node_type(CUSTOM_NODE_NAME)?;
    let template = &definition.node_template;
    let NodeTemplateImplementation::Network(network) = &template.implementation else {
        return None;
    };
    let expected = NodeNetworkTemplate {
        reference: Some(definition.identifier.into()),
        ..Default::default()
    };
    (template.inputs.is_empty() && *network == expected).then_some(definition)
}

pub(crate) fn merge_node_definition() -> Option<&'static DocumentNodeDefinition> {
    let definition = resolve_network_node_type(MERGE_NODE_NAME)?;
    let template = &definition.node_template;
    let NodeTemplateImplementation::Network(network) = &template.implementation else {
        return None;
    };
    let input = NodeInput::type_default(list!(Graphic), true);
    (matches!(
        template.node_type_metadata,
        NodeTypePersistentMetadata::Layer(_)
    ) && template.inputs.as_slice() == [input.clone(), input]
        && template.output_names.as_slice() == ["Out"]
        && network.reference.as_deref() == Some(MERGE_NODE_NAME)
        && network.scope_injections.is_empty()
        && network.nodes.len() == 6
        && network.exports.as_slice() == [NodeInput::node(NodeId(5), 0)])
    .then_some(definition)
}

pub(crate) fn artboard_node_definition() -> Option<&'static DocumentNodeDefinition> {
    let definition = resolve_network_node_type(ARTBOARD_NODE_NAME)?;
    let template = &definition.node_template;
    let NodeTemplateImplementation::Network(network) = &template.implementation else {
        return None;
    };
    (matches!(
        template.node_type_metadata,
        NodeTypePersistentMetadata::Layer(_)
    ) && template.inputs.as_slice()
        == [
            NodeInput::type_default(list!(Artboard), true),
            NodeInput::type_default(list!(Graphic), true),
            NodeInput::value(TaggedValue::DVec2(DVec2::ZERO), false),
            NodeInput::value(TaggedValue::DVec2(DVec2::new(1920., 1080.)), false),
            NodeInput::value(TaggedValue::Color(Color::WHITE), false),
            NodeInput::value(TaggedValue::Bool(true), false),
        ]
        && template.output_names.as_slice() == ["Out"]
        && network.reference.as_deref() == Some(ARTBOARD_NODE_NAME)
        && network.scope_injections.is_empty()
        && network.nodes.len() == 5
        && network.exports.as_slice() == [NodeInput::node(NodeId(4), 0)])
    .then_some(definition)
}

pub struct GraphiteCatalogCategory {
    pub name: &'static str,
    pub nodes: Vec<&'static FrontendNodeType>,
}

pub struct GraphiteNodeCatalog {
    entries: &'static [FrontendNodeType],
}

impl GraphiteNodeCatalog {
    pub fn load() -> Result<Self, RegistryError> {
        static SOURCE: OnceLock<Vec<FrontendNodeType>> = OnceLock::new();
        let entries = std::panic::catch_unwind(|| SOURCE.get_or_init(collect_node_types))
            .map_err(|_| RegistryError::SourceCatalogUnavailable)?;
        Ok(Self { entries })
    }

    pub fn search(&self, query: &str) -> Vec<GraphiteCatalogCategory> {
        let lower = query.to_lowercase();
        let mut type_term = None;
        let mut terms = vec![lower.as_str()];
        if let Some(type_search) = lower.strip_prefix("type:") {
            let mut words = type_search.split_whitespace();
            type_term = words.next();
            terms = words.collect();
        }
        let mut categories = BTreeMap::<&str, Vec<&FrontendNodeType>>::new();
        for node in self.entries {
            if type_term.is_some_and(|term| {
                !node.input_types.iter().any(|constraint| match constraint {
                    InputTypeConstraint::All => true,
                    InputTypeConstraint::Limited(types) => types
                        .iter()
                        .any(|input_type| input_type.to_lowercase().contains(term)),
                })
            }) {
                continue;
            }
            let name = node.name.to_lowercase();
            let category = node.category.to_lowercase();
            if !terms.iter().all(|term| {
                name.contains(term)
                    || category.contains(term)
                    || (node.name == MERGE_NODE_NAME && "layer".contains(term))
            }) {
                continue;
            }
            categories.entry(&node.category).or_default().push(node);
        }
        let mut groups = categories
            .into_iter()
            .map(|(name, nodes)| GraphiteCatalogCategory { name, nodes })
            .collect::<Vec<_>>();
        groups
            .sort_by_cached_key(|group| (catalog_priority(group.name), group.name.to_lowercase()));
        groups
    }
}

fn catalog_priority(category: &str) -> usize {
    const FIRST_CATEGORIES: [&str; 5] = ["UNCATEGORIZED", "General", "Value", "Math", "Style"];
    if category.starts_with("Debug") {
        return FIRST_CATEGORIES.len() + 1;
    }
    FIRST_CATEGORIES
        .iter()
        .position(|prefix| category.starts_with(prefix))
        .unwrap_or(FIRST_CATEGORIES.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    use graphite_core_types::{
        Color, Context, NodeParameter, Type, concrete, fn_type_fut, item, list,
        list::{Item, List},
        registry::{RegistryValueSource, RegistryWidgetOverride},
    };
    use graphite_glam::DVec2;
    use graphite_math_nodes::{
        absolute_value, ceiling, divide, floor, reciprocal, root, round, sign, subtract,
    };
    use graphite_raster_nodes::adjustments::{invert, make_opaque};
    use graphite_raster_types::{CPU, Raster};
    use graphite_vector_types::Gradient;

    #[test]
    fn at_gra_node_195_1_joins_the_pinned_text_to_vector_contract() {
        use graphite_std::text::text_to_vector;

        let identifier = text_to_vector::IDENTIFIER;
        assert_eq!(identifier.as_str(), "graphene_std::text::TextToVectorNode");
        assert_eq!(text_to_vector::StringInput::INDEX, 0);
        check_text_outline_registration(identifier, "Text to Vector", concrete!(Item<Vector>));
    }

    #[test]
    fn at_gra_node_196_1_joins_the_pinned_text_to_vector_glyphs_contract() {
        use graphite_std::text::text_to_vector_glyphs;

        let identifier = text_to_vector_glyphs::IDENTIFIER;
        assert_eq!(
            identifier.as_str(),
            "graphene_std::text::TextToVectorGlyphsNode"
        );
        assert_eq!(text_to_vector_glyphs::StringInput::INDEX, 0);
        check_text_outline_registration(
            identifier,
            "Text to Vector Glyphs",
            concrete!(List<Vector>),
        );
    }

    fn check_text_outline_registration(
        identifier: ProtoNodeIdentifier,
        name: &str,
        scalar_output: Type,
    ) {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;

        let registered = registered_node(identifier.as_str()).expect("pinned source registration");
        assert_eq!(registered.metadata.display_name, name);
        assert_eq!(registered.metadata.category, "Text");
        assert!(registered.metadata.context_features.is_empty());
        assert_eq!(
            registered.signatures.into_iter().collect::<HashSet<_>>(),
            HashSet::from([
                NodeIOTypes::new(
                    concrete!(Context<'static>),
                    Type::Future(Box::new(scalar_output)),
                    vec![fn_type_fut!(Context<'static>, Item<String>)],
                ),
                NodeIOTypes::new(
                    concrete!(Context<'static>),
                    Type::Future(Box::new(concrete!(List<Vector>))),
                    vec![fn_type_fut!(Context<'static>, List<String>)],
                ),
            ]),
        );
        let [field] = registered.metadata.fields.as_slice() else {
            panic!("one pinned String port");
        };
        assert_eq!(field.name, "String");
        assert!(matches!(field.value_source, RegistryValueSource::None));
        assert!(matches!(
            field.widget_override,
            RegistryWidgetOverride::None
        ));
        let template = resolve_proto_node_type(identifier)
            .expect("native catalog template")
            .default_node_template();
        assert_eq!(
            template.inputs,
            [NodeInput::value(TaggedValue::String(String::new()), true)]
        );
        assert!(template.output_names.is_empty());
    }

    #[test]
    fn at_gra_node_141_1_joins_the_pinned_flatten_raster_contract() {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_graph_craft::document::NodeNetwork;
        use graphite_std::graphic::flatten_raster;

        let identifier = flatten_raster::IDENTIFIER;
        assert_eq!(
            identifier.as_str(),
            "graphic_nodes::graphic::FlattenRasterNode"
        );
        let registered = registered_node(identifier.as_str()).expect("pinned source registration");
        assert_eq!(registered.metadata.display_name, "Flatten Raster");
        assert_eq!(registered.metadata.category, "Raster");
        assert_eq!(registered.signatures.len(), 1);
        let signature = &registered.signatures[0];
        assert_eq!(
            signature,
            &NodeIOTypes::new(
                concrete!(Context<'static>),
                Type::Future(Box::new(concrete!(List<Raster<CPU>>))),
                vec![fn_type_fut!(Context<'static>, List<Graphic>)],
            )
        );
        let definition = resolve_proto_node_type(identifier).expect("native catalog template");
        let template = definition.default_node_template();
        assert_eq!(
            template.inputs,
            [NodeInput::type_default(list!(Graphic), true)]
        );
        let [port] = template.input_metadata.as_slice() else {
            panic!("one pinned content input");
        };
        assert_eq!(port.persistent_metadata.input_name, "Content");
        assert!(template.output_names.is_empty());
        let id = NodeId(1);
        let graph = NodeNetwork {
            nodes: [(id, template.into_parts().0)].into_iter().collect(),
            exports: vec![NodeInput::node(id, 0)],
            ..Default::default()
        };
        let bytes = serde_json::to_vec(&graph).expect("persisted source graph");
        let mut reopened: NodeNetwork =
            serde_json::from_slice(&bytes).expect("reopened source graph");
        let output = crate::evaluate::typecheck_detached_ranked_network(
            reopened.clone(),
            &[concrete!(Raster<CPU>)],
            "Expected the pinned CPU raster list.",
        )
        .expect("type-check the reopened source graph");
        assert_eq!(output.output.nested_type(), &list!(Raster<CPU>));
        reopened.nodes.get_mut(&id).expect("saved node").inputs[0] =
            NodeInput::value(TaggedValue::Integer(42), false);
        assert!(
            crate::evaluate::typecheck_detached_ranked_network(
                reopened,
                &[concrete!(Raster<CPU>)],
                "Expected the pinned CPU raster list."
            )
            .is_err()
        );
    }

    #[test]
    fn at_gra_node_142_1_joins_the_pinned_mask_contract() {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_graph_craft::document::NodeNetwork;
        use graphite_raster_nodes::std_nodes::mask;

        let identifier = mask::IDENTIFIER;
        assert_eq!(identifier.as_str(), "raster_nodes::std_nodes::MaskNode");
        let registered = registered_node(identifier.as_str()).expect("pinned source registration");
        assert_eq!(registered.metadata.display_name, "Mask");
        assert_eq!(registered.metadata.category, "Raster");
        assert_eq!(registered.signatures.len(), 2);
        assert_eq!(
            registered.signatures.into_iter().collect::<HashSet<_>>(),
            HashSet::from([
                NodeIOTypes::new(
                    concrete!(Context<'static>),
                    Type::Future(Box::new(concrete!(Item<Raster<CPU>>))),
                    vec![
                        fn_type_fut!(Context<'static>, Item<Raster<CPU>>),
                        fn_type_fut!(Context<'static>, Item<Raster<CPU>>),
                    ],
                ),
                NodeIOTypes::new(
                    concrete!(Context<'static>),
                    Type::Future(Box::new(concrete!(List<Raster<CPU>>))),
                    vec![
                        fn_type_fut!(Context<'static>, List<Raster<CPU>>),
                        fn_type_fut!(Context<'static>, List<Raster<CPU>>),
                    ],
                ),
            ])
        );
        let definition = resolve_proto_node_type(identifier).expect("native catalog template");
        let template = definition.default_node_template();
        assert_eq!(
            template.inputs,
            [
                NodeInput::type_default(item!(Raster<CPU>), true),
                NodeInput::type_default(item!(Raster<CPU>), true),
            ]
        );
        let [image, stencil] = template.input_metadata.as_slice() else {
            panic!("ordered image and stencil inputs");
        };
        assert_eq!(image.persistent_metadata.input_name, "Image");
        assert_eq!(stencil.persistent_metadata.input_name, "Stencil");
        assert!(template.output_names.is_empty());
        let id = NodeId(1);
        let graph = NodeNetwork {
            nodes: [(id, template.into_parts().0)].into_iter().collect(),
            exports: vec![NodeInput::node(id, 0)],
            ..Default::default()
        };
        let bytes = serde_json::to_vec(&graph).expect("saved source graph");
        let mut reopened: NodeNetwork =
            serde_json::from_slice(&bytes).expect("reopened source graph");
        let elements = [concrete!(Raster<CPU>)];
        for rank in [item!(Raster<CPU>), list!(Raster<CPU>)] {
            reopened.nodes.get_mut(&id).expect("saved node").inputs =
                vec![NodeInput::type_default(rank.clone(), true); 2];
            let output = crate::evaluate::typecheck_detached_ranked_network(
                reopened.clone(),
                &elements,
                "Expected the pinned CPU raster output.",
            )
            .expect("type-check the reopened source graph");
            assert_eq!(output.output.nested_type(), &rank);
        }
        reopened.nodes.get_mut(&id).expect("saved node").inputs[1] =
            NodeInput::value(TaggedValue::Integer(42), true);
        assert!(
            crate::evaluate::typecheck_detached_ranked_network(
                reopened,
                &elements,
                "Expected the pinned CPU raster output.",
            )
            .is_err()
        );
    }

    #[test]
    fn at_gra_node_280_1_joins_the_pinned_empty_custom_network() {
        let catalog = GraphiteNodeCatalog::load().expect("pinned catalog");
        let groups = catalog.search("Custom Node");
        let node = groups
            .iter()
            .flat_map(|group| &group.nodes)
            .find(|node| node.identifier == CUSTOM_NODE_IDENTIFIER)
            .expect("exact serialized identity");
        assert_eq!(node.category, "General");
        assert!(node.input_types.is_empty());
        let definition = custom_node_definition().expect("pinned Custom Node definition");
        let template = definition.default_node_template();
        assert!(template.inputs.is_empty());
        assert!(template.input_metadata.is_empty());
        assert!(template.output_names.is_empty());
        let NodeTemplateImplementation::Network(network) = template.implementation else {
            panic!("pinned Custom Node network");
        };
        assert!(network.nodes.is_empty());
        assert!(network.exports.is_empty());
        assert_eq!(network.reference.as_deref(), Some("Custom Node"));
    }

    #[test]
    fn at_gra_node_288_1_joins_pinned_split_vec2_and_ordered_exports() {
        let catalog = GraphiteNodeCatalog::load().expect("pinned catalog");
        let groups = catalog.search(SPLIT_VEC2_NODE_NAME);
        let entry = groups
            .iter()
            .flat_map(|group| &group.nodes)
            .find(|entry| entry.identifier == SPLIT_VEC2_NODE_IDENTIFIER)
            .expect("pinned network identity");
        assert_eq!(entry.category, "Math: Vec2");
        let template = split_vec2_node_definition()
            .expect("pinned Split Vec2")
            .default_node_template();
        assert_eq!(template.output_names, ["", "X", "Y"]);
        assert_eq!(
            template.inputs,
            [NodeInput::value(TaggedValue::DVec2(DVec2::ZERO), true)]
        );
        assert_eq!(template.input_metadata.len(), 1);
        assert_eq!(
            template.input_metadata[0].persistent_metadata.input_name,
            "Vec2"
        );
    }

    #[test]
    fn at_gra_node_281_1_resolves_the_pinned_merge_template_and_ports() {
        use graphite_graph_craft::document::{DocumentNodeMetadata, value::TaggedValue};
        use graphite_std::{ATTR_EDITOR_LAYER_PATH, graphic, memo};

        let catalog = GraphiteNodeCatalog::load().expect("pinned catalog");
        let groups = catalog.search("layer");
        let entry = groups
            .iter()
            .flat_map(|group| &group.nodes)
            .find(|node| node.identifier == MERGE_NODE_IDENTIFIER)
            .expect("canonical Merge entry");
        assert_eq!(entry.category, "General");
        assert_eq!(entry.input_types.len(), 2);
        assert_eq!(entry.name, MERGE_NODE_NAME);
        let definition = merge_node_definition().expect("pinned Merge definition");
        let template = definition.default_node_template();
        assert_eq!(
            template.inputs,
            vec![NodeInput::type_default(list!(Graphic), true); 2]
        );
        assert_eq!(template.output_names, ["Out"]);
        assert_eq!(
            template
                .input_metadata
                .iter()
                .map(|port| port.persistent_metadata.input_name.as_str())
                .collect::<Vec<_>>(),
            ["Base", "Content"]
        );
        assert_eq!(
            template.node_type_metadata,
            NodeTypePersistentMetadata::layer(graphite_glam::IVec2::ZERO)
        );
        let NodeTemplateImplementation::Network(network) = template.implementation else {
            panic!("exact Merge network")
        };
        assert_eq!(network.reference.as_deref(), Some(MERGE_NODE_NAME));
        assert_eq!(network.exports, [NodeInput::node(NodeId(5), 0)]);
        assert_eq!(network.nodes.len(), 6);
        for (index, identifier, inputs) in [
            (
                0,
                graphic::as_graphic::IDENTIFIER,
                vec![NodeInput::import(graphite_graph_craft::generic!(T), 0)],
            ),
            (
                1,
                graphic::into_group::IDENTIFIER,
                vec![NodeInput::import(graphite_graph_craft::generic!(T), 1)],
            ),
            (
                2,
                graphic::path_of_subgraph::IDENTIFIER,
                vec![NodeInput::Reflection(
                    DocumentNodeMetadata::DocumentNodePath,
                )],
            ),
            (
                3,
                graphic::write_attribute::IDENTIFIER,
                vec![
                    NodeInput::node(NodeId(1), 0),
                    NodeInput::value(TaggedValue::String(ATTR_EDITOR_LAYER_PATH.into()), false),
                    NodeInput::node(NodeId(2), 0),
                ],
            ),
            (
                4,
                memo::monitor::IDENTIFIER,
                vec![NodeInput::node(NodeId(3), 0)],
            ),
            (
                5,
                graphic::extend::IDENTIFIER,
                vec![NodeInput::node(NodeId(0), 0), NodeInput::node(NodeId(4), 0)],
            ),
        ] {
            let child = network
                .nodes
                .get(&NodeId(index))
                .expect("original internal node");
            assert_eq!(
                child.implementation,
                NodeTemplateImplementation::ProtoNode(identifier)
            );
            assert_eq!(child.inputs, inputs);
            assert_eq!(child.skip_deduplication, index == 4);
        }
    }

    #[test]
    fn at_gra_node_291_1_requires_the_pinned_path_monitor_and_document_reflection() {
        let source = path_node_definition().expect("pinned Path");
        let mut template = source.node_template.clone();
        assert_eq!(
            template
                .input_metadata
                .iter()
                .map(|port| port.persistent_metadata.input_name.as_str())
                .collect::<Vec<_>>(),
            ["Content", "Modification"],
        );
        assert!(pinned_path_template(&template));
        let alter_monitor = |template: &mut NodeTemplate, remove| {
            let NodeTemplateImplementation::Network(network) = &mut template.implementation else {
                panic!("Path is a network");
            };
            if remove {
                network.nodes.remove(&NodeId(0)).expect("source Monitor");
            } else {
                network
                    .nodes
                    .get_mut(&NodeId(0))
                    .expect("source Monitor")
                    .skip_deduplication = false;
            }
        };
        alter_monitor(&mut template, false);
        assert!(!pinned_path_template(&template));
        let mut template = source.node_template.clone();
        alter_monitor(&mut template, true);
        assert!(!pinned_path_template(&template));

        let mut template = source.node_template.clone();
        let NodeTemplateImplementation::Network(network) = &mut template.implementation else {
            panic!("Path is a network");
        };
        let path_modify = network
            .nodes
            .get_mut(&NodeId(1))
            .expect("source Path Modify");
        path_modify
            .inputs
            .pop()
            .expect("reflected document node path");
        assert!(!pinned_path_template(&template));
    }

    #[test]
    fn at_gra_node_282_1_resolves_the_pinned_artboard_ports_and_widgets() {
        use graphite_graph_craft::document::DocumentNodeMetadata;

        let catalog = GraphiteNodeCatalog::load().expect("pinned catalog");
        let groups = catalog.search("Artboard");
        let entry = groups
            .iter()
            .flat_map(|group| &group.nodes)
            .find(|node| node.identifier == ARTBOARD_NODE_IDENTIFIER)
            .expect("canonical Artboard entry");
        assert_eq!(entry.name, ARTBOARD_NODE_NAME);
        assert_eq!(entry.category, "General");
        let template = artboard_node_definition()
            .expect("pinned Artboard")
            .default_node_template();
        let [base, content, location, dimensions, background, clip] =
            template.input_metadata.as_slice()
        else {
            panic!("six ordered Artboard properties")
        };
        for (port, name, widget) in [
            (base, "Base", None),
            (content, "Content", Some("hidden")),
            (location, "Location", Some("vec2")),
            (dimensions, "Dimensions", Some("vec2")),
            (background, "Background", Some("artboard_background")),
            (clip, "Clip", None),
        ] {
            let metadata = &port.persistent_metadata;
            assert_eq!(metadata.input_name, name);
            assert_eq!(metadata.widget_override.as_deref(), widget);
        }
        for (port, x, y) in [(location, "X", "Y"), (dimensions, "W", "H")] {
            let data = &port.persistent_metadata.input_data;
            for (key, value) in [
                ("x", serde_json::json!(x)),
                ("y", serde_json::json!(y)),
                ("unit", serde_json::json!(" px")),
                ("is_integer", serde_json::json!(true)),
            ] {
                assert_eq!(data.get(key), Some(&value));
            }
        }
        let NodeTemplateImplementation::Network(network) = template.implementation else {
            panic!("exact Artboard network")
        };
        for (index, identifier) in [
            (0, "graphic_nodes::artboard::CreateArtboardNode"),
            (1, "graphic_nodes::graphic::PathOfSubgraphNode"),
            (2, "graphic_nodes::graphic::WriteAttributeNode"),
            (3, "graphene_core::memo::MonitorNode"),
            (4, "graphic_nodes::graphic::ExtendNode"),
        ] {
            let child = network
                .nodes
                .get(&NodeId(index))
                .expect("original internal node");
            assert!(
                matches!(&child.implementation, NodeTemplateImplementation::ProtoNode(actual) if actual.as_str() == identifier)
            );
            assert_eq!(child.skip_deduplication, index == 3);
        }
        let reflection = network.nodes.get(&NodeId(1)).expect("layer provenance");
        assert_eq!(
            reflection.inputs,
            [NodeInput::Reflection(
                DocumentNodeMetadata::DocumentNodePath
            )]
        );
        let create = network
            .nodes
            .get(&NodeId(0))
            .expect("source Create Artboard");
        assert_eq!(create.inputs.len(), 5);
        assert!(create.inputs.iter().zip(1..=5).all(|(input, index)|
            matches!(input, NodeInput::Import { import_index, .. } if *import_index == index)));
    }

    #[test]
    fn at_gra_graph_001_1_catalog_keeps_all_source_visible_entries_and_categories() {
        let catalog = GraphiteNodeCatalog::load().expect("pinned node catalog");
        let actual = catalog.search("");
        let original = collect_node_types();
        assert!(!actual.is_empty());
        assert!(actual.iter().all(|category| !category.name.is_empty()));
        assert!(actual.windows(2).all(|pair| {
            let [first, second] = pair else {
                return false;
            };
            (catalog_priority(first.name), first.name)
                <= (catalog_priority(second.name), second.name)
        }));
        assert_eq!(
            actual
                .iter()
                .map(|category| category.nodes.len())
                .sum::<usize>(),
            original.len()
        );
        for group in actual {
            assert_eq!(
                group.nodes,
                original
                    .iter()
                    .filter(|node| node.category == group.name)
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn at_gra_graph_002_003_004_1_catalog_search_combines_source_text_types_and_layer_alias() {
        let catalog = GraphiteNodeCatalog::load().expect("pinned node catalog");
        let arithmetic = catalog.search("mAtH: ArItHmEtIc");
        assert!(arithmetic.iter().any(|group| {
            group.name == "Math: Arithmetic" && group.nodes.iter().any(|node| node.name == "Add")
        }));
        let limited = catalog.search("TYPE: Number math subtract");
        assert!(limited.iter().flat_map(|group| &group.nodes).any(|node| {
            node.name == "Subtract" && node.input_types.iter().any(|constraint| {
                            matches!(constraint, InputTypeConstraint::Limited(types) if types.contains("Number"))
            })
        }));
        let unconstrained = catalog.search("type: application-defined-unknown-type");
        assert!(!unconstrained.is_empty());
        assert!(
            unconstrained
                .iter()
                .flat_map(|group| &group.nodes)
                .all(|node| { node.input_types.contains(&InputTypeConstraint::All) })
        );
        let merge = catalog
            .entries
            .iter()
            .find(|node| node.name == "Merge")
            .expect("source Merge");
        let alias = catalog.search("lAyEr");
        assert!(
            alias
                .iter()
                .flat_map(|group| &group.nodes)
                .any(|node| node.identifier == merge.identifier)
        );
        assert!(
            catalog
                .search("zqx nowhere in the source catalog")
                .is_empty()
        );
    }

    fn item_signature<T: 'static>() -> NodeIOTypes {
        NodeIOTypes::new(
            concrete!(Context<'static>),
            Type::Future(Box::new(concrete!(Item<T>))),
            vec![fn_type_fut!(Context<'static>, Item<T>)],
        )
    }

    fn list_signature<T: 'static>() -> NodeIOTypes {
        NodeIOTypes::new(
            concrete!(Context<'static>),
            Type::Future(Box::new(concrete!(List<T>))),
            vec![fn_type_fut!(Context<'static>, List<T>)],
        )
    }

    fn binary_signature(left: Type, right: Type, output: Type) -> NodeIOTypes {
        ranked_signature([left, right], output)
    }

    #[test]
    fn at_gra_node_262_1_resolves_the_pinned_ellipse_ports_and_constructors() {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_std::{Vector, vector_nodes::generator_nodes::ellipse};

        let identifier = ellipse::IDENTIFIER;
        assert_eq!(
            identifier.as_str(),
            "vector_nodes::generator_nodes::EllipseNode"
        );
        let source = registered_node(identifier.as_str()).expect("source Ellipse registry");
        assert_eq!(source.metadata.display_name, "Ellipse");
        assert_eq!(source.metadata.category, "Vector: Shape");
        assert!(source.metadata.context_features.is_empty());
        assert!(source.metadata.properties.is_none());
        let [_, horizontal, vertical] = source.metadata.fields.as_slice() else {
            panic!("ordered unit primary and both source radii");
        };
        for (field, name, value) in [(horizontal, "Radius X", "50"), (vertical, "Radius Y", "25")] {
            assert_eq!(field.name, name);
            assert_eq!(field.unit, Some(" px"));
            assert!(
                matches!(field.value_source, RegistryValueSource::Default(actual) if actual == value)
            );
            assert!(matches!(
                field.widget_override,
                RegistryWidgetOverride::None
            ));
        }
        assert_eq!(source.signatures.len(), 2);
        assert_eq!(
            source.signatures.into_iter().collect::<HashSet<_>>(),
            HashSet::from([
                ranked_signature(
                    [concrete!(()), item!(f64), item!(f64)],
                    concrete!(Item<Vector>),
                ),
                ranked_signature(
                    [concrete!(()), list!(f64), list!(f64)],
                    concrete!(List<Vector>),
                ),
            ]),
        );
        let definition = resolve_proto_node_type(identifier).expect("source Ellipse definition");
        let template = definition.default_node_template();
        for (index, value) in [
            (ellipse::RadiusXInput::INDEX, 50.),
            (ellipse::RadiusYInput::INDEX, 25.),
        ] {
            assert_eq!(
                template.inputs.get(index),
                Some(&NodeInput::value(TaggedValue::Number(value), false)),
            );
        }
    }

    fn ranked_signature(inputs: impl IntoIterator<Item = Type>, output: Type) -> NodeIOTypes {
        let input = |value| {
            Type::Fn(
                Box::new(concrete!(Context<'static>)),
                Box::new(Type::Future(Box::new(value))),
            )
        };
        NodeIOTypes::new(
            concrete!(Context<'static>),
            Type::Future(Box::new(output)),
            inputs.into_iter().map(input).collect(),
        )
    }

    #[test]
    fn at_gra_node_079_080_083_1_resolves_power_log_and_modulo_profiles() {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_graph_craft::document::{NodeInput, value::TaggedValue};
        use graphite_math_nodes::{exponent, logarithm, modulo};

        fn signatures<Left: 'static, Right: 'static, Output: 'static>(
            always_positive: bool,
        ) -> [NodeIOTypes; 2] {
            [
                ranked_signature(
                    [item!(Left), item!(Right)]
                        .into_iter()
                        .chain(always_positive.then(|| item!(bool))),
                    concrete!(Item<Output>),
                ),
                ranked_signature(
                    [list!(Left), list!(Right)]
                        .into_iter()
                        .chain(always_positive.then(|| list!(bool))),
                    concrete!(List<Output>),
                ),
            ]
        }

        for (identifier, label, names) in [
            (exponent::IDENTIFIER, "Exponent", ["Base", "Power"]),
            (logarithm::IDENTIFIER, "Logarithm", ["Value", "Base"]),
            (modulo::IDENTIFIER, "Modulo", ["Numerator", "Modulus"]),
        ] {
            assert_eq!(identifier.as_str(), format!("math_nodes::{label}Node"));
            let registered =
                registered_node(identifier.as_str()).expect("pinned arithmetic operation");
            assert_eq!(registered.metadata.display_name, label);
            assert_eq!(registered.metadata.category, "Math: Arithmetic");
            assert!(registered.metadata.context_features.is_empty());
            assert_eq!(registered.metadata.properties, None);
            let has_flag = identifier == modulo::IDENTIFIER;
            let fields = &registered.metadata.fields;
            assert_eq!(fields.len(), if has_flag { 3 } else { 2 });
            let [left, right, ..] = fields.as_slice() else {
                panic!("ordered arithmetic inputs")
            };
            assert!(
                fields
                    .iter()
                    .all(|field| matches!(field.widget_override, RegistryWidgetOverride::None))
            );
            let mut expected_inputs = vec![
                NodeInput::value(TaggedValue::Numbers(Vec::new()), true),
                NodeInput::value(TaggedValue::Number(2.), false),
            ];
            let [left_name, right_name] = names;
            assert_eq!(left.name, left_name);
            assert_eq!(left.default_type, Some(list!(f64)));
            assert!(matches!(left.value_source, RegistryValueSource::None));
            assert_eq!(right.name, right_name);
            assert_eq!(right.default_type, Some(concrete!(f64)));
            assert!(matches!(
                right.value_source,
                RegistryValueSource::Default("2.")
            ));
            if has_flag {
                let flag = fields
                    .get(modulo::AlwaysPositiveInput::INDEX)
                    .expect("Always Positive port");
                assert_eq!(flag.name, "Always Positive");
                assert_eq!(flag.default_type, Some(concrete!(bool)));
                assert!(matches!(
                    flag.value_source,
                    RegistryValueSource::Default("true")
                ));
                expected_inputs.push(NodeInput::value(TaggedValue::Bool(true), false));
            }
            let definition =
                resolve_proto_node_type(identifier.clone()).expect("exact pinned node template");
            let template = definition.default_node_template();
            assert_eq!(
                template.implementation,
                NodeTemplateImplementation::ProtoNode(identifier.clone())
            );
            assert_eq!(template.inputs, expected_inputs);

            let mut expected = HashSet::new();
            expected.extend(signatures::<f64, f64, f64>(has_flag));
            expected.extend(signatures::<f64, DVec2, DVec2>(has_flag));
            expected.extend(signatures::<DVec2, f64, DVec2>(has_flag));
            expected.extend(signatures::<DVec2, DVec2, DVec2>(has_flag));
            if identifier != logarithm::IDENTIFIER {
                expected.extend(signatures::<i64, i64, i64>(has_flag));
            }
            assert_eq!(registered.signatures.len(), expected.len());
            assert_eq!(
                registered.signatures.into_iter().collect::<HashSet<_>>(),
                expected
            );
            assert!(matches!(
                registered_node(label),
                Err(RegistryError::MissingSourceNode)
            ));
        }
    }

    #[test]
    fn at_gra_vec2_components_resolve_pinned_position_and_axis_contracts() {
        use graphite_glam::DAffine2;
        use graphite_math_nodes::{angle_to, combine_vec_2};
        use graphite_std::extract_xy::{XY, extract_xy};

        let angle = registered_node(angle_to::IDENTIFIER.as_str()).expect("pinned Angle To");
        assert_eq!(angle.metadata.display_name, "Angle To");
        assert_eq!(
            angle
                .metadata
                .fields
                .iter()
                .map(|field| field.name)
                .collect::<Vec<_>>(),
            ["Position From", "Position To", "Radians"]
        );
        let mut signatures = HashSet::new();
        for (positions, radians, result) in [
            (
                [item!(DVec2), item!(DAffine2)],
                item!(bool),
                concrete!(Item<f64>),
            ),
            (
                [list!(DVec2), list!(DAffine2)],
                list!(bool),
                concrete!(List<f64>),
            ),
        ] {
            for from in &positions {
                for to in &positions {
                    signatures.insert(ranked_signature(
                        [from.clone(), to.clone(), radians.clone()],
                        result.clone(),
                    ));
                }
            }
        }
        assert_eq!(angle.signatures.len(), 8);
        assert_eq!(
            angle.signatures.into_iter().collect::<HashSet<_>>(),
            signatures
        );

        let combine =
            registered_node(combine_vec_2::IDENTIFIER.as_str()).expect("pinned Combine Vec2");
        assert_eq!(combine.metadata.display_name, "Combine Vec2");
        assert_eq!(
            combine
                .metadata
                .fields
                .iter()
                .map(|field| field.name)
                .collect::<Vec<_>>(),
            ["Primary", "X", "Y"]
        );
        assert_eq!(
            combine.signatures.into_iter().collect::<HashSet<_>>(),
            HashSet::from([
                ranked_signature(
                    [concrete!(()), item!(f64), item!(f64)],
                    concrete!(Item<DVec2>)
                ),
                ranked_signature(
                    [concrete!(()), list!(f64), list!(f64)],
                    concrete!(List<DVec2>)
                ),
            ])
        );

        let extract = registered_node(extract_xy::IDENTIFIER.as_str()).expect("pinned Extract XY");
        assert_eq!(extract.metadata.display_name, "Extract XY");
        assert_eq!(
            extract
                .metadata
                .fields
                .iter()
                .map(|field| field.name)
                .collect::<Vec<_>>(),
            ["Vector", "Axis"]
        );
        assert_eq!(
            extract.signatures.into_iter().collect::<HashSet<_>>(),
            HashSet::from([
                ranked_signature([item!(DVec2), item!(XY)], concrete!(Item<f64>)),
                ranked_signature([list!(DVec2), list!(XY)], concrete!(List<f64>)),
            ])
        );
    }

    #[test]
    fn at_gra_vec2_math_resolves_exact_source_ports_and_constructor_ranks() {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_graph_craft::document::{NodeInput, value::TaggedValue};
        use graphite_math_nodes::{cross_product, distance, dot_product, magnitude, normalize};

        for (identifier, label, ports, second, boolean, vector_output) in [
            (
                cross_product::IDENTIFIER,
                "Cross Product",
                &["Value", "Other Value"][..],
                Some(DVec2::X),
                false,
                false,
            ),
            (
                distance::IDENTIFIER,
                "Distance",
                &["Position From", "Position To"][..],
                Some(DVec2::ZERO),
                false,
                false,
            ),
            (
                dot_product::IDENTIFIER,
                "Dot Product",
                &["Value", "Other Value", "Normalize"][..],
                Some(DVec2::X),
                true,
                false,
            ),
            (
                magnitude::IDENTIFIER,
                "Magnitude",
                &["Vec 2"][..],
                None,
                false,
                false,
            ),
            (
                normalize::IDENTIFIER,
                "Normalize",
                &["Vec 2"][..],
                None,
                false,
                true,
            ),
        ] {
            let source = registered_node(identifier.as_str()).expect("pinned vector operation");
            assert_eq!(source.metadata.display_name, label);
            assert_eq!(source.metadata.category, "Math: Vec2");
            assert_eq!(source.metadata.properties, None);
            assert!(source.metadata.context_features.is_empty());
            assert_eq!(
                source
                    .metadata
                    .fields
                    .iter()
                    .map(|field| field.name)
                    .collect::<Vec<_>>(),
                ports
            );
            assert!(
                source
                    .metadata
                    .fields
                    .iter()
                    .all(|field| matches!(field.widget_override, RegistryWidgetOverride::None))
            );

            let template = resolve_proto_node_type(identifier.clone())
                .expect("pinned template")
                .default_node_template();
            assert_eq!(
                template.implementation,
                NodeTemplateImplementation::ProtoNode(identifier)
            );
            let mut default_inputs = vec![NodeInput::value(TaggedValue::DVec2(DVec2::ZERO), true)];
            if let Some(second) = second {
                default_inputs.push(NodeInput::value(TaggedValue::DVec2(second), false));
            }
            if boolean {
                default_inputs.push(NodeInput::value(TaggedValue::Bool(false), false));
            }
            assert_eq!(template.inputs, default_inputs, "{label}");

            let vector_ports = ports.len() - usize::from(boolean);
            let inputs = |vector, boolean_type| {
                std::iter::repeat_n(vector, vector_ports).chain(boolean.then_some(boolean_type))
            };
            let (item_output, list_output) = if vector_output {
                (concrete!(Item<DVec2>), concrete!(List<DVec2>))
            } else {
                (concrete!(Item<f64>), concrete!(List<f64>))
            };
            let signatures = HashSet::from([
                ranked_signature(inputs(item!(DVec2), item!(bool)), item_output),
                ranked_signature(inputs(list!(DVec2), list!(bool)), list_output),
            ]);
            assert_eq!(source.signatures.len(), signatures.len(), "{label}");
            assert_eq!(
                source.signatures.into_iter().collect::<HashSet<_>>(),
                signatures,
                "{label}"
            );
        }
    }

    #[test]
    fn at_gra_node_131_1_resolves_pinned_angle_between_ports_and_ranks() {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_graph_craft::document::{NodeInput, value::TaggedValue};
        use graphite_math_nodes::angle_between;

        let identifier = angle_between::IDENTIFIER;
        assert_eq!(identifier.as_str(), "math_nodes::AngleBetweenNode");
        let registered = registered_node(identifier.as_str()).expect("pinned Angle Between");
        assert_eq!(registered.metadata.display_name, "Angle Between");
        assert_eq!(registered.metadata.category, "Math: Vec2");
        assert_eq!(registered.metadata.properties, None);
        assert!(registered.metadata.context_features.is_empty());
        let [from, to, radians] = registered.metadata.fields.as_slice() else {
            panic!("three ordered source ports");
        };
        assert_eq!(
            [from.name, to.name, radians.name],
            ["Direction From", "Direction To", "Radians"]
        );
        for field in [from, to, radians] {
            assert!(matches!(
                field.widget_override,
                RegistryWidgetOverride::None
            ));
        }
        let template = resolve_proto_node_type(identifier.clone())
            .expect("pinned template")
            .default_node_template();
        assert_eq!(
            template.implementation,
            NodeTemplateImplementation::ProtoNode(identifier)
        );
        assert_eq!(
            template.inputs,
            [
                NodeInput::value(TaggedValue::DVec2(DVec2::ZERO), true),
                NodeInput::value(TaggedValue::DVec2(DVec2::X), false),
                NodeInput::value(TaggedValue::Bool(false), false),
            ]
        );
        assert_eq!(
            registered.signatures.into_iter().collect::<HashSet<_>>(),
            HashSet::from([
                ranked_signature(
                    [item!(DVec2), item!(DVec2), item!(bool)],
                    concrete!(Item<f64>)
                ),
                ranked_signature(
                    [list!(DVec2), list!(DVec2), list!(bool)],
                    concrete!(List<f64>)
                ),
            ])
        );
        assert!(matches!(
            registered_node("Angle Between"),
            Err(RegistryError::MissingSourceNode)
        ));
    }

    #[test]
    fn at_gra_node_125_to_130_1_resolves_trigonometric_ports_and_overloads() {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_graph_craft::document::{NodeInput, value::TaggedValue};
        use graphite_math_nodes::{
            cosine, cosine_inverse, sine, sine_inverse, tangent, tangent_inverse,
        };

        for (identifier, canonical_name, label, first_port, bounded) in [
            (
                cosine::IDENTIFIER,
                "math_nodes::CosineNode",
                "Cosine",
                "Theta",
                false,
            ),
            (
                cosine_inverse::IDENTIFIER,
                "math_nodes::CosineInverseNode",
                "Cosine Inverse",
                "Value",
                true,
            ),
            (
                sine::IDENTIFIER,
                "math_nodes::SineNode",
                "Sine",
                "Theta",
                false,
            ),
            (
                sine_inverse::IDENTIFIER,
                "math_nodes::SineInverseNode",
                "Sine Inverse",
                "Value",
                true,
            ),
            (
                tangent::IDENTIFIER,
                "math_nodes::TangentNode",
                "Tangent",
                "Theta",
                false,
            ),
            (
                tangent_inverse::IDENTIFIER,
                "math_nodes::TangentInverseNode",
                "Tangent Inverse",
                "Value",
                false,
            ),
        ] {
            assert_eq!(identifier.as_str(), canonical_name);
            let registered =
                registered_node(identifier.as_str()).expect("pinned trigonometric node");
            assert_eq!(registered.metadata.display_name, label);
            assert_eq!(registered.metadata.category, "Math: Trig");
            assert_eq!(registered.metadata.properties, None);
            assert!(registered.metadata.context_features.is_empty());
            let [value, radians] = registered.metadata.fields.as_slice() else {
                panic!("two ordered input ports for {label}");
            };
            assert_eq!(value.name, first_port);
            assert_eq!(
                value.default_type,
                Some(if bounded { item!(f64) } else { list!(f64) })
            );
            assert_eq!(value.number_hard_min, bounded.then_some(-1.));
            assert_eq!(value.number_hard_max, bounded.then_some(1.));
            assert_eq!(radians.name, "Radians");
            assert_eq!(radians.default_type, Some(item!(bool)));
            for field in [value, radians] {
                assert!(matches!(field.value_source, RegistryValueSource::None));
                assert!(matches!(
                    field.widget_override,
                    RegistryWidgetOverride::None
                ));
            }
            let definition =
                resolve_proto_node_type(identifier.clone()).expect("pinned definition");
            let template = definition.default_node_template();
            assert_eq!(
                template.implementation,
                NodeTemplateImplementation::ProtoNode(identifier.clone())
            );
            assert_eq!(
                template.inputs,
                vec![
                    NodeInput::value(
                        if bounded {
                            TaggedValue::Number(0.)
                        } else {
                            TaggedValue::Numbers(Vec::new())
                        },
                        true
                    ),
                    NodeInput::value(TaggedValue::Bool(false), false),
                ]
            );

            let mut signatures = HashSet::from([
                binary_signature(item!(f64), item!(bool), concrete!(Item<f64>)),
                binary_signature(list!(f64), list!(bool), concrete!(List<f64>)),
            ]);
            if !bounded {
                let (item_output, list_output) = if identifier == tangent_inverse::IDENTIFIER {
                    (concrete!(Item<f64>), concrete!(List<f64>))
                } else {
                    (concrete!(Item<DVec2>), concrete!(List<DVec2>))
                };
                signatures.extend([
                    binary_signature(item!(DVec2), item!(bool), item_output),
                    binary_signature(list!(DVec2), list!(bool), list_output),
                ]);
            }
            assert_eq!(registered.signatures.len(), signatures.len(), "{label}");
            assert_eq!(
                registered.signatures.into_iter().collect::<HashSet<_>>(),
                signatures,
                "{label}"
            );
            assert!(matches!(
                registered_node(label),
                Err(RegistryError::MissingSourceNode)
            ));
        }
    }

    #[test]
    fn at_gra_node_101_103_113_1_rounding_keeps_exact_source_ports_and_signatures() {
        for (id, input_owner, input_index, name, expected_id) in [
            (
                ceiling::IDENTIFIER,
                ceiling::ValueInput::NODE_IDENTIFIER,
                ceiling::ValueInput::INDEX,
                "Ceiling",
                "math_nodes::CeilingNode",
            ),
            (
                floor::IDENTIFIER,
                floor::ValueInput::NODE_IDENTIFIER,
                floor::ValueInput::INDEX,
                "Floor",
                "math_nodes::FloorNode",
            ),
            (
                round::IDENTIFIER,
                round::ValueInput::NODE_IDENTIFIER,
                round::ValueInput::INDEX,
                "Round",
                "math_nodes::RoundNode",
            ),
        ] {
            assert_eq!(id.as_str(), expected_id);
            assert_eq!(input_owner, id);
            assert_eq!(input_index, 0);
            assert_unary_numeric_schema(expected_id, name, []);
        }
    }

    fn assert_unary_numeric_schema(
        identifier: &str,
        name: &str,
        extra_signatures: impl IntoIterator<Item = NodeIOTypes>,
    ) {
        let registered = registered_node(identifier).expect("pinned numeric node");
        assert_eq!(registered.metadata.display_name, name);
        assert_eq!(registered.metadata.category, "Math: Numeric");
        assert_eq!(registered.metadata.properties, None);
        assert!(registered.metadata.context_features.is_empty());
        let [input] = registered.metadata.fields.as_slice() else {
            panic!("expected the original Value port");
        };
        assert_eq!(input.name, "Value");
        assert_eq!(input.default_type, Some(list!(f64)));
        assert!(matches!(input.value_source, RegistryValueSource::None));
        assert!(matches!(
            input.widget_override,
            RegistryWidgetOverride::None
        ));
        assert!(!input.hidden && !input.exposed);
        let mut expected = HashSet::from([
            item_signature::<f64>(),
            item_signature::<DVec2>(),
            list_signature::<f64>(),
            list_signature::<DVec2>(),
        ]);
        expected.extend(extra_signatures);
        assert_eq!(registered.signatures.len(), expected.len());
        assert_eq!(
            registered.signatures.into_iter().collect::<HashSet<_>>(),
            expected
        );
    }

    #[test]
    fn at_gra_node_001_1_animation_time_requires_the_animation_context() {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_std::animation::animation_time;
        let identifier = animation_time::IDENTIFIER;
        assert_eq!(
            identifier.as_str(),
            "graphene_core::animation::AnimationTimeNode"
        );
        let entry = registered_node(identifier.as_str()).expect("Animation Time");
        assert_eq!(entry.metadata.display_name, "Animation Time");
        assert_eq!(entry.metadata.category, "Animation");
        let [primary, rate] = entry.metadata.fields.as_slice() else {
            panic!("primary and rate")
        };
        assert!(primary.hidden && !rate.hidden && !rate.exposed);
        assert_eq!(rate.name, "Rate");
        assert_eq!(animation_time::RateInput::INDEX, 1);
        assert_eq!(entry.signatures.len(), 2);
        assert_eq!(
            entry.signatures.into_iter().collect::<HashSet<_>>(),
            HashSet::from([
                ranked_signature([concrete!(()), item!(f64)], concrete!(Item<f64>)),
                ranked_signature([concrete!(()), list!(f64)], concrete!(List<f64>)),
            ])
        );
        let template = resolve_proto_node_type(identifier).expect("template");
        assert_eq!(
            template.node_template.inputs,
            vec![
                NodeInput::value(TaggedValue::None, false),
                NodeInput::value(TaggedValue::Number(1.), false)
            ]
        );
    }

    #[test]
    fn at_gra_node_206_207_208_1_numeric_assertions_have_distinct_signed_and_decimal_profiles() {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_math_nodes::{as_integer, as_number};

        for (identifier, source, name, index, default, value, signatures) in [
            (
                as_number::IDENTIFIER,
                "math_nodes::AsNumberNode",
                "As Number",
                as_number::ValueInput::INDEX,
                item!(f64),
                TaggedValue::Number(0.),
                [item_signature::<f64>(), list_signature::<f64>()],
            ),
            (
                as_integer::IDENTIFIER,
                "math_nodes::AsIntegerNode",
                "As Integer",
                as_integer::ValueInput::INDEX,
                item!(i64),
                TaggedValue::Integer(0),
                [item_signature::<i64>(), list_signature::<i64>()],
            ),
        ] {
            assert_eq!(identifier.as_str(), source);
            assert_eq!(index, 0);
            let entry = registered_node(source).expect("numeric assertion");
            assert_eq!(entry.metadata.display_name, name);
            assert_eq!(entry.metadata.category, "Type Assertion");
            assert_eq!(entry.metadata.properties, None);
            assert!(entry.metadata.context_features.is_empty());
            let [field] = entry.metadata.fields.as_slice() else {
                panic!("one Value port")
            };
            assert_eq!(field.name, "Value");
            assert_eq!(field.default_type, Some(default));
            assert!(!field.exposed && !field.hidden);
            assert!(matches!(field.value_source, RegistryValueSource::None));
            assert!(matches!(
                field.widget_override,
                RegistryWidgetOverride::None
            ));
            assert_eq!(entry.signatures.len(), signatures.len());
            assert_eq!(
                entry.signatures.into_iter().collect::<HashSet<_>>(),
                HashSet::from(signatures)
            );
            let template = resolve_proto_node_type(identifier).expect("pinned template");
            assert_eq!(
                template.node_template.inputs,
                vec![NodeInput::value(value, true)]
            );
        }
        for legacy in [
            "math_nodes::AsF64Node",
            "math_nodes::AsU32Node",
            "math_nodes::AsU64Node",
        ] {
            assert!(matches!(
                registered_node(legacy),
                Err(RegistryError::MissingSourceNode)
            ));
        }
    }

    #[test]
    fn at_gra_node_099_1_absolute_value_registers_exactly_six_source_signatures() {
        let identifier = absolute_value::IDENTIFIER;
        assert_eq!(identifier.as_str(), "math_nodes::AbsoluteValueNode");
        assert_eq!(absolute_value::ValueInput::NODE_IDENTIFIER, identifier);
        assert_eq!(absolute_value::ValueInput::INDEX, 0);
        assert_unary_numeric_schema(
            identifier.as_str(),
            "Absolute Value",
            [item_signature::<i64>(), list_signature::<i64>()],
        );
    }

    #[test]
    fn at_gra_node_114_1_sign_registers_exactly_four_source_signatures() {
        let identifier = sign::IDENTIFIER;
        assert_eq!(identifier.as_str(), "math_nodes::SignNode");
        assert_eq!(sign::ValueInput::NODE_IDENTIFIER, identifier);
        assert_eq!(sign::ValueInput::INDEX, 0);
        assert_unary_numeric_schema(identifier.as_str(), "Sign", []);
    }

    #[test]
    fn at_gra_node_078_1_divide_exposes_exact_source_ports_and_ten_signatures() {
        let identifier = divide::IDENTIFIER;
        assert_eq!(identifier.as_str(), "math_nodes::DivideNode");
        assert_eq!(divide::NumeratorInput::NODE_IDENTIFIER, identifier);
        assert_eq!(divide::NumeratorInput::INDEX, 0);
        assert_eq!(divide::DenominatorInput::NODE_IDENTIFIER, identifier);
        assert_eq!(divide::DenominatorInput::INDEX, 1);
        let registered = registered_node(identifier.as_str()).expect("native Divide entry");
        assert_eq!(registered.metadata.display_name, "Divide");
        assert_eq!(registered.metadata.category, "Math: Arithmetic");
        assert_eq!(registered.metadata.properties, None);
        assert!(registered.metadata.context_features.is_empty());
        let [numerator, denominator] = registered.metadata.fields.as_slice() else {
            panic!("expected the two source Divide ports");
        };
        assert_eq!(numerator.name, "Numerator");
        assert_eq!(numerator.default_type, Some(list!(f64)));
        assert!(matches!(numerator.value_source, RegistryValueSource::None));
        assert_eq!(denominator.name, "Denominator");
        assert_eq!(denominator.default_type, Some(concrete!(f64)));
        assert!(matches!(
            denominator.value_source,
            RegistryValueSource::Default("1.")
        ));
        assert!(matches!(
            numerator.widget_override,
            RegistryWidgetOverride::None
        ));
        assert!(matches!(
            denominator.widget_override,
            RegistryWidgetOverride::None
        ));
        let expected = HashSet::from([
            binary_signature(item!(f64), item!(f64), concrete!(Item<f64>)),
            binary_signature(item!(i64), item!(i64), concrete!(Item<i64>)),
            binary_signature(item!(DVec2), item!(DVec2), concrete!(Item<DVec2>)),
            binary_signature(item!(DVec2), item!(f64), concrete!(Item<DVec2>)),
            binary_signature(item!(f64), item!(DVec2), concrete!(Item<DVec2>)),
            binary_signature(list!(f64), list!(f64), concrete!(List<f64>)),
            binary_signature(list!(i64), list!(i64), concrete!(List<i64>)),
            binary_signature(list!(DVec2), list!(DVec2), concrete!(List<DVec2>)),
            binary_signature(list!(DVec2), list!(f64), concrete!(List<DVec2>)),
            binary_signature(list!(f64), list!(DVec2), concrete!(List<DVec2>)),
        ]);
        assert_eq!(registered.signatures.len(), expected.len());
        assert_eq!(
            registered.signatures.into_iter().collect::<HashSet<_>>(),
            expected
        );
    }

    #[test]
    fn at_gra_node_085_1_reciprocal_has_the_exact_source_port_and_four_signatures() {
        let identifier = reciprocal::IDENTIFIER;
        assert_eq!(identifier.as_str(), "math_nodes::ReciprocalNode");
        assert_eq!(reciprocal::ValueInput::NODE_IDENTIFIER, identifier);
        assert_eq!(reciprocal::ValueInput::INDEX, 0);
        let registered = registered_node(identifier.as_str()).expect("native Reciprocal entry");
        assert_eq!(registered.metadata.display_name, "Reciprocal");
        assert_eq!(registered.metadata.category, "Math: Arithmetic");
        assert_eq!(registered.metadata.properties, None);
        assert!(registered.metadata.context_features.is_empty());
        assert_eq!(registered.metadata.fields.len(), 1);
        let input = registered.metadata.fields.first().expect("the Value port");
        assert_eq!(input.name, "Value");
        assert_eq!(input.default_type, Some(list!(f64)));
        assert!(matches!(input.value_source, RegistryValueSource::None));
        assert!(matches!(
            input.widget_override,
            RegistryWidgetOverride::None
        ));
        let expected = HashSet::from([
            item_signature::<f64>(),
            item_signature::<DVec2>(),
            list_signature::<f64>(),
            list_signature::<DVec2>(),
        ]);
        assert_eq!(registered.signatures.len(), expected.len());
        assert_eq!(
            registered.signatures.into_iter().collect::<HashSet<_>>(),
            expected
        );
    }

    #[test]
    fn at_gra_node_086_1_root_has_exact_native_defaults_and_signatures() {
        let identifier = root::IDENTIFIER;
        assert_eq!(identifier.as_str(), "math_nodes::RootNode");
        assert_eq!(root::RadicandInput::NODE_IDENTIFIER, identifier);
        assert_eq!(root::RadicandInput::INDEX, 0);
        assert_eq!(root::DegreeInput::NODE_IDENTIFIER, identifier);
        assert_eq!(root::DegreeInput::INDEX, 1);
        let registered = registered_node(identifier.as_str()).expect("pinned Root entry");
        assert_eq!(registered.metadata.display_name, "Root");
        assert_eq!(registered.metadata.category, "Math: Arithmetic");
        assert_eq!(registered.metadata.properties, None);
        assert_eq!(registered.metadata.fields.len(), 2);
        for (field, name) in registered
            .metadata
            .fields
            .iter()
            .zip(["Radicand", "Degree"])
        {
            assert_eq!(field.name, name);
            assert_eq!(field.default_type.as_ref(), Some(&concrete!(f64)));
            assert!(matches!(
                field.widget_override,
                RegistryWidgetOverride::None
            ));
            assert!(matches!(
                field.value_source,
                RegistryValueSource::Default("2.")
            ));
        }
        let expected = HashSet::from([
            binary_signature(item!(f64), item!(f64), concrete!(Item<f64>)),
            binary_signature(item!(DVec2), item!(DVec2), concrete!(Item<DVec2>)),
            binary_signature(item!(f64), item!(DVec2), concrete!(Item<DVec2>)),
            binary_signature(item!(DVec2), item!(f64), concrete!(Item<DVec2>)),
            binary_signature(list!(f64), list!(f64), concrete!(List<f64>)),
            binary_signature(list!(DVec2), list!(DVec2), concrete!(List<DVec2>)),
            binary_signature(list!(f64), list!(DVec2), concrete!(List<DVec2>)),
            binary_signature(list!(DVec2), list!(f64), concrete!(List<DVec2>)),
        ]);
        assert_eq!(registered.signatures.len(), expected.len());
        assert_eq!(
            registered.signatures.into_iter().collect::<HashSet<_>>(),
            expected
        );
    }

    #[test]
    fn at_gra_node_087_1_subtract_has_exact_native_ports_and_signatures() {
        let identifier = subtract::IDENTIFIER;
        assert_eq!(identifier.as_str(), "math_nodes::SubtractNode");
        assert_eq!(subtract::MinuendInput::NODE_IDENTIFIER, identifier);
        assert_eq!(subtract::MinuendInput::INDEX, 0);
        assert_eq!(subtract::SubtrahendInput::NODE_IDENTIFIER, identifier);
        assert_eq!(subtract::SubtrahendInput::INDEX, 1);
        let registered = registered_node(identifier.as_str()).expect("native Subtract entry");
        assert_eq!(registered.metadata.display_name, "Subtract");
        assert_eq!(registered.metadata.category, "Math: Arithmetic");
        assert_eq!(registered.metadata.properties, None);
        assert_eq!(registered.metadata.fields.len(), 2);
        for (field, (name, default_type)) in registered
            .metadata
            .fields
            .iter()
            .zip([("Minuend", list!(f64)), ("Subtrahend", concrete!(f64))])
        {
            assert_eq!(field.name, name);
            assert_eq!(field.default_type.as_ref(), Some(&default_type));
            assert!(matches!(
                field.widget_override,
                RegistryWidgetOverride::None
            ));
            assert!(matches!(field.value_source, RegistryValueSource::None));
        }
        let expected = HashSet::from([
            binary_signature(item!(f64), item!(f64), concrete!(Item<f64>)),
            binary_signature(item!(i64), item!(i64), concrete!(Item<i64>)),
            binary_signature(item!(DVec2), item!(DVec2), concrete!(Item<DVec2>)),
            binary_signature(item!(f64), item!(DVec2), concrete!(Item<DVec2>)),
            binary_signature(item!(DVec2), item!(f64), concrete!(Item<DVec2>)),
            binary_signature(list!(f64), list!(f64), concrete!(List<f64>)),
            binary_signature(list!(i64), list!(i64), concrete!(List<i64>)),
            binary_signature(list!(DVec2), list!(DVec2), concrete!(List<DVec2>)),
            binary_signature(list!(f64), list!(DVec2), concrete!(List<DVec2>)),
            binary_signature(list!(DVec2), list!(f64), concrete!(List<DVec2>)),
        ]);
        assert_eq!(registered.signatures.len(), expected.len());
        assert_eq!(
            registered.signatures.into_iter().collect::<HashSet<_>>(),
            expected
        );
    }

    #[test]
    fn at_gra_node_165_1_preserves_pinned_blur_ports_defaults_and_signatures() {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_raster_nodes::filter::blur;

        let identifier = blur::IDENTIFIER;
        assert_eq!(identifier.as_str(), "raster_nodes::filter::BlurNode");
        assert_eq!(
            [
                blur::ImageFrameInput::INDEX,
                blur::RadiusInput::INDEX,
                blur::BoxBlurInput::INDEX,
                blur::GammaInput::INDEX,
            ],
            [0, 1, 2, 3],
        );
        let registered = registered_node(identifier.as_str()).expect("pinned Blur");
        assert_eq!(registered.metadata.display_name, "Blur");
        assert_eq!(registered.metadata.category, "Raster: Filter");
        assert!(registered.metadata.context_features.is_empty());
        assert_eq!(
            registered
                .metadata
                .fields
                .iter()
                .map(|field| field.name)
                .collect::<Vec<_>>(),
            ["Image Frame", "Radius", "Box Blur", "Gamma"],
        );
        let template = resolve_proto_node_type(identifier)
            .expect("pinned definition")
            .default_node_template();
        assert_eq!(
            template.inputs,
            [
                NodeInput::type_default(item!(Raster<CPU>), true),
                NodeInput::value(TaggedValue::Number(0.), false),
                NodeInput::value(TaggedValue::Bool(false), false),
                NodeInput::value(TaggedValue::Bool(false), false),
            ]
        );
        let signatures = HashSet::from([
            ranked_signature(
                [item!(Raster<CPU>), item!(f64), item!(bool), item!(bool)],
                concrete!(Item<Raster<CPU>>),
            ),
            ranked_signature(
                [list!(Raster<CPU>), list!(f64), list!(bool), list!(bool)],
                concrete!(List<Raster<CPU>>),
            ),
        ]);
        assert_eq!(
            registered.signatures.into_iter().collect::<HashSet<_>>(),
            signatures
        );
    }

    #[test]
    fn at_gra_node_166_1_preserves_pinned_dehaze_contract() {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_raster_nodes::dehaze::dehaze;

        let identifier = dehaze::IDENTIFIER;
        assert_eq!(identifier.as_str(), "raster_nodes::dehaze::DehazeNode");
        assert_eq!(
            [dehaze::ImageFrameInput::INDEX, dehaze::StrengthInput::INDEX],
            [0, 1]
        );
        let registered = registered_node(identifier.as_str()).expect("pinned Dehaze");
        assert_eq!(registered.metadata.display_name, "Dehaze");
        assert_eq!(registered.metadata.category, "Raster: Filter");
        assert!(registered.metadata.context_features.is_empty());
        assert_eq!(
            registered
                .metadata
                .fields
                .iter()
                .map(|field| field.name)
                .collect::<Vec<_>>(),
            ["Image Frame", "Strength"],
        );
        let template = resolve_proto_node_type(identifier)
            .expect("pinned definition")
            .default_node_template();
        assert_eq!(
            template.inputs,
            [
                NodeInput::type_default(item!(Raster<CPU>), true),
                NodeInput::value(TaggedValue::Number(0.), false),
            ]
        );
        assert_eq!(
            registered.signatures.into_iter().collect::<HashSet<_>>(),
            HashSet::from([
                ranked_signature(
                    [item!(Raster<CPU>), item!(f64)],
                    concrete!(Item<Raster<CPU>>)
                ),
                ranked_signature(
                    [list!(Raster<CPU>), list!(f64)],
                    concrete!(List<Raster<CPU>>)
                ),
            ]),
        );
    }

    #[test]
    fn at_gra_node_167_1_preserves_pinned_median_filter_contract() {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_raster_nodes::filter::median_filter;

        let identifier = median_filter::IDENTIFIER;
        assert_eq!(
            identifier.as_str(),
            "raster_nodes::filter::MedianFilterNode"
        );
        assert_eq!(
            [
                median_filter::ImageFrameInput::INDEX,
                median_filter::RadiusInput::INDEX
            ],
            [0, 1]
        );
        let registered = registered_node(identifier.as_str()).expect("pinned Median Filter");
        assert_eq!(registered.metadata.display_name, "Median Filter");
        assert_eq!(registered.metadata.category, "Raster: Filter");
        assert!(registered.metadata.context_features.is_empty());
        assert_eq!(
            registered
                .metadata
                .fields
                .iter()
                .map(|field| field.name)
                .collect::<Vec<_>>(),
            ["Image Frame", "Radius"],
        );
        let template = resolve_proto_node_type(identifier)
            .expect("pinned definition")
            .default_node_template();
        assert_eq!(
            template.inputs,
            [
                NodeInput::type_default(item!(Raster<CPU>), true),
                NodeInput::value(TaggedValue::Number(0.), false),
            ]
        );
        assert_eq!(
            registered.signatures.into_iter().collect::<HashSet<_>>(),
            HashSet::from([
                ranked_signature(
                    [item!(Raster<CPU>), item!(f64)],
                    concrete!(Item<Raster<CPU>>)
                ),
                ranked_signature(
                    [list!(Raster<CPU>), list!(f64)],
                    concrete!(List<Raster<CPU>>)
                ),
            ]),
        );
    }

    #[test]
    fn at_gra_node_168_1_preserves_the_pinned_mandelbrot_footprint_contract() {
        use graphite_core_types::ContextFeature;
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_raster_nodes::std_nodes::mandelbrot;

        let identifier = mandelbrot::IDENTIFIER;
        assert_eq!(
            identifier.as_str(),
            "raster_nodes::std_nodes::MandelbrotNode"
        );
        let registered = registered_node(identifier.as_str()).expect("pinned Mandelbrot");
        assert_eq!(registered.metadata.display_name, "Mandelbrot");
        assert_eq!(registered.metadata.category, "Raster: Pattern");
        assert_eq!(
            registered.metadata.context_features,
            [ContextFeature::ExtractFootprint]
        );
        assert!(registered.metadata.fields.is_empty());
        let template = resolve_proto_node_type(identifier)
            .expect("pinned definition")
            .default_node_template();
        assert!(template.inputs.is_empty());
        assert_eq!(
            registered.signatures,
            [ranked_signature([], concrete!(Item<Raster<CPU>>))]
        );
    }

    #[test]
    fn at_gra_node_169_1_preserves_pinned_noise_pattern_ports_defaults_and_ranks() {
        use graphite_core_types::ContextFeature;
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_raster_nodes::adjustments::{
            CellularDistanceFunction, CellularReturnType, DomainWarpType, FractalType, NoiseType,
        };
        use graphite_raster_nodes::std_nodes::noise_pattern;

        let id = noise_pattern::IDENTIFIER;
        assert_eq!(id.as_str(), "raster_nodes::std_nodes::NoisePatternNode");
        let registered = registered_node(id.as_str()).expect("pinned Noise Pattern");
        assert_eq!(registered.metadata.display_name, "Noise Pattern");
        assert_eq!(registered.metadata.category, "Raster: Pattern");
        assert_eq!(
            registered.metadata.context_features,
            [ContextFeature::ExtractFootprint]
        );
        assert_eq!(
            registered
                .metadata
                .fields
                .iter()
                .skip(1)
                .map(|field| field.name)
                .collect::<Vec<_>>(),
            [
                "Clip",
                "Seed",
                "Scale",
                "Noise Type",
                "Domain Warp Type",
                "Domain Warp Amplitude",
                "Fractal Type",
                "Fractal Octaves",
                "Fractal Lacunarity",
                "Fractal Gain",
                "Fractal Weighted Strength",
                "Fractal Ping Pong Strength",
                "Cellular Distance Function",
                "Cellular Return Type",
                "Cellular Jitter",
            ],
        );
        let template = resolve_proto_node_type(id)
            .expect("pinned definition")
            .default_node_template();
        let defaults = [
            TaggedValue::Bool(true),
            TaggedValue::Integer(0),
            TaggedValue::Number(10.),
            TaggedValue::NoiseType(NoiseType::Perlin),
            TaggedValue::DomainWarpType(DomainWarpType::None),
            TaggedValue::Number(100.),
            TaggedValue::FractalType(FractalType::None),
            TaggedValue::Integer(3),
            TaggedValue::Number(2.),
            TaggedValue::Number(0.5),
            TaggedValue::Number(0.),
            TaggedValue::Number(2.),
            TaggedValue::CellularDistanceFunction(CellularDistanceFunction::Euclidean),
            TaggedValue::CellularReturnType(CellularReturnType::Nearest),
            TaggedValue::Number(1.),
        ];
        for (input, expected) in template.inputs.iter().skip(1).zip(&defaults) {
            assert_eq!(input.as_value(), Some(expected));
        }
        assert_eq!(template.inputs.len(), defaults.len() + 1);
        assert_eq!(
            registered.signatures.into_iter().collect::<HashSet<_>>(),
            HashSet::from([
                ranked_signature(
                    [
                        concrete!(()),
                        item!(bool),
                        item!(i64),
                        item!(f64),
                        item!(NoiseType),
                        item!(DomainWarpType),
                        item!(f64),
                        item!(FractalType),
                        item!(i64),
                        item!(f64),
                        item!(f64),
                        item!(f64),
                        item!(f64),
                        item!(CellularDistanceFunction),
                        item!(CellularReturnType),
                        item!(f64),
                    ],
                    concrete!(Item<Raster<CPU>>)
                ),
                ranked_signature(
                    [
                        concrete!(()),
                        list!(bool),
                        list!(i64),
                        list!(f64),
                        list!(NoiseType),
                        list!(DomainWarpType),
                        list!(f64),
                        list!(FractalType),
                        list!(i64),
                        list!(f64),
                        list!(f64),
                        list!(f64),
                        list!(f64),
                        list!(CellularDistanceFunction),
                        list!(CellularReturnType),
                        list!(f64),
                    ],
                    concrete!(List<Raster<CPU>>)
                ),
            ])
        );
    }

    #[test]
    fn at_gra_node_210_1_resolves_the_pinned_color_value_profiles() {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_math_nodes::color_value;

        let identifier = color_value::IDENTIFIER;
        let registered = registered_node(identifier.as_str()).expect("pinned Color Value");
        assert_eq!(registered.metadata.display_name, "Color Value");
        assert_eq!(registered.metadata.category, "Value");
        assert!(registered.metadata.context_features.is_empty());
        assert_eq!(registered.metadata.fields.len(), 2);
        assert_eq!(
            registered.metadata.fields[color_value::ColorInput::INDEX].name,
            "Color"
        );
        assert_eq!(
            registered.signatures,
            [
                ranked_signature([concrete!(()), item!(Color)], concrete!(Item<Color>)),
                ranked_signature([concrete!(()), list!(Color)], concrete!(List<Color>)),
            ],
        );
        let definition =
            resolve_proto_node_type(identifier.clone()).expect("pinned Color Value template");
        assert_eq!(
            definition.node_template.implementation,
            NodeTemplateImplementation::ProtoNode(identifier)
        );
        assert_eq!(
            definition.node_template.inputs.as_slice(),
            [
                NodeInput::value(TaggedValue::None, false),
                NodeInput::value(TaggedValue::Color(Color::BLACK), false)
            ],
        );
    }

    #[test]
    fn at_gra_node_020_1_resolves_the_pinned_blend_mode_profiles() {
        use graphite_core_types::BlendMode;
        use graphite_std::blending_nodes::blend_mode;

        let identifier = blend_mode::IDENTIFIER;
        assert_eq!(identifier.as_str(), "blending_nodes::BlendModeNode");
        let registered = assert_blending_profiles(
            identifier,
            "Blend Mode",
            &["Content", "Blend Mode"],
            &[(item!(BlendMode), list!(BlendMode))],
            &[NodeInput::value(
                TaggedValue::BlendMode(BlendMode::Normal),
                false,
            )],
        );
        assert!(matches!(
            registered.metadata.fields[blend_mode::BlendModeInput::INDEX].widget_override,
            RegistryWidgetOverride::None
        ));
        let choices = BlendMode::list_svg_subset()
            .into_iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        assert_eq!(
            choices,
            [
                BlendMode::Normal,
                BlendMode::Darken,
                BlendMode::Multiply,
                BlendMode::ColorBurn,
                BlendMode::Lighten,
                BlendMode::Screen,
                BlendMode::ColorDodge,
                BlendMode::Overlay,
                BlendMode::SoftLight,
                BlendMode::HardLight,
                BlendMode::Difference,
                BlendMode::Exclusion,
                BlendMode::Hue,
                BlendMode::Saturation,
                BlendMode::Color,
                BlendMode::Luminosity,
            ]
        );
        for group in BlendMode::list() {
            for &mode in group {
                assert_eq!(mode.to_svg_style_name().is_some(), choices.contains(&mode));
            }
        }
    }

    #[test]
    fn at_gra_node_021_1_resolves_the_pinned_clipping_mask_profiles() {
        use graphite_std::blending_nodes::clipping_mask;

        let identifier = clipping_mask::IDENTIFIER;
        assert_eq!(identifier.as_str(), "blending_nodes::ClippingMaskNode");
        let registered = assert_blending_profiles(
            identifier,
            "Clipping Mask",
            &["Content", "Clip"],
            &[(item!(bool), list!(bool))],
            &[NodeInput::value(TaggedValue::Bool(false), false)],
        );
        assert!(matches!(
            registered.metadata.fields[clipping_mask::ClipInput::INDEX].widget_override,
            RegistryWidgetOverride::None
        ));
    }

    #[test]
    fn at_gra_node_022_1_resolves_the_pinned_opacity_profiles() {
        use graphite_std::blending_nodes::opacity;

        let identifier = opacity::IDENTIFIER;
        assert_eq!(identifier.as_str(), "blending_nodes::OpacityNode");
        let registered = assert_blending_profiles(
            identifier,
            "Opacity",
            &["Content", "Has Opacity", "Opacity", "Has Fill", "Fill"],
            &[
                (item!(bool), list!(bool)),
                (item!(f64), list!(f64)),
                (item!(bool), list!(bool)),
                (item!(f64), list!(f64)),
            ],
            &[
                NodeInput::value(TaggedValue::Bool(true), false),
                NodeInput::value(TaggedValue::Number(100.), false),
                NodeInput::value(TaggedValue::Bool(false), false),
                NodeInput::value(TaggedValue::Number(100.), false),
            ],
        );
        for index in [
            opacity::HasOpacityInput::INDEX,
            opacity::HasFillInput::INDEX,
        ] {
            assert!(matches!(
                registered.metadata.fields[index].widget_override,
                RegistryWidgetOverride::Hidden
            ));
        }
        for index in [opacity::OpacityInput::INDEX, opacity::FillInput::INDEX] {
            let field = &registered.metadata.fields[index];
            assert!(matches!(
                field.widget_override,
                RegistryWidgetOverride::Custom("optional_percentage")
            ));
            assert_eq!(
                (field.number_hard_min, field.number_hard_max),
                (Some(0.), Some(100.))
            );
            assert_eq!(field.unit, Some("%"));
        }
    }

    fn assert_blending_profiles(
        identifier: ProtoNodeIdentifier,
        title: &str,
        labels: &[&str],
        arguments: &[(Type, Type)],
        defaults: &[NodeInput],
    ) -> RegisteredNode {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_raster_types::GPU;

        let registered = registered_node(identifier.as_str()).expect("pinned Blending node");
        assert_eq!(registered.metadata.display_name, title);
        assert_eq!(registered.metadata.category, "Blending");
        assert!(registered.metadata.context_features.is_empty());
        assert_eq!(
            registered
                .metadata
                .fields
                .iter()
                .map(|field| field.name)
                .collect::<Vec<_>>(),
            labels,
        );

        let signature_pairs = [
            (
                item!(Graphic),
                list!(Graphic),
                concrete!(Item<Graphic>),
                concrete!(List<Graphic>),
            ),
            (
                item!(Vector),
                list!(Vector),
                concrete!(Item<Vector>),
                concrete!(List<Vector>),
            ),
            (
                item!(Raster<CPU>),
                list!(Raster<CPU>),
                concrete!(Item<Raster<CPU>>),
                concrete!(List<Raster<CPU>>),
            ),
            (
                item!(Raster<GPU>),
                list!(Raster<GPU>),
                concrete!(Item<Raster<GPU>>),
                concrete!(List<Raster<GPU>>),
            ),
            (
                item!(Color),
                list!(Color),
                concrete!(Item<Color>),
                concrete!(List<Color>),
            ),
            (
                item!(Gradient),
                list!(Gradient),
                concrete!(Item<Gradient>),
                concrete!(List<Gradient>),
            ),
            (
                item!(String),
                list!(String),
                concrete!(Item<String>),
                concrete!(List<String>),
            ),
        ];
        assert_eq!(registered.signatures.len(), signature_pairs.len() * 2);
        for (item_input, list_input, item_output, list_output) in signature_pairs {
            for (content, output, is_list) in [
                (item_input, item_output, false),
                (list_input, list_output, true),
            ] {
                let inputs =
                    std::iter::once(content).chain(arguments.iter().map(|(item, list)| {
                        if is_list { list.clone() } else { item.clone() }
                    }));
                let signature = ranked_signature(inputs, output);
                assert_eq!(
                    registered
                        .signatures
                        .iter()
                        .filter(|source| **source == signature)
                        .count(),
                    1,
                    "missing or duplicate {signature:?}"
                );
            }
        }
        let definition =
            resolve_proto_node_type(identifier.clone()).expect("pinned Blending template");
        assert_eq!(
            definition.node_template.implementation,
            NodeTemplateImplementation::ProtoNode(identifier)
        );
        let inputs = &definition.node_template.inputs;
        let (content, parameters) = inputs.split_first().expect("content input");
        assert_eq!(*content, NodeInput::type_default(list!(Graphic), true));
        assert_eq!(parameters, defaults);
        registered
    }

    #[test]
    fn at_gra_node_036_176_1_checks_map_and_read_contexts() {
        use graphite_core_types::ContextFeature;
        use graphite_std::text_nodes::{map_string, read_string};
        assert_eq!(map_string::IDENTIFIER.as_str(), "text_nodes::MapStringNode");
        assert_eq!(
            read_string::IDENTIFIER.as_str(),
            "text_nodes::ReadStringNode"
        );
        let reader = registered_node(read_string::IDENTIFIER.as_str()).expect("Read String");
        assert_eq!(
            reader.metadata.context_features,
            [ContextFeature::ExtractVarArgs]
        );
        assert!(
            reader.metadata.properties.is_none()
                && !reader.metadata.memoize
                && !reader.metadata.inject_scope
        );
        check_registered_proto_node(
            read_string::IDENTIFIER,
            "Read String",
            "Context",
            &[],
            &[ranked_signature([], concrete!(Item<String>))],
            &[],
        );
        let map = registered_node(map_string::IDENTIFIER.as_str()).expect("Map String");
        assert!(
            map.metadata.context_features.is_empty()
                && map.metadata.properties.is_none()
                && !map.metadata.memoize
                && !map.metadata.inject_scope
        );
        for (index, field) in map.metadata.fields.iter().enumerate() {
            assert_eq!(field.exposed, index == 1);
            assert!(
                !field.hidden
                    && !field.multiline
                    && matches!(field.widget_override, RegistryWidgetOverride::None)
            );
        }
        check_registered_proto_node(
            map_string::IDENTIFIER,
            "Map String",
            "Text",
            &["Strings", "Mapped"],
            &[ranked_signature(
                [list!(String), item!(String)],
                concrete!(List<String>),
            )],
            &[
                NodeInput::type_default(list!(String), true),
                NodeInput::value(TaggedValue::String(String::new()), true),
            ],
        );
    }

    #[test]
    fn at_gra_node_175_177_1_checks_number_and_capitalization_properties() {
        use graphite_std::text_nodes::{
            StringCapitalization, format_number, string_capitalization,
        };
        for (identifier, name, properties) in [
            (
                format_number::IDENTIFIER,
                "text_nodes::FormatNumberNode",
                "format_number_properties",
            ),
            (
                string_capitalization::IDENTIFIER,
                "text_nodes::StringCapitalizationNode",
                "string_capitalization_properties",
            ),
        ] {
            assert_eq!(identifier.as_str(), name);
            let metadata = registered_node(name).expect("registered node").metadata;
            assert_eq!(metadata.properties, Some(properties));
            assert!(
                metadata.context_features.is_empty() && !metadata.inject_scope && !metadata.memoize
            );
            for (index, field) in metadata.fields.iter().enumerate() {
                assert!(!field.hidden && !field.exposed && !field.multiline);
                assert!(matches!(
                    field.widget_override,
                    RegistryWidgetOverride::None
                ));
                assert_eq!(
                    field.number_hard_min,
                    (identifier == format_number::IDENTIFIER && index == 1).then_some(0.)
                );
                assert_eq!(field.number_hard_max, None);
            }
        }
        let text = |s: &str| NodeInput::value(TaggedValue::String(s.into()), false);
        let flag = |v| NodeInput::value(TaggedValue::Bool(v), false);
        check_registered_proto_node(
            format_number::IDENTIFIER,
            "Format Number",
            "Text",
            &[
                "Number",
                "Decimal Places",
                "Decimal Separator",
                "Fixed Decimals",
                "Use Thousands Separator",
                "Thousands Separator",
                "Start at 10,000",
            ],
            &[
                ranked_signature(
                    [
                        item!(f64),
                        item!(i64),
                        item!(String),
                        item!(bool),
                        item!(bool),
                        item!(String),
                        item!(bool),
                    ],
                    concrete!(Item<String>),
                ),
                ranked_signature(
                    [
                        list!(f64),
                        list!(i64),
                        list!(String),
                        list!(bool),
                        list!(bool),
                        list!(String),
                        list!(bool),
                    ],
                    concrete!(List<String>),
                ),
            ],
            &[
                NodeInput::value(TaggedValue::Number(0.), true),
                NodeInput::value(TaggedValue::Integer(2), false),
                text("."),
                flag(true),
                flag(false),
                text(","),
                flag(false),
            ],
        );
        check_registered_proto_node(
            string_capitalization::IDENTIFIER,
            "String Capitalization",
            "Text",
            &["String", "Capitalization", "Use Joiner", "Joiner"],
            &[
                ranked_signature(
                    [
                        item!(String),
                        item!(StringCapitalization),
                        item!(bool),
                        item!(String),
                    ],
                    concrete!(Item<String>),
                ),
                ranked_signature(
                    [
                        list!(String),
                        list!(StringCapitalization),
                        list!(bool),
                        list!(String),
                    ],
                    concrete!(List<String>),
                ),
            ],
            &[
                NodeInput::value(TaggedValue::String(String::new()), true),
                NodeInput::value(
                    TaggedValue::StringCapitalization(StringCapitalization::LowerCase),
                    false,
                ),
                flag(false),
                text(""),
            ],
        );
    }

    #[test]
    fn at_gra_node_182_190_1_checks_string_list_boundaries() {
        use graphite_std::text_nodes::{string_join, string_split};
        let text =
            |value: &str, exposed| NodeInput::value(TaggedValue::String(value.into()), exposed);
        let escape = NodeInput::value(TaggedValue::Bool(true), false);
        for (identifier, name) in [
            (string_split::IDENTIFIER, "text_nodes::StringSplitNode"),
            (string_join::IDENTIFIER, "text_nodes::StringJoinNode"),
        ] {
            assert_eq!(identifier.as_str(), name);
            let meta = registered_node(name)
                .expect("string list metadata")
                .metadata;
            assert!(
                meta.context_features.is_empty()
                    && !meta.inject_scope
                    && !meta.memoize
                    && meta.properties.is_none()
            );
            assert!(meta.fields.iter().all(|field| !field.hidden
                && !field.exposed
                && !field.multiline
                && matches!(field.widget_override, RegistryWidgetOverride::None)));
        }
        check_registered_proto_node(
            string_split::IDENTIFIER,
            "String Split",
            "Text",
            &["String", "Delimiter", "Delimiter Escaping"],
            &[
                ranked_signature(
                    [item!(String), item!(String), item!(bool)],
                    concrete!(List<String>),
                ),
                ranked_signature(
                    [list!(String), list!(String), list!(bool)],
                    concrete!(List<String>),
                ),
            ],
            &[text("", true), text(r"\n", false), escape.clone()],
        );
        check_registered_proto_node(
            string_join::IDENTIFIER,
            "String Join",
            "Text",
            &["Strings", "Separator", "Separator Escaping"],
            &[ranked_signature(
                [list!(String), item!(String), item!(bool)],
                concrete!(Item<String>),
            )],
            &[
                NodeInput::type_default(list!(String), true),
                text(", ", false),
                escape,
            ],
        );
    }

    #[test]
    fn at_gra_node_181_184_185_186_187_189_192_193_1_checks_string_operations() {
        use graphite_std::text_nodes::{
            string_find_index, string_occurrences, string_pad, string_repeat, string_replace,
            string_slice, string_to_number, string_truncate,
        };
        let string = |exposed| NodeInput::value(TaggedValue::String(String::new()), exposed);
        let flag = |value| NodeInput::value(TaggedValue::Bool(value), false);
        let integer = |value| NodeInput::value(TaggedValue::Integer(value), false);
        let text = |value: &str| NodeInput::value(TaggedValue::String(value.to_owned()), false);
        for (identifier, name) in [
            (
                string_find_index::IDENTIFIER,
                "text_nodes::StringFindIndexNode",
            ),
            (
                string_occurrences::IDENTIFIER,
                "text_nodes::StringOccurrencesNode",
            ),
            (string_pad::IDENTIFIER, "text_nodes::StringPadNode"),
            (string_repeat::IDENTIFIER, "text_nodes::StringRepeatNode"),
            (string_replace::IDENTIFIER, "text_nodes::StringReplaceNode"),
            (string_slice::IDENTIFIER, "text_nodes::StringSliceNode"),
            (
                string_truncate::IDENTIFIER,
                "text_nodes::StringTruncateNode",
            ),
            (
                string_to_number::IDENTIFIER,
                "text_nodes::StringToNumberNode",
            ),
        ] {
            assert_eq!(identifier.as_str(), name);
            let metadata = registered_node(name).expect("string metadata").metadata;
            assert!(
                metadata.context_features.is_empty() && !metadata.inject_scope && !metadata.memoize
            );
            assert!(metadata.properties.is_none());
            for (index, field) in metadata.fields.iter().enumerate() {
                assert!(!field.hidden && !field.exposed);
                assert!(matches!(
                    field.widget_override,
                    RegistryWidgetOverride::None
                ));
                assert_eq!(
                    field.multiline,
                    identifier == string_replace::IDENTIFIER && index > 0
                );
                let minimum = if index == 1 && identifier == string_repeat::IDENTIFIER {
                    Some(1.)
                } else if index == 1
                    && (identifier == string_pad::IDENTIFIER
                        || identifier == string_truncate::IDENTIFIER)
                {
                    Some(0.)
                } else {
                    None
                };
                assert_eq!(field.number_hard_min, minimum);
                assert_eq!(field.number_hard_max, None);
            }
        }
        check_registered_proto_node(
            string_find_index::IDENTIFIER,
            "String Find Index",
            "Text",
            &["String", "Substring", "From End"],
            &[
                ranked_signature(
                    [item!(String), item!(String), item!(bool)],
                    concrete!(Item<f64>),
                ),
                ranked_signature(
                    [list!(String), list!(String), list!(bool)],
                    concrete!(List<f64>),
                ),
            ],
            &[string(true), string(false), flag(false)],
        );
        check_registered_proto_node(
            string_occurrences::IDENTIFIER,
            "String Occurrences",
            "Text",
            &["String", "Substring", "Overlapping"],
            &[
                ranked_signature(
                    [item!(String), item!(String), item!(bool)],
                    concrete!(Item<f64>),
                ),
                ranked_signature(
                    [list!(String), list!(String), list!(bool)],
                    concrete!(List<f64>),
                ),
            ],
            &[string(true), string(false), flag(false)],
        );
        check_registered_proto_node(
            string_pad::IDENTIFIER,
            "String Pad",
            "Text",
            &["String", "Length", "Padding", "Up To", "From End"],
            &[
                ranked_signature(
                    [
                        item!(String),
                        item!(i64),
                        item!(String),
                        item!(String),
                        item!(bool),
                    ],
                    concrete!(Item<String>),
                ),
                ranked_signature(
                    [
                        list!(String),
                        list!(i64),
                        list!(String),
                        list!(String),
                        list!(bool),
                    ],
                    concrete!(List<String>),
                ),
            ],
            &[
                string(true),
                integer(10),
                text("#"),
                string(false),
                flag(false),
            ],
        );
        check_registered_proto_node(
            string_repeat::IDENTIFIER,
            "String Repeat",
            "Text",
            &["String", "Count", "Separator", "Separator Escaping"],
            &[
                ranked_signature(
                    [item!(String), item!(i64), item!(String), item!(bool)],
                    concrete!(Item<String>),
                ),
                ranked_signature(
                    [list!(String), list!(i64), list!(String), list!(bool)],
                    concrete!(List<String>),
                ),
            ],
            &[string(true), integer(2), text("\\n"), flag(true)],
        );
        check_registered_proto_node(
            string_replace::IDENTIFIER,
            "String Replace",
            "Text",
            &["String", "From", "To"],
            &[
                ranked_signature(
                    [item!(String), item!(String), item!(String)],
                    concrete!(Item<String>),
                ),
                ranked_signature(
                    [list!(String), list!(String), list!(String)],
                    concrete!(List<String>),
                ),
            ],
            &[string(true), string(false), string(false)],
        );
        check_registered_proto_node(
            string_slice::IDENTIFIER,
            "String Slice",
            "Text",
            &["String", "Start", "End"],
            &[
                ranked_signature(
                    [item!(String), item!(i64), item!(i64)],
                    concrete!(Item<String>),
                ),
                ranked_signature(
                    [list!(String), list!(i64), list!(i64)],
                    concrete!(List<String>),
                ),
            ],
            &[string(true), integer(0), integer(0)],
        );
        check_registered_proto_node(
            string_truncate::IDENTIFIER,
            "String Truncate",
            "Text",
            &["String", "Length", "Suffix"],
            &[
                ranked_signature(
                    [item!(String), item!(i64), item!(String)],
                    concrete!(Item<String>),
                ),
                ranked_signature(
                    [list!(String), list!(i64), list!(String)],
                    concrete!(List<String>),
                ),
            ],
            &[string(true), integer(80), text("…")],
        );
        check_registered_proto_node(
            string_to_number::IDENTIFIER,
            "String to Number",
            "Text",
            &["String", "Fallback"],
            &[
                ranked_signature([item!(String), item!(f64)], concrete!(Item<f64>)),
                ranked_signature([list!(String), list!(f64)], concrete!(List<f64>)),
            ],
            &[
                string(true),
                NodeInput::value(TaggedValue::Number(0.), false),
            ],
        );
    }

    #[test]
    fn at_gra_node_178_179_180_183_188_191_1_matches_the_pinned_text_contracts() {
        use graphite_std::text_nodes::{
            string_concatenate, string_contains, string_escape, string_length, string_reverse,
            string_trim,
        };
        for (source, name) in [
            (
                string_concatenate::IDENTIFIER,
                "text_nodes::StringConcatenateNode",
            ),
            (
                string_contains::IDENTIFIER,
                "text_nodes::StringContainsNode",
            ),
            (string_escape::IDENTIFIER, "text_nodes::StringEscapeNode"),
            (string_length::IDENTIFIER, "text_nodes::StringLengthNode"),
            (string_reverse::IDENTIFIER, "text_nodes::StringReverseNode"),
            (string_trim::IDENTIFIER, "text_nodes::StringTrimNode"),
        ] {
            assert_eq!(source.as_str(), name);
            let metadata = registered_node(name).expect("original text node").metadata;
            assert!(metadata.context_features.is_empty());
            assert!(!metadata.inject_scope && !metadata.memoize);
            assert_eq!(metadata.properties, None);
            for (index, field) in metadata.fields.iter().enumerate() {
                assert!(!field.hidden && !field.exposed);
                assert_eq!(
                    field.multiline,
                    source == string_concatenate::IDENTIFIER && index == 1
                );
                assert!(matches!(
                    field.widget_override,
                    RegistryWidgetOverride::None
                ));
            }
        }
        let string = |exposed| NodeInput::value(TaggedValue::String(String::new()), exposed);
        let flag = |value| NodeInput::value(TaggedValue::Bool(value), false);
        check_registered_proto_node(
            string_concatenate::IDENTIFIER,
            "String Concatenate",
            "Text",
            &["First", "Second"],
            &[
                ranked_signature([item!(String), item!(String)], concrete!(Item<String>)),
                ranked_signature([list!(String), list!(String)], concrete!(List<String>)),
            ],
            &[NodeInput::type_default(list!(String), true), string(false)],
        );
        check_registered_proto_node(
            string_contains::IDENTIFIER,
            "String Contains",
            "Text",
            &["String", "Substring", "At Start", "At End"],
            &[
                ranked_signature(
                    [item!(String), item!(String), item!(bool), item!(bool)],
                    concrete!(Item<bool>),
                ),
                ranked_signature(
                    [list!(String), list!(String), list!(bool), list!(bool)],
                    concrete!(List<bool>),
                ),
            ],
            &[string(true), string(false), flag(false), flag(false)],
        );
        check_registered_proto_node(
            string_escape::IDENTIFIER,
            "String Escape",
            "Text",
            &["String", "Unescape"],
            &[
                ranked_signature([item!(String), item!(bool)], concrete!(Item<String>)),
                ranked_signature([list!(String), list!(bool)], concrete!(List<String>)),
            ],
            &[string(true), flag(true)],
        );
        check_registered_proto_node(
            string_length::IDENTIFIER,
            "String Length",
            "Text",
            &["String"],
            &[
                ranked_signature([item!(String)], concrete!(Item<f64>)),
                ranked_signature([list!(String)], concrete!(List<f64>)),
            ],
            &[string(true)],
        );
        check_registered_proto_node(
            string_reverse::IDENTIFIER,
            "String Reverse",
            "Text",
            &["String"],
            &[
                ranked_signature([item!(String)], concrete!(Item<String>)),
                ranked_signature([list!(String)], concrete!(List<String>)),
            ],
            &[string(true)],
        );
        check_registered_proto_node(
            string_trim::IDENTIFIER,
            "String Trim",
            "Text",
            &["String", "Start", "End"],
            &[
                ranked_signature(
                    [item!(String), item!(bool), item!(bool)],
                    concrete!(Item<String>),
                ),
                ranked_signature(
                    [list!(String), list!(bool), list!(bool)],
                    concrete!(List<String>),
                ),
            ],
            &[string(true), flag(true), flag(true)],
        );
    }

    fn check_registered_proto_node(
        identifier: ProtoNodeIdentifier,
        display_name: &str,
        category: &str,
        fields: &[&str],
        signatures: &[NodeIOTypes],
        defaults: &[NodeInput],
    ) {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;

        let registered = registered_node(identifier.as_str()).expect("pinned proto node");
        assert_eq!(registered.metadata.display_name, display_name);
        assert_eq!(registered.metadata.category, category, "{display_name}");
        assert_eq!(
            registered
                .metadata
                .fields
                .iter()
                .map(|field| field.name)
                .collect::<Vec<&str>>(),
            fields,
            "{display_name}"
        );
        assert_eq!(
            registered.signatures.len(),
            signatures.len(),
            "{display_name}"
        );
        for signature in signatures {
            assert_eq!(
                registered
                    .signatures
                    .iter()
                    .filter(|actual| *actual == signature)
                    .count(),
                1,
                "{display_name}: {signature:?}"
            );
        }
        let template = &resolve_proto_node_type(identifier.clone())
            .expect("pinned proto template")
            .node_template;
        assert_eq!(
            template.implementation,
            NodeTemplateImplementation::ProtoNode(identifier)
        );
        assert_eq!(template.inputs, defaults, "{display_name}");
    }

    #[test]
    fn at_gra_node_023_024_025_026_027_028_1_resolves_the_pinned_color_profiles() {
        use graphite_math_nodes::{
            evaluate_gradient, hsla_to_color, hsva_to_color, rgba_to_color, string_to_color,
        };
        use graphite_std::raster_nodes::image_color_palette::image_color_palette;
        use graphite_vector_types::GradientRamp;

        let number = |value| NodeInput::value(TaggedValue::Number(value), false);
        check_registered_proto_node(
            evaluate_gradient::IDENTIFIER,
            "Evaluate Gradient",
            "Color",
            &["Primary", "Gradient", "Position"],
            &[
                ranked_signature(
                    [concrete!(()), item!(Gradient), item!(f64)],
                    concrete!(Item<Color>),
                ),
                ranked_signature(
                    [concrete!(()), list!(Gradient), list!(f64)],
                    concrete!(List<Color>),
                ),
            ],
            &[
                NodeInput::value(TaggedValue::None, false),
                NodeInput::value(
                    TaggedValue::GradientRamp(GradientRamp::from(Gradient::black_to_white())),
                    false,
                ),
                number(0.),
            ],
        );
        let color_converter_signatures = [
            ranked_signature(
                [
                    concrete!(()),
                    item!(f64),
                    item!(f64),
                    item!(f64),
                    item!(f64),
                ],
                concrete!(Item<Color>),
            ),
            ranked_signature(
                [
                    concrete!(()),
                    list!(f64),
                    list!(f64),
                    list!(f64),
                    list!(f64),
                ],
                concrete!(List<Color>),
            ),
        ];
        for (identifier, label, fields, channels) in [
            (
                hsla_to_color::IDENTIFIER,
                "HSLA to Color",
                ["Primary", "Hue", "Saturation", "Lightness", "Alpha"],
                [0., 1., 0.5, 1.],
            ),
            (
                hsva_to_color::IDENTIFIER,
                "HSVA to Color",
                ["Primary", "Hue", "Saturation", "Value", "Alpha"],
                [0., 1., 1., 1.],
            ),
            (
                rgba_to_color::IDENTIFIER,
                "RGBA to Color",
                ["Primary", "Red", "Green", "Blue", "Alpha"],
                [0., 0., 0., 1.],
            ),
        ] {
            let defaults = std::iter::once(NodeInput::value(TaggedValue::None, false))
                .chain(channels.into_iter().map(number))
                .collect::<Vec<_>>();
            check_registered_proto_node(
                identifier,
                label,
                "Color",
                &fields,
                &color_converter_signatures,
                &defaults,
            );
        }

        check_registered_proto_node(
            string_to_color::IDENTIFIER,
            "String to Color",
            "Color",
            &["String"],
            &[
                ranked_signature([item!(String)], concrete!(Item<Color>)),
                ranked_signature([list!(String)], concrete!(List<Color>)),
            ],
            &[NodeInput::value(TaggedValue::String(String::new()), true)],
        );
        check_registered_proto_node(
            image_color_palette::IDENTIFIER,
            "Image Color Palette",
            "Color",
            &["Image", "Count"],
            &[
                ranked_signature([item!(Raster<CPU>), item!(i64)], concrete!(List<Color>)),
                ranked_signature([list!(Raster<CPU>), list!(i64)], concrete!(List<Color>)),
            ],
            &[
                NodeInput::type_default(item!(Raster<CPU>), true),
                NodeInput::value(TaggedValue::Integer(4), false),
            ],
        );
    }

    #[test]
    fn at_gra_node_064_065_067_075_1_resolves_the_pinned_gradient_operations_profiles() {
        use graphite_math_nodes::{
            gradient_cyclic, gradient_hue_direction, gradient_interpolation, gradient_midpoints,
            gradient_positions, gradient_reverse, gradient_shift, gradient_space, gradient_spread,
            gradient_stretch,
        };
        use graphite_std::graphic_nodes::graphic::colors_to_gradient;
        use graphite_vector_types::{
            GradientHueDirection, GradientInterpolation, GradientRamp, GradientSpace,
            GradientSpread,
        };

        check_registered_proto_node(
            colors_to_gradient::IDENTIFIER,
            "Colors to Gradient",
            "Gradient",
            &["Colors"],
            &[ranked_signature(
                [list!(Graphic)],
                concrete!(Item<Gradient>),
            )],
            &[NodeInput::type_default(list!(Graphic), true)],
        );

        let check = |identifier,
                     label,
                     parameter_names: &[&str],
                     arguments: &[(Type, Type)],
                     parameters: Vec<TaggedValue>| {
            let signatures = [
                ranked_signature(
                    std::iter::once(item!(Gradient))
                        .chain(arguments.iter().map(|argument| argument.0.clone())),
                    concrete!(Item<Gradient>),
                ),
                ranked_signature(
                    std::iter::once(list!(Gradient))
                        .chain(arguments.iter().map(|argument| argument.1.clone())),
                    concrete!(List<Gradient>),
                ),
            ];
            let names = std::iter::once("Gradient")
                .chain(parameter_names.iter().copied())
                .collect::<Vec<_>>();
            let defaults = std::iter::once(NodeInput::value(
                TaggedValue::GradientRamp(GradientRamp::default()),
                true,
            ))
            .chain(
                parameters
                    .into_iter()
                    .map(|value| NodeInput::value(value, false)),
            )
            .collect::<Vec<_>>();
            check_registered_proto_node(
                identifier,
                label,
                "Gradient",
                &names,
                &signatures,
                &defaults,
            );
        };

        check(
            gradient_cyclic::IDENTIFIER,
            "Gradient Cyclic",
            &["Cyclic"],
            &[(item!(bool), list!(bool))],
            vec![TaggedValue::Bool(false)],
        );
        check(
            gradient_hue_direction::IDENTIFIER,
            "Gradient Hue Direction",
            &["Hue Direction"],
            &[(item!(GradientHueDirection), list!(GradientHueDirection))],
            vec![TaggedValue::GradientHueDirection(
                GradientHueDirection::Shorter,
            )],
        );
        check(
            gradient_interpolation::IDENTIFIER,
            "Gradient Interpolation",
            &["Interpolation"],
            &[(item!(GradientInterpolation), list!(GradientInterpolation))],
            vec![TaggedValue::GradientInterpolation(
                GradientInterpolation::Linear,
            )],
        );
        for (identifier, label, field) in [
            (
                gradient_midpoints::IDENTIFIER,
                "Gradient Midpoints",
                "Midpoints",
            ),
            (
                gradient_positions::IDENTIFIER,
                "Gradient Positions",
                "Positions",
            ),
        ] {
            check(
                identifier,
                label,
                &[field],
                &[(list!(f64), list!(f64))],
                vec![TaggedValue::Numbers(Vec::new())],
            );
        }
        check(
            gradient_reverse::IDENTIFIER,
            "Gradient Reverse",
            &[],
            &[],
            Vec::new(),
        );
        let number_ranks = (item!(f64), list!(f64));
        check(
            gradient_shift::IDENTIFIER,
            "Gradient Shift",
            &["Fraction"],
            std::slice::from_ref(&number_ranks),
            vec![TaggedValue::Number(0.)],
        );
        check(
            gradient_space::IDENTIFIER,
            "Gradient Space",
            &["Space"],
            &[(item!(GradientSpace), list!(GradientSpace))],
            vec![TaggedValue::GradientSpace(GradientSpace::OkLab)],
        );
        check(
            gradient_spread::IDENTIFIER,
            "Gradient Spread",
            &["Gradient Spread"],
            &[(item!(GradientSpread), list!(GradientSpread))],
            vec![TaggedValue::GradientSpread(GradientSpread::Pad)],
        );
        check(
            gradient_stretch::IDENTIFIER,
            "Gradient Stretch",
            &["Factor", "Pivot"],
            &[number_ranks.clone(), number_ranks],
            vec![TaggedValue::Number(1.), TaggedValue::Number(0.5)],
        );
    }

    #[test]
    fn at_gra_node_076_270_1_resolves_the_pinned_gradient_color_assignment_profiles() {
        use graphite_std::{graphic::gradient_to_colors, vector_nodes::assign_colors};
        use graphite_vector_types::GradientRamp;

        check_registered_proto_node(
            gradient_to_colors::IDENTIFIER,
            "Gradient to Colors",
            "Gradient",
            &["Gradient"],
            &[
                ranked_signature([item!(Gradient)], concrete!(List<Color>)),
                ranked_signature([list!(Gradient)], concrete!(List<Color>)),
            ],
            &[NodeInput::value(
                TaggedValue::GradientRamp(GradientRamp::default()),
                true,
            )],
        );

        let parameters = || {
            [
                item!(bool),
                item!(bool),
                item!(Gradient),
                item!(bool),
                item!(bool),
                item!(i64),
                item!(i64),
            ]
        };
        let signatures = [
            ranked_signature(
                std::iter::once(list!(Graphic)).chain(parameters()),
                concrete!(List<Graphic>),
            ),
            ranked_signature(
                std::iter::once(list!(Vector)).chain(parameters()),
                concrete!(List<Vector>),
            ),
        ];
        let boolean = |value| NodeInput::value(TaggedValue::Bool(value), false);
        check_registered_proto_node(
            assign_colors::IDENTIFIER,
            "Assign Colors",
            "Vector: Style",
            &[
                "Content",
                "Fill",
                "Stroke",
                "Gradient",
                "Reverse",
                "Randomize",
                "Seed",
                "Repeat Every",
            ],
            &signatures,
            &[
                NodeInput::type_default(list!(Graphic), true),
                boolean(true),
                boolean(false),
                NodeInput::value(
                    TaggedValue::GradientRamp(GradientRamp::from(Gradient::black_to_white())),
                    false,
                ),
                boolean(false),
                boolean(false),
                NodeInput::value(TaggedValue::Integer(0), false),
                NodeInput::value(TaggedValue::Integer(0), false),
            ],
        );
    }

    #[test]
    fn at_gra_node_271_272_273_1_resolves_the_pinned_vector_style_profiles() {
        use graphite_glam::DAffine2;
        use graphite_std::vector_nodes::{dash_pattern, fill, stroke};
        use graphite_vector_types::{
            GradientForm, GradientRamp,
            vector::style::{DashPattern, StrokeAlign, StrokeCap, StrokeJoin},
        };

        check_registered_proto_node(
            dash_pattern::IDENTIFIER,
            "Dash Pattern",
            "Vector: Style",
            &["Lengths"],
            &[ranked_signature([list!(f64)], concrete!(Item<DashPattern>))],
            &[NodeInput::value(TaggedValue::Numbers(Vec::new()), true)],
        );

        let signatures = |parameters: &[(Type, Type)]| {
            [
                (item!(Graphic), concrete!(Item<Graphic>), false),
                (list!(Graphic), concrete!(List<Graphic>), true),
                (item!(Vector), concrete!(Item<Vector>), false),
                (list!(Vector), concrete!(List<Vector>), true),
            ]
            .map(|(content, output, is_list)| {
                ranked_signature(
                    std::iter::once(content).chain(parameters.iter().map(|(item, list)| {
                        if is_list { list.clone() } else { item.clone() }
                    })),
                    output,
                )
            })
        };
        let literal = |value| NodeInput::value(value, false);
        check_registered_proto_node(
            fill::IDENTIFIER,
            "Fill",
            "Vector: Style",
            &[
                "Content",
                "Paint",
                "Backup Color",
                "Backup Gradient",
                "Gradient Form",
                "Has Transform",
                "Transform",
            ],
            &signatures(&[
                (item!(Graphic), list!(Graphic)),
                (item!(Color), list!(Color)),
                (item!(Gradient), list!(Gradient)),
                (item!(GradientForm), list!(GradientForm)),
                (item!(bool), list!(bool)),
                (item!(DAffine2), list!(DAffine2)),
            ]),
            &[
                NodeInput::type_default(list!(Vector), true),
                literal(TaggedValue::Color(Color::BLACK)),
                literal(TaggedValue::Color(Color::BLACK.with_alpha(0.))),
                literal(TaggedValue::GradientRamp(GradientRamp::from(
                    Gradient::black_to_white(),
                ))),
                literal(TaggedValue::GradientForm(GradientForm::Linear)),
                literal(TaggedValue::Bool(false)),
                literal(TaggedValue::DAffine2(DAffine2::IDENTITY)),
            ],
        );
        let number = (item!(f64), list!(f64));
        check_registered_proto_node(
            stroke::IDENTIFIER,
            "Stroke",
            "Vector: Style",
            &[
                "Content",
                "Paint",
                "Weight",
                "Align",
                "Cap",
                "Join",
                "Miter Limit",
                "Dash Pattern",
                "Dash Offset",
            ],
            &signatures(&[
                (item!(Graphic), list!(Graphic)),
                number.clone(),
                (item!(StrokeAlign), list!(StrokeAlign)),
                (item!(StrokeCap), list!(StrokeCap)),
                (item!(StrokeJoin), list!(StrokeJoin)),
                number.clone(),
                (item!(DashPattern), list!(DashPattern)),
                number,
            ]),
            &[
                NodeInput::type_default(list!(Vector), true),
                literal(TaggedValue::Color(Color::BLACK)),
                literal(TaggedValue::Number(2.)),
                literal(TaggedValue::StrokeAlign(StrokeAlign::Center)),
                literal(TaggedValue::StrokeCap(StrokeCap::Butt)),
                literal(TaggedValue::StrokeJoin(StrokeJoin::Miter)),
                literal(TaggedValue::Number(4.)),
                literal(TaggedValue::DashPattern(Vec::new())),
                literal(TaggedValue::Number(0.)),
            ],
        );
    }

    #[test]
    fn at_gra_node_066_1_resolves_the_pinned_gradient_form_profiles() {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_math_nodes::gradient_form;
        use graphite_std::vector_types::{Gradient, GradientForm};

        let identifier = gradient_form::IDENTIFIER;
        let registered = registered_node(identifier.as_str()).expect("pinned Gradient Form");
        assert_eq!(registered.metadata.display_name, "Gradient Form");
        assert_eq!(registered.metadata.category, "Gradient");
        assert!(registered.metadata.context_features.is_empty());
        assert_eq!(registered.metadata.fields.len(), 2);
        assert_eq!(
            registered.metadata.fields[gradient_form::GradientFormInput::INDEX].name,
            "Gradient Form"
        );
        assert_eq!(
            registered.signatures.len(),
            2,
            "{:?}",
            registered.signatures
        );
        for signature in [
            ranked_signature(
                [item!(Gradient), item!(GradientForm)],
                concrete!(Item<Gradient>),
            ),
            ranked_signature(
                [list!(Gradient), list!(GradientForm)],
                concrete!(List<Gradient>),
            ),
        ] {
            assert!(
                registered.signatures.contains(&signature),
                "{:?}",
                registered.signatures
            );
        }
        let definition =
            resolve_proto_node_type(identifier.clone()).expect("pinned Gradient Form template");
        assert_eq!(
            definition.node_template.implementation,
            NodeTemplateImplementation::ProtoNode(identifier)
        );
        assert_eq!(
            definition.node_template.inputs[gradient_form::GradientFormInput::INDEX],
            NodeInput::value(TaggedValue::GradientForm(GradientForm::Linear), false)
        );
    }

    #[test]
    fn at_gra_node_212_1_resolves_the_pinned_gradient_value_profiles() {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_math_nodes::gradient_value;
        use graphite_std::vector_types::{Gradient, GradientRamp};

        let identifier = gradient_value::IDENTIFIER;
        let registered = registered_node(identifier.as_str()).expect("pinned Gradient Value");
        assert_eq!(registered.metadata.display_name, "Gradient Value");
        assert_eq!(registered.metadata.category, "Value");
        assert!(registered.metadata.context_features.is_empty());
        assert_eq!(registered.metadata.fields.len(), 2);
        assert_eq!(
            registered.metadata.fields[gradient_value::GradientInput::INDEX].name,
            "Gradient",
        );
        assert_eq!(
            registered.signatures,
            [
                ranked_signature([concrete!(()), item!(Gradient)], concrete!(Item<Gradient>)),
                ranked_signature([concrete!(()), list!(Gradient)], concrete!(List<Gradient>)),
            ],
        );
        let definition =
            resolve_proto_node_type(identifier.clone()).expect("pinned Gradient Value template");
        assert_eq!(
            definition.node_template.implementation,
            NodeTemplateImplementation::ProtoNode(identifier)
        );
        assert_eq!(
            definition.node_template.inputs.as_slice(),
            [
                NodeInput::value(TaggedValue::None, false),
                NodeInput::value(
                    TaggedValue::GradientRamp(GradientRamp::from(Gradient::black_to_white())),
                    false
                ),
            ],
        );
    }

    #[test]
    fn at_gra_node_257_1_resolves_the_pinned_spline_profiles() {
        use graphite_core_types::list::Item;
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_std::vector_nodes::spline;

        let identifier = spline::IDENTIFIER;
        let registered = registered_node(identifier.as_str()).expect("pinned Spline");
        assert_eq!(registered.metadata.display_name, "Spline");
        assert_eq!(registered.metadata.category, "Vector: Modifier");
        assert!(registered.metadata.context_features.is_empty());
        assert_eq!(
            registered
                .metadata
                .fields
                .iter()
                .map(|field| field.name)
                .collect::<Vec<_>>(),
            ["Content"]
        );
        let expected = [
            ranked_signature([item!(Graphic)], concrete!(Item<Graphic>)),
            ranked_signature([list!(Graphic)], concrete!(List<Graphic>)),
            ranked_signature([item!(Vector)], concrete!(Item<Vector>)),
            ranked_signature([list!(Vector)], concrete!(List<Vector>)),
        ];
        assert_eq!(registered.signatures, expected);
        let definition =
            resolve_proto_node_type(identifier.clone()).expect("pinned Spline editor definition");
        assert_eq!(
            definition.node_template.implementation,
            NodeTemplateImplementation::ProtoNode(identifier)
        );
        assert_eq!(
            definition.node_template.inputs,
            vec![NodeInput::type_default(list!(Graphic), true)]
        );
        assert_eq!(
            definition.node_template.call_argument,
            concrete!(Context<'static>)
        );
    }

    #[test]
    fn at_gra_node_161_1_preserves_the_pinned_brush_strokes_contract() {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_std::brush::{Stroke, brush_strokes};

        let identifier = brush_strokes::IDENTIFIER;
        assert_eq!(identifier.as_str(), "brush_nodes::BrushStrokesNode");
        let registered = registered_node(identifier.as_str()).expect("pinned Brush Strokes");
        assert_eq!(registered.metadata.display_name, "Brush Strokes");
        assert_eq!(registered.metadata.category, "Raster: Brush");
        assert!(registered.metadata.context_features.is_empty());
        assert_eq!(
            registered
                .metadata
                .fields
                .iter()
                .map(|field| field.name)
                .collect::<Vec<_>>(),
            ["Strokes", "Color", "Diameter", "Hardness", "Flow"],
        );
        assert_eq!(
            registered.signatures,
            [ranked_signature(
                [
                    list!(Stroke),
                    list!(Color),
                    item!(f64),
                    item!(f64),
                    item!(f64)
                ],
                concrete!(List<Graphic>),
            )]
        );
        let template = resolve_proto_node_type(identifier)
            .expect("source template")
            .default_node_template();
        assert_eq!(template.inputs.len(), 5);
        assert_eq!(
            template
                .inputs
                .iter()
                .skip(2)
                .map(NodeInput::as_value)
                .collect::<Vec<_>>(),
            [
                &TaggedValue::Number(40.),
                &TaggedValue::Number(0.),
                &TaggedValue::Number(100.)
            ]
            .map(Some),
        );
    }

    #[test]
    fn at_gra_node_152_1_registry_uses_original_canonical_metadata_and_input_symbol() {
        let identifier = invert::IDENTIFIER;
        assert_eq!(identifier.as_str(), "raster_nodes::adjustments::InvertNode");
        assert_eq!(invert::InputInput::NODE_IDENTIFIER, identifier);
        assert_eq!(invert::InputInput::INDEX, 0);
        let registered =
            registered_node(identifier.as_str()).expect("original native registry entry");
        assert_eq!(registered.metadata.display_name, "Invert");
        assert_eq!(registered.metadata.category, "Raster: Adjustment");
        assert_eq!(registered.metadata.properties, None);
        assert_eq!(registered.metadata.fields.len(), 1);
        let input = registered
            .metadata
            .fields
            .first()
            .expect("one primary input");
        assert_eq!(input.name, "Input");
        assert_eq!(
            input.default_type,
            Some(graphite_core_types::list!(Raster<CPU>))
        );
        assert!(matches!(
            input.widget_override,
            RegistryWidgetOverride::None
        ));
        assert!(matches!(input.value_source, RegistryValueSource::None));
        assert_eq!(input.default_colors, None);
    }

    #[test]
    fn at_gra_node_152_1_registry_has_all_six_original_native_signatures() {
        let registered =
            registered_node(invert::IDENTIFIER.as_str()).expect("native Invert signatures");
        let expected = HashSet::from([
            item_signature::<Raster<CPU>>(),
            list_signature::<Raster<CPU>>(),
            item_signature::<Color>(),
            list_signature::<Color>(),
            item_signature::<Gradient>(),
            list_signature::<Gradient>(),
        ]);
        assert_eq!(registered.signatures.len(), 6);
        let actual: HashSet<_> = registered.signatures.into_iter().collect();
        assert_eq!(actual.len(), 6);
        assert_eq!(actual, expected);
    }

    #[test]
    fn at_gra_node_152_1_registry_clones_are_independent_of_source_tables() {
        let source_identifier = invert::IDENTIFIER;
        let identifier = source_identifier.as_str();
        let before = registered_node(identifier).expect("source entry before owned mutation");
        let mut owned = registered_node(identifier).expect("independent owned entry");
        owned.metadata.fields.clear();
        owned.metadata.display_name = "owned clone only";
        owned.signatures.clear();
        let after = registered_node(identifier).expect("source entry after owned mutation");
        assert_eq!(
            format!("{:?}", before.metadata),
            format!("{:?}", after.metadata)
        );
        assert_eq!(before.signatures, after.signatures);
        assert_eq!(after.metadata.fields.len(), 1);
        assert_eq!(after.signatures.len(), 6);
    }

    #[test]
    fn at_gra_node_152_1_missing_identifier_does_not_mutate_original_tables() {
        let metadata_keys: HashSet<_> = NODE_METADATA
            .lock()
            .expect("source metadata is not poisoned")
            .keys()
            .cloned()
            .collect();
        let constructor_keys: HashSet<_> = NODE_REGISTRY
            .lock()
            .expect("source constructors are not poisoned")
            .keys()
            .cloned()
            .collect();
        let before = registered_node(invert::IDENTIFIER.as_str())
            .expect("source entry before missing lookup");
        for identifier in ["graphics_core::missing_original_node", "Invert"] {
            assert!(matches!(
                registered_node(identifier),
                Err(RegistryError::MissingSourceNode)
            ));
        }
        let metadata_after: HashSet<_> = NODE_METADATA
            .lock()
            .expect("source metadata remains unpoisoned")
            .keys()
            .cloned()
            .collect();
        let constructors_after: HashSet<_> = NODE_REGISTRY
            .lock()
            .expect("source constructors remain unpoisoned")
            .keys()
            .cloned()
            .collect();
        assert_eq!(metadata_after, metadata_keys);
        assert_eq!(constructors_after, constructor_keys);
        let after = registered_node(invert::IDENTIFIER.as_str())
            .expect("source entry after missing lookup");
        assert_eq!(
            format!("{:?}", before.metadata),
            format!("{:?}", after.metadata)
        );
        assert_eq!(before.signatures, after.signatures);
    }

    #[test]
    fn at_gra_node_162_1_preserves_the_pinned_combine_channels_ports() {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_raster_nodes::std_nodes::combine_channels;

        let identifier = combine_channels::IDENTIFIER;
        assert_eq!(
            identifier.as_str(),
            "raster_nodes::std_nodes::CombineChannelsNode"
        );
        assert_eq!(
            [
                combine_channels::RedInput::INDEX,
                combine_channels::GreenInput::INDEX,
                combine_channels::BlueInput::INDEX,
                combine_channels::AlphaInput::INDEX,
            ],
            [1, 2, 3, 4]
        );
        let registered = registered_node(identifier.as_str()).expect("native source registration");
        assert_eq!(registered.metadata.display_name, "Combine Channels");
        assert_eq!(registered.metadata.category, "Raster: Channels");
        assert!(registered.metadata.context_features.is_empty());
        let definition = resolve_proto_node_type(identifier).expect("pinned definition");
        let template = definition.default_node_template();
        let [primary, channels @ ..] = template.inputs.as_slice() else {
            panic!("reserved primary port and RGBA channels");
        };
        assert_eq!(*primary, NodeInput::value(TaggedValue::None, false));
        assert_eq!(
            channels,
            std::array::from_fn::<_, 4, _>(|_| NodeInput::type_default(item!(Raster<CPU>), true))
        );
        assert_eq!(
            template
                .input_metadata
                .iter()
                .skip(1)
                .map(|input| input.persistent_metadata.input_name.as_str())
                .collect::<Vec<_>>(),
            ["Red", "Green", "Blue", "Alpha"]
        );
        let id = NodeId(1);
        let graph_for_inputs = |template: graphite_editor::messages::portfolio::document::utility_types::network_interface::NodeTemplate| {
            graphite_graph_craft::document::NodeNetwork {
                nodes: [(id, template.into_parts().0)].into_iter().collect(),
                exports: vec![NodeInput::node(id, 0)],
                ..Default::default()
            }
        };
        let allowed = [concrete!(Raster<CPU>)];
        let actual = crate::evaluate::typecheck_detached_ranked_network(
            graph_for_inputs(template),
            &allowed,
            "Combine Channels must return a CPU raster.",
        )
        .expect("original scalar CPU constructor");
        assert_eq!(actual.output.nested_type(), &item!(Raster<CPU>));
        let invalid = definition.node_template_input_override([
            None,
            Some(NodeInput::value(TaggedValue::DVec2(DVec2::ONE), true)),
        ]);
        assert!(
            crate::evaluate::typecheck_detached_ranked_network(
                graph_for_inputs(invalid),
                &allowed,
                "Combine Channels must return a CPU raster.",
            )
            .is_err()
        );
    }

    #[test]
    fn at_gra_node_163_1_registry_uses_the_source_extract_channel_enum() {
        use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;
        use graphite_raster_nodes::adjustments::{RedGreenBlueAlpha, extract_channel};

        let identifier = extract_channel::IDENTIFIER;
        assert_eq!(
            identifier.as_str(),
            "raster_nodes::adjustments::ExtractChannelNode"
        );
        assert_eq!(extract_channel::InputInput::INDEX, 0);
        assert_eq!(extract_channel::ChannelInput::INDEX, 1);
        let registered = registered_node(identifier.as_str()).expect("original Extract Channel");
        assert_eq!(registered.metadata.display_name, "Extract Channel");
        assert_eq!(registered.metadata.category, "Raster: Channels");
        assert!(registered.metadata.context_features.is_empty());
        assert_eq!(registered.signatures.len(), 6);
        let definition = resolve_proto_node_type(identifier).expect("pinned source definition");
        let template = definition.default_node_template();
        assert_eq!(
            template.inputs,
            [
                NodeInput::type_default(list!(Raster<CPU>), true),
                NodeInput::value(
                    TaggedValue::RedGreenBlueAlpha(RedGreenBlueAlpha::Red),
                    false
                ),
            ]
        );
    }

    #[test]
    fn at_gra_node_164_1_registry_uses_original_make_opaque_metadata_and_input() {
        let identifier = make_opaque::IDENTIFIER;
        assert_eq!(
            identifier.as_str(),
            "raster_nodes::adjustments::MakeOpaqueNode"
        );
        assert_eq!(make_opaque::InputInput::NODE_IDENTIFIER, identifier);
        assert_eq!(make_opaque::InputInput::INDEX, 0);
        let registered =
            registered_node(identifier.as_str()).expect("original native Make Opaque entry");
        assert_eq!(registered.metadata.display_name, "Make Opaque");
        assert_eq!(registered.metadata.category, "Raster: Channels");
        assert_eq!(registered.metadata.properties, None);
        assert!(registered.metadata.context_features.is_empty());
        assert!(!registered.metadata.memoize);
        assert!(!registered.metadata.inject_scope);
        assert_eq!(registered.metadata.fields.len(), 1);
        let input = registered
            .metadata
            .fields
            .first()
            .expect("one original Input field");
        assert_eq!(input.name, "Input");
        // Raw metadata reflects #[expose]; node_inputs separately exposes typed
        // primary inputs when constructing the editor document template.
        assert!(!input.exposed);
        assert!(!input.hidden);
        assert_eq!(
            input.default_type,
            Some(graphite_core_types::list!(Raster<CPU>))
        );
        assert!(matches!(
            input.widget_override,
            RegistryWidgetOverride::None
        ));
        assert!(matches!(input.value_source, RegistryValueSource::None));
        assert_eq!(input.default_colors, None);
    }

    #[test]
    fn at_gra_node_164_1_registry_has_all_six_raw_original_make_opaque_signatures() {
        let registered = registered_node(make_opaque::IDENTIFIER.as_str())
            .expect("native Make Opaque signatures");
        let expected = HashSet::from([
            item_signature::<Raster<CPU>>(),
            list_signature::<Raster<CPU>>(),
            item_signature::<Color>(),
            list_signature::<Color>(),
            item_signature::<Gradient>(),
            list_signature::<Gradient>(),
        ]);
        assert_eq!(registered.signatures.len(), 6);
        let actual: HashSet<_> = registered.signatures.into_iter().collect();
        assert_eq!(actual.len(), 6);
        assert_eq!(actual, expected);
    }

    #[test]
    fn at_gra_node_164_1_registry_clone_and_missing_labels_preserve_source_entry() {
        let source_identifier = make_opaque::IDENTIFIER;
        let identifier = source_identifier.as_str();
        let before = registered_node(identifier).expect("original Make Opaque source entry");
        let mut owned = registered_node(identifier).expect("owned registry projection");
        owned.metadata.display_name = "only a projected clone";
        owned.metadata.fields.clear();
        owned.signatures.clear();
        for identifier in [
            "Make Opaque",
            "make_opaque",
            "graphics_core::missing_make_opaque",
        ] {
            assert!(matches!(
                registered_node(identifier),
                Err(RegistryError::MissingSourceNode)
            ));
        }
        let after = registered_node(identifier).expect("unchanged original Make Opaque entry");
        assert_eq!(
            format!("{:?}", before.metadata),
            format!("{:?}", after.metadata)
        );
        assert_eq!(before.signatures, after.signatures);
        assert_eq!(after.metadata.fields.len(), 1);
        assert_eq!(after.signatures.len(), 6);
    }
    #[test]
    fn at_gra_node_164_1_std_native_gpu_absence_preserves_original_registry() {
        let source_identifier = make_opaque::IDENTIFIER;
        let identifier = source_identifier.as_str();
        let before = registered_node(identifier).expect("original native Make Opaque entry");
        let metadata_keys: HashSet<_> = NODE_METADATA
            .lock()
            .expect("source metadata is not poisoned")
            .keys()
            .cloned()
            .collect();
        let constructor_keys: HashSet<_> = NODE_REGISTRY
            .lock()
            .expect("source constructors are not poisoned")
            .keys()
            .cloned()
            .collect();
        // The original macro gates this separate module behind shader-nodes;
        // the admitted native dependency uses only default, serde, and std.
        assert!(matches!(
            registered_node(
                "raster_nodes::adjustments::make_opaque_shader_node::MakeOpaqueShaderNodeNode"
            ),
            Err(RegistryError::MissingSourceNode)
        ));
        let after = registered_node(identifier).expect("native entry remains addressable");
        assert_eq!(identifier, "raster_nodes::adjustments::MakeOpaqueNode");
        assert_eq!(after.metadata.display_name, "Make Opaque");
        assert_eq!(after.metadata.category, "Raster: Channels");
        assert_eq!(
            format!("{:?}", before.metadata),
            format!("{:?}", after.metadata)
        );
        assert_eq!(before.signatures, after.signatures);
        let expected = HashSet::from([
            item_signature::<Raster<CPU>>(),
            list_signature::<Raster<CPU>>(),
            item_signature::<Color>(),
            list_signature::<Color>(),
            item_signature::<Gradient>(),
            list_signature::<Gradient>(),
        ]);
        assert_eq!(after.signatures.len(), 6);
        assert_eq!(
            after.signatures.into_iter().collect::<HashSet<_>>(),
            expected
        );
        let metadata_after: HashSet<_> = NODE_METADATA
            .lock()
            .expect("source metadata remains unpoisoned")
            .keys()
            .cloned()
            .collect();
        let constructors_after: HashSet<_> = NODE_REGISTRY
            .lock()
            .expect("source constructors remain unpoisoned")
            .keys()
            .cloned()
            .collect();
        assert_eq!(metadata_after, metadata_keys);
        assert_eq!(constructors_after, constructor_keys);
    }

    fn mix_item_signature<T: 'static>() -> NodeIOTypes {
        NodeIOTypes::new(
            concrete!(Context<'static>),
            Type::Future(Box::new(concrete!(Item<T>))),
            vec![
                fn_type_fut!(Context<'static>, Item<T>),
                fn_type_fut!(Context<'static>, Item<T>),
                fn_type_fut!(
                    Context<'static>,
                    Item<graphite_core_types::blending::BlendMode>
                ),
                fn_type_fut!(Context<'static>, Item<f64>),
            ],
        )
    }

    fn mix_list_signature<T: 'static>() -> NodeIOTypes {
        NodeIOTypes::new(
            concrete!(Context<'static>),
            Type::Future(Box::new(concrete!(List<T>))),
            vec![
                fn_type_fut!(Context<'static>, List<T>),
                fn_type_fut!(Context<'static>, List<T>),
                fn_type_fut!(
                    Context<'static>,
                    List<graphite_core_types::blending::BlendMode>
                ),
                fn_type_fut!(Context<'static>, List<f64>),
            ],
        )
    }

    #[test]
    fn at_gra_node_143_1_mix_original_identifier_ports_and_metadata() {
        use graphite_raster_nodes::blending_nodes::mix;
        let identifier = mix::IDENTIFIER;
        assert_eq!(identifier.as_str(), "raster_nodes::blending_nodes::MixNode");
        assert_eq!(mix::OverInput::NODE_IDENTIFIER, identifier);
        assert_eq!(mix::UnderInput::NODE_IDENTIFIER, identifier);
        assert_eq!(mix::BlendModeInput::NODE_IDENTIFIER, identifier);
        assert_eq!(mix::OpacityInput::NODE_IDENTIFIER, identifier);
        assert_eq!(mix::OverInput::INDEX, 0);
        assert_eq!(mix::UnderInput::INDEX, 1);
        assert_eq!(mix::BlendModeInput::INDEX, 2);
        assert_eq!(mix::OpacityInput::INDEX, 3);
        let registered = registered_node(identifier.as_str()).expect("original native Mix entry");
        assert_eq!(registered.metadata.display_name, "Mix");
        assert_eq!(registered.metadata.category, "Raster");
        assert_eq!(registered.metadata.properties, None);
        assert_eq!(registered.metadata.fields.len(), 4);
        assert_eq!(
            registered
                .metadata
                .fields
                .iter()
                .map(|field| field.name)
                .collect::<Vec<_>>(),
            ["Over", "Under", "Blend Mode", "Opacity"]
        );
    }

    #[test]
    fn at_gra_node_143_1_mix_registry_has_exact_six_four_port_signatures() {
        use graphite_raster_nodes::blending_nodes::mix;
        let registered = registered_node(mix::IDENTIFIER.as_str()).expect("native Mix signatures");
        let expected = HashSet::from([
            mix_item_signature::<Raster<CPU>>(),
            mix_list_signature::<Raster<CPU>>(),
            mix_item_signature::<Color>(),
            mix_list_signature::<Color>(),
            mix_item_signature::<Gradient>(),
            mix_list_signature::<Gradient>(),
        ]);
        assert_eq!(registered.signatures.len(), 6);
        let actual: HashSet<_> = registered.signatures.into_iter().collect();
        assert_eq!(actual.len(), 6);
        assert_eq!(actual, expected);
    }

    #[test]
    fn at_gra_node_143_1_mix_lookup_does_not_rebind_display_names_or_mutate_source() {
        use graphite_raster_nodes::blending_nodes::mix;
        let source_identifier = mix::IDENTIFIER;
        let identifier = source_identifier.as_str();
        let before = registered_node(identifier).expect("original source Mix entry");
        let mut owned = registered_node(identifier).expect("owned Mix projection");
        owned.metadata.fields.clear();
        owned.signatures.clear();
        for name in ["Mix", "mix", "graphics_core::missing_mix"] {
            assert!(matches!(
                registered_node(name),
                Err(RegistryError::MissingSourceNode)
            ));
        }
        let after = registered_node(identifier).expect("unchanged source Mix entry");
        assert_eq!(
            format!("{:?}", before.metadata),
            format!("{:?}", after.metadata)
        );
        assert_eq!(before.signatures, after.signatures);
    }

    #[test]
    fn at_gra_node_143_1_mix_raw_fields_preserve_source_defaults_exposure_and_numeric_settings() {
        use graphite_core_types::blending::BlendMode;
        use graphite_raster_nodes::blending_nodes::mix;

        let registered =
            registered_node(mix::IDENTIFIER.as_str()).expect("actual native Mix metadata");
        let fields = &registered.metadata.fields;
        assert_eq!(fields.len(), 4);
        let expected = [
            ("Over", graphite_core_types::list!(Raster<CPU>), false),
            ("Under", concrete!(Raster<CPU>), true),
            ("Blend Mode", graphite_core_types::item!(BlendMode), false),
            ("Opacity", concrete!(f64), false),
        ];
        for (field, (name, default_type, exposed)) in fields.iter().zip(expected) {
            assert_eq!(field.name, name);
            assert_eq!(field.default_type, Some(default_type), "{name}");
            assert_eq!(field.exposed, exposed, "{name}");
            assert!(!field.hidden, "{name}");
            assert_eq!(field.description, "", "{name}");
            assert!(
                matches!(field.widget_override, RegistryWidgetOverride::None),
                "{name}"
            );
            assert_eq!(field.default_colors, None, "{name}");
            assert_eq!(field.number_soft_min, None, "{name}");
            assert_eq!(field.number_soft_max, None, "{name}");
            assert_eq!(field.number_display_decimal_places, None, "{name}");
            assert_eq!(field.number_step, None, "{name}");
            assert!(!field.multiline, "{name}");
            assert!(!field.progression, "{name}");
            if name == "Opacity" {
                assert!(matches!(
                    field.value_source,
                    RegistryValueSource::Default("100.")
                ));
                assert_eq!(field.number_hard_min, Some(0.));
                assert_eq!(field.number_hard_max, Some(100.));
                assert!(field.number_mode_range);
                assert_eq!(field.unit, Some("%"));
            } else {
                assert!(
                    matches!(field.value_source, RegistryValueSource::None),
                    "{name}"
                );
                assert_eq!(field.number_hard_min, None, "{name}");
                assert_eq!(field.number_hard_max, None, "{name}");
                assert!(!field.number_mode_range, "{name}");
                assert_eq!(field.unit, None, "{name}");
            }
        }
    }

    fn black_and_white_item_signature<T: 'static>() -> NodeIOTypes {
        NodeIOTypes::new(
            concrete!(Context<'static>),
            Type::Future(Box::new(concrete!(Item<T>))),
            vec![
                fn_type_fut!(Context<'static>, Item<T>),
                fn_type_fut!(Context<'static>, Item<bool>),
                fn_type_fut!(Context<'static>, Item<Color>),
                fn_type_fut!(Context<'static>, Item<f64>),
                fn_type_fut!(Context<'static>, Item<f64>),
                fn_type_fut!(Context<'static>, Item<f64>),
                fn_type_fut!(Context<'static>, Item<f64>),
                fn_type_fut!(Context<'static>, Item<f64>),
                fn_type_fut!(Context<'static>, Item<f64>),
            ],
        )
    }

    fn black_and_white_list_signature<T: 'static>() -> NodeIOTypes {
        NodeIOTypes::new(
            concrete!(Context<'static>),
            Type::Future(Box::new(concrete!(List<T>))),
            vec![
                fn_type_fut!(Context<'static>, List<T>),
                fn_type_fut!(Context<'static>, List<bool>),
                fn_type_fut!(Context<'static>, List<Color>),
                fn_type_fut!(Context<'static>, List<f64>),
                fn_type_fut!(Context<'static>, List<f64>),
                fn_type_fut!(Context<'static>, List<f64>),
                fn_type_fut!(Context<'static>, List<f64>),
                fn_type_fut!(Context<'static>, List<f64>),
                fn_type_fut!(Context<'static>, List<f64>),
            ],
        )
    }

    #[test]
    fn at_gra_node_144_1_black_and_white_original_identifier_ports_and_metadata() {
        use graphite_raster_nodes::adjustments::black_and_white;

        let identifier = black_and_white::IDENTIFIER;
        assert_eq!(
            identifier.as_str(),
            "raster_nodes::adjustments::BlackAndWhiteNode"
        );
        let ports = [
            (
                black_and_white::ImageInput::NODE_IDENTIFIER,
                black_and_white::ImageInput::INDEX,
            ),
            (
                black_and_white::UseTintInput::NODE_IDENTIFIER,
                black_and_white::UseTintInput::INDEX,
            ),
            (
                black_and_white::TintInput::NODE_IDENTIFIER,
                black_and_white::TintInput::INDEX,
            ),
            (
                black_and_white::RedsInput::NODE_IDENTIFIER,
                black_and_white::RedsInput::INDEX,
            ),
            (
                black_and_white::YellowsInput::NODE_IDENTIFIER,
                black_and_white::YellowsInput::INDEX,
            ),
            (
                black_and_white::GreensInput::NODE_IDENTIFIER,
                black_and_white::GreensInput::INDEX,
            ),
            (
                black_and_white::CyansInput::NODE_IDENTIFIER,
                black_and_white::CyansInput::INDEX,
            ),
            (
                black_and_white::BluesInput::NODE_IDENTIFIER,
                black_and_white::BluesInput::INDEX,
            ),
            (
                black_and_white::MagentasInput::NODE_IDENTIFIER,
                black_and_white::MagentasInput::INDEX,
            ),
        ];
        for (expected_index, (port_identifier, actual_index)) in ports.into_iter().enumerate() {
            assert_eq!(port_identifier, identifier);
            assert_eq!(actual_index, expected_index);
        }
        let registered =
            registered_node(identifier.as_str()).expect("original Black & White entry");
        assert_eq!(registered.metadata.display_name, "Black & White");
        assert_eq!(registered.metadata.category, "Raster: Adjustment");
        assert_eq!(registered.metadata.description, "");
        assert_eq!(
            registered.metadata.properties,
            Some("black_and_white_properties")
        );
        assert!(registered.metadata.context_features.is_empty());
        assert!(!registered.metadata.memoize);
        assert!(!registered.metadata.inject_scope);
        assert_eq!(registered.metadata.fields.len(), 9);
        assert_eq!(
            registered
                .metadata
                .fields
                .iter()
                .map(|field| field.name)
                .collect::<Vec<_>>(),
            [
                "Image", "Use Tint", "Tint", "Reds", "Yellows", "Greens", "Cyans", "Blues",
                "Magentas"
            ]
        );
    }

    #[test]
    fn at_gra_node_144_1_black_and_white_registry_has_exact_six_nine_port_signatures() {
        use graphite_raster_nodes::adjustments::black_and_white;

        let registered = registered_node(black_and_white::IDENTIFIER.as_str())
            .expect("native Black & White signatures");
        let expected = HashSet::from([
            black_and_white_item_signature::<Raster<CPU>>(),
            black_and_white_list_signature::<Raster<CPU>>(),
            black_and_white_item_signature::<Color>(),
            black_and_white_list_signature::<Color>(),
            black_and_white_item_signature::<Gradient>(),
            black_and_white_list_signature::<Gradient>(),
        ]);
        assert_eq!(registered.signatures.len(), 6);
        let actual: HashSet<_> = registered.signatures.into_iter().collect();
        assert_eq!(actual.len(), 6);
        assert_eq!(actual, expected);
    }

    #[test]
    fn at_gra_node_144_1_black_and_white_raw_defaults_and_numeric_settings() {
        use graphite_raster_nodes::adjustments::black_and_white;

        let registered = registered_node(black_and_white::IDENTIFIER.as_str())
            .expect("raw Black & White metadata");
        let expected = [
            (
                "Image",
                graphite_core_types::list!(Raster<CPU>),
                None,
                false,
            ),
            ("Use Tint", graphite_core_types::item!(bool), None, false),
            ("Tint", concrete!(Color), Some("#e1d3b3"), false),
            ("Reds", concrete!(f64), Some("40."), true),
            ("Yellows", concrete!(f64), Some("60."), true),
            ("Greens", concrete!(f64), Some("40."), true),
            ("Cyans", concrete!(f64), Some("60."), true),
            ("Blues", concrete!(f64), Some("20."), true),
            ("Magentas", concrete!(f64), Some("80."), true),
        ];
        assert_eq!(registered.metadata.fields.len(), expected.len());
        for (field, (name, default_type, default_value, numeric)) in
            registered.metadata.fields.iter().zip(expected)
        {
            assert_eq!(field.name, name);
            assert_eq!(field.default_type, Some(default_type), "{name}");
            assert!(!field.exposed, "{name}");
            assert!(!field.hidden, "{name}");
            assert_eq!(field.description, "", "{name}");
            assert!(
                matches!(field.widget_override, RegistryWidgetOverride::None),
                "{name}"
            );
            assert!(
                match (default_value, &field.value_source) {
                    (None, RegistryValueSource::None) => true,
                    (Some(expected), RegistryValueSource::Default(actual)) => *actual == expected,
                    _ => false,
                },
                "unexpected raw value source for {name}: {:?}",
                field.value_source
            );
            assert_eq!(field.default_colors, None, "{name}");
            assert_eq!(field.number_soft_min, numeric.then_some(-200.), "{name}");
            assert_eq!(field.number_soft_max, numeric.then_some(300.), "{name}");
            assert_eq!(field.number_hard_min, None, "{name}");
            assert_eq!(field.number_hard_max, None, "{name}");
            assert_eq!(field.number_mode_range, numeric, "{name}");
            assert_eq!(field.unit, numeric.then_some("%"), "{name}");
            assert_eq!(field.number_display_decimal_places, None, "{name}");
            assert_eq!(field.number_step, None, "{name}");
            assert!(!field.multiline, "{name}");
            assert!(!field.progression, "{name}");
        }
    }

    #[test]
    fn at_gra_node_144_1_black_and_white_missing_labels_and_clones_preserve_source_tables() {
        use graphite_raster_nodes::adjustments::black_and_white;

        let identifier = black_and_white::IDENTIFIER;
        let metadata_keys: HashSet<_> = NODE_METADATA
            .lock()
            .expect("source metadata")
            .keys()
            .cloned()
            .collect();
        let constructor_keys: HashSet<_> = NODE_REGISTRY
            .lock()
            .expect("source constructors")
            .keys()
            .cloned()
            .collect();
        let before = registered_node(identifier.as_str()).expect("original source entry");
        let mut owned = registered_node(identifier.as_str()).expect("owned projection");
        owned.metadata.display_name = "owned projection only";
        owned.metadata.fields.clear();
        owned.signatures.clear();
        for name in [
            "Black & White",
            "black_and_white",
            "graphics_core::missing_black_and_white",
        ] {
            assert!(matches!(
                registered_node(name),
                Err(RegistryError::MissingSourceNode)
            ));
        }
        let after =
            registered_node(identifier.as_str()).expect("original entry after missing lookup");
        assert_eq!(
            format!("{:?}", before.metadata),
            format!("{:?}", after.metadata)
        );
        assert_eq!(before.signatures, after.signatures);
        assert_eq!(after.metadata.fields.len(), 9);
        assert_eq!(after.signatures.len(), 6);
        let metadata_after: HashSet<_> = NODE_METADATA
            .lock()
            .expect("source metadata")
            .keys()
            .cloned()
            .collect();
        let constructors_after: HashSet<_> = NODE_REGISTRY
            .lock()
            .expect("source constructors")
            .keys()
            .cloned()
            .collect();
        assert_eq!(metadata_after, metadata_keys);
        assert_eq!(constructors_after, constructor_keys);
    }

    fn brightness_contrast_item_signature<T: 'static>() -> NodeIOTypes {
        NodeIOTypes::new(
            concrete!(Context<'static>),
            Type::Future(Box::new(concrete!(Item<T>))),
            vec![
                fn_type_fut!(Context<'static>, Item<T>),
                fn_type_fut!(Context<'static>, Item<f64>),
                fn_type_fut!(Context<'static>, Item<f64>),
                fn_type_fut!(Context<'static>, Item<bool>),
                fn_type_fut!(Context<'static>, Item<f64>),
            ],
        )
    }

    fn brightness_contrast_list_signature<T: 'static>() -> NodeIOTypes {
        NodeIOTypes::new(
            concrete!(Context<'static>),
            Type::Future(Box::new(concrete!(List<T>))),
            vec![
                fn_type_fut!(Context<'static>, List<T>),
                fn_type_fut!(Context<'static>, List<f64>),
                fn_type_fut!(Context<'static>, List<f64>),
                fn_type_fut!(Context<'static>, List<bool>),
                fn_type_fut!(Context<'static>, List<f64>),
            ],
        )
    }

    #[test]
    fn at_gra_node_145_1_brightness_contrast_original_identifier_ports_and_metadata() {
        use graphite_raster_nodes::adjustments::brightness_contrast;

        let identifier = brightness_contrast::IDENTIFIER;
        assert_eq!(
            identifier.as_str(),
            "raster_nodes::adjustments::BrightnessContrastNode"
        );
        let ports = [
            (
                brightness_contrast::InputInput::NODE_IDENTIFIER,
                brightness_contrast::InputInput::INDEX,
            ),
            (
                brightness_contrast::BrightnessInput::NODE_IDENTIFIER,
                brightness_contrast::BrightnessInput::INDEX,
            ),
            (
                brightness_contrast::ContrastInput::NODE_IDENTIFIER,
                brightness_contrast::ContrastInput::INDEX,
            ),
            (
                brightness_contrast::UseClassicInput::NODE_IDENTIFIER,
                brightness_contrast::UseClassicInput::INDEX,
            ),
            (
                brightness_contrast::ClassicPivotInput::NODE_IDENTIFIER,
                brightness_contrast::ClassicPivotInput::INDEX,
            ),
        ];
        for (expected_index, (port_identifier, actual_index)) in ports.into_iter().enumerate() {
            assert_eq!(port_identifier, identifier);
            assert_eq!(actual_index, expected_index);
        }
        let registered =
            registered_node(identifier.as_str()).expect("original Brightness/Contrast entry");
        assert_eq!(registered.metadata.display_name, "Brightness/Contrast");
        assert_eq!(registered.metadata.category, "Raster: Adjustment");
        assert_eq!(registered.metadata.description, "");
        assert_eq!(
            registered.metadata.properties,
            Some("brightness_contrast_properties")
        );
        assert!(registered.metadata.context_features.is_empty());
        assert!(!registered.metadata.memoize);
        assert!(!registered.metadata.inject_scope);
        assert_eq!(
            registered
                .metadata
                .fields
                .iter()
                .map(|field| field.name)
                .collect::<Vec<_>>(),
            [
                "Input",
                "Brightness",
                "Contrast",
                "Use Classic",
                "Classic Pivot"
            ]
        );
    }

    #[test]
    fn at_gra_node_145_1_brightness_contrast_registry_has_exact_six_five_port_signatures() {
        use graphite_raster_nodes::adjustments::brightness_contrast;

        let registered = registered_node(brightness_contrast::IDENTIFIER.as_str())
            .expect("native Brightness/Contrast signatures");
        let expected = HashSet::from([
            brightness_contrast_item_signature::<Raster<CPU>>(),
            brightness_contrast_list_signature::<Raster<CPU>>(),
            brightness_contrast_item_signature::<Color>(),
            brightness_contrast_list_signature::<Color>(),
            brightness_contrast_item_signature::<Gradient>(),
            brightness_contrast_list_signature::<Gradient>(),
        ]);
        assert_eq!(registered.signatures.len(), 6);
        let actual: HashSet<_> = registered.signatures.into_iter().collect();
        assert_eq!(actual.len(), 6);
        assert_eq!(actual, expected);
    }

    #[test]
    fn at_gra_node_145_1_brightness_contrast_raw_defaults_and_numeric_settings() {
        use graphite_raster_nodes::adjustments::brightness_contrast;

        let registered = registered_node(brightness_contrast::IDENTIFIER.as_str())
            .expect("raw Brightness/Contrast metadata");
        let expected = [
            ("Input", graphite_core_types::list!(Raster<CPU>), None),
            ("Brightness", graphite_core_types::item!(f64), None),
            ("Contrast", graphite_core_types::item!(f64), None),
            ("Use Classic", graphite_core_types::item!(bool), None),
            ("Classic Pivot", concrete!(f64), Some("127.")),
        ];
        assert_eq!(registered.metadata.fields.len(), expected.len());
        for (field, (name, default_type, default_value)) in
            registered.metadata.fields.iter().zip(expected)
        {
            assert_eq!(field.name, name);
            assert_eq!(field.default_type, Some(default_type), "{name}");
            assert!(!field.exposed, "{name}");
            assert!(!field.hidden, "{name}");
            assert_eq!(field.description, "", "{name}");
            assert!(
                matches!(field.widget_override, RegistryWidgetOverride::None),
                "{name}"
            );
            assert!(
                match (default_value, &field.value_source) {
                    (None, RegistryValueSource::None) => true,
                    (Some(expected), RegistryValueSource::Default(actual)) => *actual == expected,
                    _ => false,
                },
                "unexpected raw value source for {name}: {:?}",
                field.value_source
            );
            let (hard_min, hard_max, soft_min, soft_max, range, unit) = match name {
                "Brightness" => (Some(-150.), Some(150.), None, None, true, Some("%")),
                "Contrast" => (Some(-100.), Some(100.), None, None, true, Some("%")),
                "Classic Pivot" => (None, None, Some(0.), Some(255.), true, None),
                _ => (None, None, None, None, false, None),
            };
            assert_eq!(field.number_hard_min, hard_min, "{name}");
            assert_eq!(field.number_hard_max, hard_max, "{name}");
            assert_eq!(field.number_soft_min, soft_min, "{name}");
            assert_eq!(field.number_soft_max, soft_max, "{name}");
            assert_eq!(field.number_mode_range, range, "{name}");
            assert_eq!(field.unit, unit, "{name}");
            assert_eq!(field.default_colors, None, "{name}");
            assert_eq!(field.number_display_decimal_places, None, "{name}");
            assert_eq!(field.number_step, None, "{name}");
            assert!(!field.multiline, "{name}");
            assert!(!field.progression, "{name}");
        }
    }

    #[test]
    fn at_gra_node_145_1_brightness_contrast_rejects_display_names_without_mutating_tables() {
        use graphite_raster_nodes::adjustments::brightness_contrast;

        let identifier = brightness_contrast::IDENTIFIER;
        let metadata_keys: HashSet<_> = NODE_METADATA
            .lock()
            .expect("source metadata")
            .keys()
            .cloned()
            .collect();
        let constructor_keys: HashSet<_> = NODE_REGISTRY
            .lock()
            .expect("source constructors")
            .keys()
            .cloned()
            .collect();
        let before = registered_node(identifier.as_str()).expect("original source entry");
        let mut owned = registered_node(identifier.as_str()).expect("owned projection");
        owned.metadata.display_name = "owned projection only";
        owned.metadata.fields.clear();
        owned.signatures.clear();
        for name in [
            "Brightness/Contrast",
            "brightness_contrast",
            "graphics_core::missing_brightness_contrast",
        ] {
            assert!(matches!(
                registered_node(name),
                Err(RegistryError::MissingSourceNode)
            ));
        }
        let after =
            registered_node(identifier.as_str()).expect("original entry after missing lookup");
        assert_eq!(
            format!("{:?}", before.metadata),
            format!("{:?}", after.metadata)
        );
        assert_eq!(before.signatures, after.signatures);
        let metadata_after: HashSet<_> = NODE_METADATA
            .lock()
            .expect("source metadata")
            .keys()
            .cloned()
            .collect();
        let constructors_after: HashSet<_> = NODE_REGISTRY
            .lock()
            .expect("source constructors")
            .keys()
            .cloned()
            .collect();
        assert_eq!(metadata_after, metadata_keys);
        assert_eq!(constructors_after, constructor_keys);
    }
}
