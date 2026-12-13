use std::{
    collections::{BTreeMap, HashMap},
    fmt,
    future::Future,
    ops::Sub,
    panic::AssertUnwindSafe,
    sync::Arc,
};

use futures::FutureExt as _;
use graphite_core_types::{
    Color, Context, Node, Type,
    list::{Item, List, NodeIdPath},
    ops::Convert as _,
    render_complexity::RenderComplexity as _,
};
use graphite_glam::{DAffine2, DVec2, UVec2};
use graphite_graph_craft::{
    application_io::{
        PlatformApplicationIo, PlatformEditorApi,
        resource::{
            HashMapResourceStorage, LoadResource, Resource, ResourceFuture, ResourceHash,
            ResourceId, ResourceStorage,
        },
    },
    document::{
        DocumentNode, DocumentNodeImplementation, NodeId, NodeInput, NodeNetwork,
        value::{RenderOutput, RenderOutputType, TaggedValue},
    },
    graphene_compiler::{Compiler, Executor},
    proto::{GraphErrors, ProtoNetwork, TypingContext},
};
use graphite_interpreted_executor::{
    dynamic_executor::{DynamicExecutor, NodeTypes},
    node_registry::NODE_REGISTRY,
};
use graphite_math_nodes::{NthRoot, SafeDivide};
use graphite_raster_types::Raster;
use graphite_std::{
    ATTR_EDITOR_LAYER_PATH, ATTR_TRANSFORM, Artboard, Graphic, Vector,
    application_io::{ApplicationIo as _, ExportFormat, GetEditorPreferences, RenderConfig},
    bounds::RenderBoundingBox,
    brush::{BrushCache, Stroke, basic_brush::basic_brush, brush_strokes},
    memo::IORecord,
    platform_application_io::{decode_image, editor_api, resource},
    render_cache::TILE_SIZE,
    renderer::{
        Render as _, RenderParams, RenderSvgSegmentList as _, SvgRender, graphic_list_bounding_box,
    },
    transform::{Footprint, RenderQuality},
    transform_nodes::replace_transform,
    vector_types::vector::style::RenderMode,
};

use crate::{
    AddEvaluationError, Input, resources::PreparedEncodedPngSource, vector_elements, vector_items,
};

pub fn evaluate_subtract(minuend: f64, subtrahend: f64) -> Result<f64, AddEvaluationError> {
    subtract_value(minuend, subtrahend)
}

pub fn evaluate_subtract_lists(
    minuends: &[f64],
    subtrahends: &[f64],
) -> Result<Vec<f64>, AddEvaluationError> {
    subtract_list_items(numeric_items(minuends), numeric_items(subtrahends))
        .map(|items| items.into_iter().map(Item::into_element).collect())
}

pub fn evaluate_subtract_i64(minuend: i64, subtrahend: i64) -> Result<i64, AddEvaluationError> {
    subtract_value(minuend, subtrahend)
}

pub fn evaluate_subtract_i64_lists(
    minuends: &[i64],
    subtrahends: &[i64],
) -> Result<Vec<i64>, AddEvaluationError> {
    subtract_list_items(numeric_items(minuends), numeric_items(subtrahends))
        .map(|items| items.into_iter().map(Item::into_element).collect())
}

pub fn evaluate_subtract_vector(
    minuend: [f64; 2],
    subtrahend: [f64; 2],
) -> Result<[f64; 2], AddEvaluationError> {
    subtract_value(DVec2::from_array(minuend), DVec2::from_array(subtrahend))
        .map(|result| result.to_array())
}

pub fn evaluate_subtract_scalar_vector(
    minuend: f64,
    subtrahend: [f64; 2],
) -> Result<[f64; 2], AddEvaluationError> {
    subtract_value(minuend, DVec2::from_array(subtrahend)).map(|result| result.to_array())
}

pub fn evaluate_subtract_vector_scalar(
    minuend: [f64; 2],
    subtrahend: f64,
) -> Result<[f64; 2], AddEvaluationError> {
    subtract_value(DVec2::from_array(minuend), subtrahend).map(|result| result.to_array())
}

pub fn evaluate_subtract_vector_lists(
    minuends: &[[f64; 2]],
    subtrahends: &[[f64; 2]],
) -> Result<Vec<[f64; 2]>, AddEvaluationError> {
    subtract_list_items(vector_items(minuends), vector_items(subtrahends)).map(vector_elements)
}

pub fn evaluate_subtract_scalar_vector_lists(
    minuends: &[f64],
    subtrahends: &[[f64; 2]],
) -> Result<Vec<[f64; 2]>, AddEvaluationError> {
    subtract_list_items(numeric_items(minuends), vector_items(subtrahends)).map(vector_elements)
}

pub fn evaluate_subtract_vector_scalar_lists(
    minuends: &[[f64; 2]],
    subtrahends: &[f64],
) -> Result<Vec<[f64; 2]>, AddEvaluationError> {
    subtract_list_items(vector_items(minuends), numeric_items(subtrahends)).map(vector_elements)
}

fn numeric_items<Value: Copy>(values: &[Value]) -> List<Value> {
    values.iter().copied().map(Item::new_from_element).collect()
}

fn subtract_value<Left, Right>(
    minuend: Left,
    subtrahend: Right,
) -> Result<Left::Output, AddEvaluationError>
where
    Left: Sub<Right> + Clone + Send + Sync + 'static,
    Right: Clone + Send + Sync + 'static,
    Left::Output: Send + Sync + 'static,
{
    subtract_item(
        Item::new_from_element(minuend),
        Item::new_from_element(subtrahend),
    )
    .map(Item::into_element)
}

fn subtract_item<Left, Right>(
    minuend: Item<Left>,
    subtrahend: Item<Right>,
) -> Result<Item<Left::Output>, AddEvaluationError>
where
    Left: Sub<Right> + Clone + Send + Sync + 'static,
    Right: Clone + Send + Sync + 'static,
    Left::Output: Send + Sync + 'static,
{
    let node = graphite_math_nodes::SubtractNode::new(Input(minuend), Input(subtrahend));
    futures::executor::block_on(AssertUnwindSafe(node.eval(Context::default())).catch_unwind())
        .map_err(|_| AddEvaluationError)
}

fn subtract_list_items<Left, Right>(
    minuends: List<Left>,
    subtrahends: List<Right>,
) -> Result<List<Left::Output>, AddEvaluationError>
where
    Left: Sub<Right> + Clone + Send + Sync + 'static,
    Right: Clone + Send + Sync + 'static,
    Left::Output: Clone + Send + Sync + 'static,
{
    let node = graphite_math_nodes::SubtractNodeMapped::new(Input(minuends), Input(subtrahends));
    futures::executor::block_on(AssertUnwindSafe(node.eval(Context::default())).catch_unwind())
        .map_err(|_| AddEvaluationError)
}

pub fn evaluate_divide(numerator: f64, denominator: f64) -> Result<f64, AddEvaluationError> {
    divide_value(numerator, denominator)
}

pub fn evaluate_divide_lists(
    numerators: &[f64],
    denominators: &[f64],
) -> Result<Vec<f64>, AddEvaluationError> {
    divide_list_items(numeric_items(numerators), numeric_items(denominators))
        .map(|items| items.into_iter().map(Item::into_element).collect())
}

pub fn evaluate_divide_i64(numerator: i64, denominator: i64) -> Result<i64, AddEvaluationError> {
    divide_value(numerator, denominator)
}

pub fn evaluate_divide_i64_lists(
    numerators: &[i64],
    denominators: &[i64],
) -> Result<Vec<i64>, AddEvaluationError> {
    divide_list_items(numeric_items(numerators), numeric_items(denominators))
        .map(|items| items.into_iter().map(Item::into_element).collect())
}

pub fn evaluate_divide_vector(
    numerator: [f64; 2],
    denominator: [f64; 2],
) -> Result<[f64; 2], AddEvaluationError> {
    divide_value(DVec2::from_array(numerator), DVec2::from_array(denominator))
        .map(|value| value.to_array())
}

pub fn evaluate_divide_scalar_vector(
    numerator: f64,
    denominator: [f64; 2],
) -> Result<[f64; 2], AddEvaluationError> {
    divide_value(numerator, DVec2::from_array(denominator)).map(|value| value.to_array())
}

pub fn evaluate_divide_vector_scalar(
    numerator: [f64; 2],
    denominator: f64,
) -> Result<[f64; 2], AddEvaluationError> {
    divide_value(DVec2::from_array(numerator), denominator).map(|value| value.to_array())
}

pub fn evaluate_divide_vector_lists(
    numerators: &[[f64; 2]],
    denominators: &[[f64; 2]],
) -> Result<Vec<[f64; 2]>, AddEvaluationError> {
    divide_list_items(vector_items(numerators), vector_items(denominators)).map(vector_elements)
}

pub fn evaluate_divide_scalar_vector_lists(
    numerators: &[f64],
    denominators: &[[f64; 2]],
) -> Result<Vec<[f64; 2]>, AddEvaluationError> {
    divide_list_items(numeric_items(numerators), vector_items(denominators)).map(vector_elements)
}

pub fn evaluate_divide_vector_scalar_lists(
    numerators: &[[f64; 2]],
    denominators: &[f64],
) -> Result<Vec<[f64; 2]>, AddEvaluationError> {
    divide_list_items(vector_items(numerators), numeric_items(denominators)).map(vector_elements)
}

fn divide_value<Numerator, Denominator>(
    numerator: Numerator,
    denominator: Denominator,
) -> Result<Numerator::Output, AddEvaluationError>
where
    Numerator: SafeDivide<Denominator> + Clone + Send + Sync + 'static,
    Denominator: Clone + Send + Sync + 'static,
    Numerator::Output: Send + Sync + 'static,
{
    let node = graphite_math_nodes::DivideNode::new(
        Input(Item::new_from_element(numerator)),
        Input(Item::new_from_element(denominator)),
    );
    evaluate_source_node(&node).map(Item::into_element)
}

fn divide_list_items<Numerator, Denominator>(
    numerators: List<Numerator>,
    denominators: List<Denominator>,
) -> Result<List<Numerator::Output>, AddEvaluationError>
where
    Numerator: SafeDivide<Denominator> + Clone + Send + Sync + 'static,
    Denominator: Clone + Send + Sync + 'static,
    Numerator::Output: Clone + Send + Sync + 'static,
{
    let node = graphite_math_nodes::DivideNodeMapped::new(Input(numerators), Input(denominators));
    evaluate_source_node(&node)
}

pub fn evaluate_reciprocal(value: f64) -> Result<f64, AddEvaluationError> {
    let node = graphite_math_nodes::ReciprocalNode::new(Input(Item::new_from_element(value)));
    evaluate_source_node(&node).map(Item::into_element)
}

pub fn evaluate_reciprocal_vector(value: [f64; 2]) -> Result<[f64; 2], AddEvaluationError> {
    let node = graphite_math_nodes::ReciprocalNode::new(Input(Item::new_from_element(
        DVec2::from_array(value),
    )));
    evaluate_source_node(&node).map(|item| item.into_element().to_array())
}

pub fn evaluate_reciprocal_list(values: &[f64]) -> Result<Vec<f64>, AddEvaluationError> {
    let node = graphite_math_nodes::ReciprocalNodeMapped::new(Input(numeric_items(values)));
    evaluate_source_node(&node).map(|items| items.into_iter().map(Item::into_element).collect())
}

pub fn evaluate_reciprocal_vector_list(
    values: &[[f64; 2]],
) -> Result<Vec<[f64; 2]>, AddEvaluationError> {
    let node = graphite_math_nodes::ReciprocalNodeMapped::new(Input(vector_items(values)));
    evaluate_source_node(&node).map(vector_elements)
}

fn evaluate_source_node<'node, Output, Evaluation: Future<Output = Output>>(
    node: &'node impl Node<'node, Context<'node>, Output = Evaluation>,
) -> Result<Output, AddEvaluationError> {
    futures::executor::block_on(AssertUnwindSafe(node.eval(Context::default())).catch_unwind())
        .map_err(|_| AddEvaluationError)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StringOperation {
    Map,
    Read,
    FormatNumber,
    Capitalization,
    Split,
    Join,
    FindIndex,
    Occurrences,
    Pad,
    Repeat,
    Replace,
    Slice,
    Truncate,
    ToNumber,
    Concatenate,
    Contains,
    Escape,
    Length,
    Reverse,
    Trim,
}

#[derive(Clone, Copy)]
pub(crate) enum StringRowSource {
    Read,
    Reverse,
    Trim { start: bool, end: bool },
}

impl StringRowSource {
    pub(crate) fn resolve(reader: &DocumentNode, transform: Option<&DocumentNode>) -> Option<Self> {
        StringOperation::Read.check_context(reader).ok()?;
        if !reader.inputs.is_empty() {
            return None;
        }
        let Some(node) = transform else {
            return Some(Self::Read);
        };
        let operation = StringOperation::from_node(node)?;
        operation.check_context(node).ok()?;
        let (
            NodeInput::Node {
                output_index: 0, ..
            },
            options,
        ) = node.inputs.split_first()?
        else {
            return None;
        };
        match (operation, options) {
            (StringOperation::Reverse, []) => Some(Self::Reverse),
            (StringOperation::Trim, [start, end]) => {
                let (TaggedValue::Bool(start), TaggedValue::Bool(end)) =
                    (start.as_value()?, end.as_value()?)
                else {
                    return None;
                };
                Some(Self::Trim {
                    start: *start,
                    end: *end,
                })
            }
            _ => None,
        }
    }

    async fn map(self, strings: List<String>) -> List<String> {
        use graphite_std::text_nodes::{
            MapStringNode, ReadStringNode, StringReverseNode, StringTrimNode,
        };
        let reader = ReadStringNode::new();
        match self {
            Self::Read => {
                MapStringNode::new(Input(strings), reader)
                    .eval(Context::default())
                    .await
            }
            Self::Reverse => {
                MapStringNode::new(Input(strings), StringReverseNode::new(reader))
                    .eval(Context::default())
                    .await
            }
            Self::Trim { start, end } => {
                let trim = StringTrimNode::new(
                    reader,
                    Input(Item::new_from_element(start)),
                    Input(Item::new_from_element(end)),
                );
                MapStringNode::new(Input(strings), trim)
                    .eval(Context::default())
                    .await
            }
        }
    }
}

pub(crate) enum StringListSource<'a> {
    Split(&'a DocumentNode),
    Map {
        node: &'a DocumentNode,
        split: &'a DocumentNode,
        reader: Option<StringRowSource>,
    },
}

impl StringListSource<'_> {
    pub(crate) async fn evaluate(self, limit: usize) -> Result<List<String>, &'static str> {
        match self {
            Self::Split(node) => StringOperation::split(node, limit).await,
            Self::Map {
                node,
                split,
                reader,
            } => StringOperation::map(node, split, reader, limit).await,
        }
    }
}

impl StringOperation {
    pub(crate) fn from_node(node: &DocumentNode) -> Option<Self> {
        use graphite_std::text_nodes::{
            string_concatenate, string_contains, string_escape, string_find_index, string_length,
            string_occurrences, string_pad, string_repeat, string_replace, string_reverse,
            string_slice, string_to_number, string_trim, string_truncate,
        };

        let DocumentNodeImplementation::ProtoNode(identifier) = &node.implementation else {
            return None;
        };
        [
            (graphite_std::text_nodes::map_string::IDENTIFIER, Self::Map),
            (
                graphite_std::text_nodes::read_string::IDENTIFIER,
                Self::Read,
            ),
            (
                graphite_std::text_nodes::format_number::IDENTIFIER,
                Self::FormatNumber,
            ),
            (
                graphite_std::text_nodes::string_capitalization::IDENTIFIER,
                Self::Capitalization,
            ),
            (
                graphite_std::text_nodes::string_split::IDENTIFIER,
                Self::Split,
            ),
            (
                graphite_std::text_nodes::string_join::IDENTIFIER,
                Self::Join,
            ),
            (string_find_index::IDENTIFIER, Self::FindIndex),
            (string_occurrences::IDENTIFIER, Self::Occurrences),
            (string_pad::IDENTIFIER, Self::Pad),
            (string_repeat::IDENTIFIER, Self::Repeat),
            (string_replace::IDENTIFIER, Self::Replace),
            (string_slice::IDENTIFIER, Self::Slice),
            (string_truncate::IDENTIFIER, Self::Truncate),
            (string_to_number::IDENTIFIER, Self::ToNumber),
            (string_concatenate::IDENTIFIER, Self::Concatenate),
            (string_contains::IDENTIFIER, Self::Contains),
            (string_escape::IDENTIFIER, Self::Escape),
            (string_length::IDENTIFIER, Self::Length),
            (string_reverse::IDENTIFIER, Self::Reverse),
            (string_trim::IDENTIFIER, Self::Trim),
        ]
        .into_iter()
        .find_map(|(source, operation)| (&source == identifier).then_some(operation))
    }

    pub(crate) fn check_context(self, node: &DocumentNode) -> Result<(), &'static str> {
        let required = if self == Self::Read {
            graphite_core_types::ContextDependencies {
                extract: graphite_core_types::ContextFeatures::VARARGS,
                ..Default::default()
            }
        } else {
            Default::default()
        };
        if Self::from_node(node) != Some(self)
            || !node.visible
            || node.call_argument != graphite_core_types::concrete!(Context<'static>)
            || node.context_features != required
        {
            return Err("This node needs its original visible Graphite string context.");
        }
        Ok(())
    }

    pub(crate) async fn split(
        node: &DocumentNode,
        limit: usize,
    ) -> Result<List<String>, &'static str> {
        use graphite_std::text_nodes::StringSplitNode;
        Self::Split.check_context(node)?;
        let [string, delimiter, escape] = node.inputs.as_slice() else {
            return Err("Expected three String Split ports.");
        };
        let (
            Some(TaggedValue::String(string)),
            Some(TaggedValue::String(delimiter)),
            Some(TaggedValue::Bool(escape)),
        ) = (string.as_value(), delimiter.as_value(), escape.as_value())
        else {
            return Err("String Split requires literal text, a delimiter and a checkbox.");
        };
        if string.len().saturating_add(delimiter.len()) > limit {
            return Err("The text exceeds the preview budget.");
        }
        let split = StringSplitNode::new(
            Input(Item::new_from_element(string.clone())),
            Input(Item::new_from_element(delimiter.clone())),
            Input(Item::new_from_element(*escape)),
        );
        let list = split.eval(Context::default()).await;
        if list.len() > limit {
            return Err("The split produced too many entries.");
        }
        Ok(list)
    }

    pub(crate) async fn map(
        node: &DocumentNode,
        split: &DocumentNode,
        reader: Option<StringRowSource>,
        limit: usize,
    ) -> Result<List<String>, &'static str> {
        use graphite_std::text_nodes::MapStringNode;
        Self::Map.check_context(node)?;
        let [
            NodeInput::Node {
                output_index: 0, ..
            },
            mapped,
        ] = node.inputs.as_slice()
        else {
            return Err("Connect String Split to the Strings input.");
        };
        match (mapped, reader) {
            (
                NodeInput::Node {
                    output_index: 0, ..
                },
                Some(source),
            ) => {
                let strings = Self::split(split, limit).await?;
                Ok(source.map(strings).await)
            }
            (NodeInput::Value { .. }, None) => {
                let Some(TaggedValue::String(value)) = mapped.as_value() else {
                    return Err("Mapped must be text or a Read String output.");
                };
                let remaining = limit
                    .checked_sub(value.len())
                    .ok_or("The text exceeds the preview budget.")?;
                let strings = Self::split(split, remaining).await?;
                if strings.len().saturating_mul(value.len()) > limit.saturating_mul(4) {
                    return Err("The mapped output exceeds the string preview limit.");
                }
                let map = MapStringNode::new(
                    Input(strings),
                    Input(Item::new_from_element(value.clone())),
                );
                Ok(map.eval(Context::default()).await)
            }
            _ => Err("Connect a row source or enter a literal for Mapped."),
        }
    }

    pub(crate) async fn join(
        node: &DocumentNode,
        source: StringListSource<'_>,
        limit: usize,
    ) -> Result<String, &'static str> {
        use graphite_std::text_nodes::StringJoinNode;
        Self::Join.check_context(node)?;
        let [
            NodeInput::Node {
                output_index: 0, ..
            },
            separator,
            escape,
        ] = node.inputs.as_slice()
        else {
            return Err("Connect String Split or Map String to Strings.");
        };
        let (Some(TaggedValue::String(separator)), Some(TaggedValue::Bool(escape))) =
            (separator.as_value(), escape.as_value())
        else {
            return Err("String Join requires a literal separator and checkbox.");
        };
        let remaining = limit
            .checked_sub(separator.len())
            .ok_or("The separator exceeds the preview budget.")?;
        let strings = source.evaluate(remaining).await?;
        let join = StringJoinNode::new(
            Input(strings),
            Input(Item::new_from_element(separator.clone())),
            Input(Item::new_from_element(*escape)),
        );
        let value = join.eval(Context::default()).await.into_element();
        if value.len() > limit.saturating_mul(4) {
            return Err("The result exceeds the string preview limit.");
        }
        Ok(value)
    }

    pub(crate) fn validate_integer(self, value: i64, limit: usize) -> Result<(), &'static str> {
        match self {
            Self::FormatNumber if value < 0 => Err("Decimal Places cannot be negative."),
            Self::Repeat if value < 1 => Err("Count must be at least 1."),
            Self::Truncate | Self::Pad if value < 0 => Err("Length cannot be negative."),
            Self::FormatNumber | Self::Repeat | Self::Pad
                if !usize::try_from(value).is_ok_and(|size| size <= limit) =>
            {
                Err("The requested expansion exceeds the string preview limit.")
            }
            _ => Ok(()),
        }
    }

    pub(crate) async fn evaluate(
        self,
        node: &DocumentNode,
        byte_limit: usize,
    ) -> Result<TaggedValue, &'static str> {
        use graphite_std::text_nodes::{
            StringConcatenateNode, StringContainsNode, StringEscapeNode, StringFindIndexNode,
            StringLengthNode, StringOccurrencesNode, StringPadNode, StringRepeatNode,
            StringReplaceNode, StringReverseNode, StringSliceNode, StringToNumberNode,
            StringTrimNode, StringTruncateNode,
        };

        self.check_context(node)?;
        let mut remaining = byte_limit;
        let mut text = |input: &NodeInput| {
            let Some(TaggedValue::String(value)) = input.as_value() else {
                return Err("This preview requires literal text inputs.");
            };
            remaining = remaining
                .checked_sub(value.len())
                .ok_or("The text exceeds the preview budget.")?;
            Ok(Input(Item::new_from_element(value.clone())))
        };
        let flag = |input: &NodeInput| {
            let Some(TaggedValue::Bool(value)) = input.as_value() else {
                return Err("This preview requires literal checkbox values.");
            };
            Ok(Input(Item::new_from_element(*value)))
        };
        let integer = |input: &NodeInput| {
            let Some(TaggedValue::Integer(value)) = input.as_value() else {
                return Err("This preview requires literal integer inputs.");
            };
            self.validate_integer(*value, byte_limit)?;
            Ok(Input(Item::new_from_element(*value)))
        };
        let number = |input: &NodeInput| {
            let Some(TaggedValue::Number(value)) = input.as_value() else {
                return Err("This preview requires a literal number.");
            };
            if !value.is_finite() {
                return Err("Use a finite number.");
            }
            Ok(Input(Item::new_from_element(*value)))
        };
        let result = match (self, node.inputs.as_slice()) {
            (Self::Read, []) => {
                let reader = graphite_std::text_nodes::ReadStringNode::new();
                Ok(TaggedValue::String(
                    reader.eval(Context::default()).await.into_element(),
                ))
            }
            (
                Self::FormatNumber,
                [
                    value,
                    places,
                    decimal,
                    fixed,
                    grouping,
                    separator,
                    threshold,
                ],
            ) => {
                let format = graphite_std::text_nodes::FormatNumberNode::new(
                    number(value)?,
                    integer(places)?,
                    text(decimal)?,
                    flag(fixed)?,
                    flag(grouping)?,
                    text(separator)?,
                    flag(threshold)?,
                );
                Ok(TaggedValue::String(
                    format.eval(Context::default()).await.into_element(),
                ))
            }
            (Self::Capitalization, [string, choice, enabled, joiner]) => {
                let Some(TaggedValue::StringCapitalization(style)) = choice.as_value() else {
                    return Err("Choose a literal capitalization style.");
                };
                let convert = graphite_std::text_nodes::StringCapitalizationNode::new(
                    text(string)?,
                    Input(Item::new_from_element(*style)),
                    flag(enabled)?,
                    text(joiner)?,
                );
                Ok(TaggedValue::String(
                    convert.eval(Context::default()).await.into_element(),
                ))
            }
            (Self::FindIndex, [string, substring, from_end]) => {
                let node =
                    StringFindIndexNode::new(text(string)?, text(substring)?, flag(from_end)?);
                Ok(TaggedValue::Number(
                    node.eval(Context::default()).await.into_element(),
                ))
            }
            (Self::Occurrences, [string, substring, overlapping]) => {
                let node =
                    StringOccurrencesNode::new(text(string)?, text(substring)?, flag(overlapping)?);
                Ok(TaggedValue::Number(
                    node.eval(Context::default()).await.into_element(),
                ))
            }
            (Self::Pad, [string, length, padding, up_to, from_end]) => {
                let node = StringPadNode::new(
                    text(string)?,
                    integer(length)?,
                    text(padding)?,
                    text(up_to)?,
                    flag(from_end)?,
                );
                Ok(TaggedValue::String(
                    node.eval(Context::default()).await.into_element(),
                ))
            }
            (Self::Repeat, [string, count, separator, separator_escaping]) => {
                let node = StringRepeatNode::new(
                    text(string)?,
                    integer(count)?,
                    text(separator)?,
                    flag(separator_escaping)?,
                );
                Ok(TaggedValue::String(
                    node.eval(Context::default()).await.into_element(),
                ))
            }
            (Self::Replace, [string, from, to]) => {
                let node = StringReplaceNode::new(text(string)?, text(from)?, text(to)?);
                Ok(TaggedValue::String(
                    node.eval(Context::default()).await.into_element(),
                ))
            }
            (Self::Slice, [string, start, end]) => {
                let node = StringSliceNode::new(text(string)?, integer(start)?, integer(end)?);
                Ok(TaggedValue::String(
                    node.eval(Context::default()).await.into_element(),
                ))
            }
            (Self::Truncate, [string, length, suffix]) => {
                let node = StringTruncateNode::new(text(string)?, integer(length)?, text(suffix)?);
                Ok(TaggedValue::String(
                    node.eval(Context::default()).await.into_element(),
                ))
            }
            (Self::ToNumber, [string, fallback]) => {
                let node = StringToNumberNode::new(text(string)?, number(fallback)?);
                Ok(TaggedValue::Number(
                    node.eval(Context::default()).await.into_element(),
                ))
            }
            (Self::Concatenate, [first, second]) => {
                let node = StringConcatenateNode::new(text(first)?, text(second)?);
                Ok(TaggedValue::String(
                    node.eval(Context::default()).await.into_element(),
                ))
            }
            (Self::Contains, [string, substring, start, end]) => {
                let node = StringContainsNode::new(
                    text(string)?,
                    text(substring)?,
                    flag(start)?,
                    flag(end)?,
                );
                Ok(TaggedValue::Bool(
                    node.eval(Context::default()).await.into_element(),
                ))
            }
            (Self::Escape, [string, unescape]) => {
                let node = StringEscapeNode::new(text(string)?, flag(unescape)?);
                Ok(TaggedValue::String(
                    node.eval(Context::default()).await.into_element(),
                ))
            }
            (Self::Length, [string]) => {
                let node = StringLengthNode::new(text(string)?);
                Ok(TaggedValue::Number(
                    node.eval(Context::default()).await.into_element(),
                ))
            }
            (Self::Reverse, [string]) => {
                let node = StringReverseNode::new(text(string)?);
                Ok(TaggedValue::String(
                    node.eval(Context::default()).await.into_element(),
                ))
            }
            (Self::Trim, [string, start, end]) => {
                let node = StringTrimNode::new(text(string)?, flag(start)?, flag(end)?);
                Ok(TaggedValue::String(
                    node.eval(Context::default()).await.into_element(),
                ))
            }
            _ => Err("The saved ports do not match this Graphite string node."),
        }?;
        if matches!(&result,TaggedValue::String(value) if value.len()>byte_limit.saturating_mul(4))
        {
            return Err("The result exceeds the string preview limit.");
        }
        Ok(result)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryNumericOperation {
    Ceiling,
    Floor,
    Round,
    AbsoluteValue,
    Sign,
}

macro_rules! evaluate_unary_numeric {
    ($operation:expr, $input:expr, $ceiling:ident, $floor:ident, $round:ident, $absolute_value:ident, $sign:ident) => {{
        let input = Input($input);
        match $operation {
            UnaryNumericOperation::Ceiling => {
                evaluate_source_node(&graphite_math_nodes::$ceiling::new(input))
            }
            UnaryNumericOperation::Floor => {
                evaluate_source_node(&graphite_math_nodes::$floor::new(input))
            }
            UnaryNumericOperation::Round => {
                evaluate_source_node(&graphite_math_nodes::$round::new(input))
            }
            UnaryNumericOperation::AbsoluteValue => {
                evaluate_source_node(&graphite_math_nodes::$absolute_value::new(input))
            }
            UnaryNumericOperation::Sign => {
                evaluate_source_node(&graphite_math_nodes::$sign::new(input))
            }
        }
    }};
}

impl UnaryNumericOperation {
    pub fn name(self) -> &'static str {
        match self {
            Self::Ceiling => "Ceiling",
            Self::Floor => "Floor",
            Self::Round => "Round",
            Self::AbsoluteValue => "Absolute Value",
            Self::Sign => "Sign",
        }
    }

    pub fn evaluate_scalar(self, value: f64) -> Result<f64, AddEvaluationError> {
        evaluate_unary_numeric!(
            self,
            Item::new_from_element(value),
            CeilingNode,
            FloorNode,
            RoundNode,
            AbsoluteValueNode,
            SignNode
        )
        .map(Item::into_element)
    }

    pub fn evaluate_vector(self, value: [f64; 2]) -> Result<[f64; 2], AddEvaluationError> {
        evaluate_unary_numeric!(
            self,
            Item::new_from_element(DVec2::from_array(value)),
            CeilingNode,
            FloorNode,
            RoundNode,
            AbsoluteValueNode,
            SignNode
        )
        .map(|item| item.into_element().to_array())
    }

    pub fn evaluate_list(self, values: &[f64]) -> Result<Vec<f64>, AddEvaluationError> {
        evaluate_unary_numeric!(
            self,
            numeric_items(values),
            CeilingNodeMapped,
            FloorNodeMapped,
            RoundNodeMapped,
            AbsoluteValueNodeMapped,
            SignNodeMapped
        )
        .map(|items| items.into_iter().map(Item::into_element).collect())
    }

    pub fn evaluate_vector_list(
        self,
        values: &[[f64; 2]],
    ) -> Result<Vec<[f64; 2]>, AddEvaluationError> {
        evaluate_unary_numeric!(
            self,
            vector_items(values),
            CeilingNodeMapped,
            FloorNodeMapped,
            RoundNodeMapped,
            AbsoluteValueNodeMapped,
            SignNodeMapped
        )
        .map(vector_elements)
    }
}

pub(crate) struct NumericGraphEvaluator(DynamicExecutor);

#[derive(Debug, thiserror::Error)]
pub(crate) enum NumericGraphPreparationError {
    #[error("{0}")]
    Compiler(String),
    #[error("{0:?}")]
    Nodes(GraphErrors),
}

pub(crate) const NUMERIC_NETWORK_WRAPPER: NodeId = NodeId(0);

pub(crate) fn numeric_assertion(identifier: &graphite_core_types::ProtoNodeIdentifier) -> bool {
    identifier == &graphite_math_nodes::as_integer::IDENTIFIER
        || identifier == &graphite_math_nodes::as_number::IDENTIFIER
}

pub(crate) fn numeric_assertion_input(node: &DocumentNode) -> Option<(&TaggedValue, bool)> {
    use graphite_math_nodes::{as_integer, as_number};
    let DocumentNodeImplementation::ProtoNode(identifier) = &node.implementation else {
        return None;
    };
    let [
        NodeInput::Value {
            tagged_value,
            exposed,
        },
    ] = node.inputs.as_slice()
    else {
        return None;
    };
    if !node.visible
        || node.context_features != Default::default()
        || node.call_argument != graphite_core_types::concrete!(Context<'static>)
    {
        return None;
    }
    // The compiler can insert conversions. A literal preview must keep the
    // selected assertion's original rank and element type.
    match &**tagged_value {
        value @ TaggedValue::Integer(_) if identifier == &as_integer::IDENTIFIER => {
            Some((value, *exposed))
        }
        value @ (TaggedValue::Number(_) | TaggedValue::Numbers(_))
            if identifier == &as_number::IDENTIFIER =>
        {
            Some((value, *exposed))
        }
        _ => None,
    }
}

impl NumericGraphEvaluator {
    pub(crate) async fn prepare(
        network: NodeNetwork,
    ) -> Result<Self, NumericGraphPreparationError> {
        AssertUnwindSafe(async {
            let proto = compile_detached_numeric_network(network)
                .map_err(NumericGraphPreparationError::Compiler)?;
            let executor = DynamicExecutor::new(proto)
                .await
                .map_err(NumericGraphPreparationError::Nodes)?;
            if executor.input_type() != Some(graphite_graph_craft::concrete!(Context<'static>)) {
                return Err(NumericGraphPreparationError::Compiler(
                    "Unexpected Graphite evaluation context.".into(),
                ));
            }
            Ok(Self(executor))
        })
        .catch_unwind()
        .await
        .unwrap_or_else(|_| {
            Err(NumericGraphPreparationError::Compiler(
                "The pinned Graphite evaluator stopped while preparing the numeric graph.".into(),
            ))
        })
    }

    pub(crate) fn node_types(&self, node: NodeId) -> Option<NodeTypes> {
        self.0
            .document_node_types(std::iter::once([NUMERIC_NETWORK_WRAPPER, node].into()))
            .next()
            .map(|(_, types)| types)
    }

    pub(crate) async fn evaluate(&self) -> Result<TaggedValue, String> {
        self.evaluate_with_context(Context::default()).await
    }

    pub(crate) async fn evaluate_at(
        &self,
        time: std::time::Duration,
    ) -> Result<TaggedValue, String> {
        let context = graphite_core_types::OwnedContextImpl::default()
            .with_animation_time(time.as_secs_f64())
            .into_context();
        self.evaluate_with_context(context).await
    }

    async fn evaluate_with_context(
        &self,
        context: Context<'static>,
    ) -> Result<TaggedValue, String> {
        AssertUnwindSafe(async { Executor::execute(&&self.0, context).await })
            .catch_unwind()
            .await
            .map_err(|_| "The pinned Graphite evaluator stopped while running the numeric graph.")?
            .map_err(|error| error.to_string())
    }
}

pub(crate) fn typecheck_detached_numeric_network(network: NodeNetwork) -> Result<(), String> {
    typecheck_detached_ranked_network(
        network,
        &[
            graphite_core_types::concrete!(f64),
            graphite_core_types::concrete!(i64),
            graphite_core_types::concrete!(DVec2),
        ],
        "The selected output has an unsupported Graphite numeric type.",
    )
    .map(|_| ())
}

pub(crate) fn typecheck_detached_ranked_network(
    network: NodeNetwork,
    elements: &[Type],
    incompatible_output: &'static str,
) -> Result<NodeTypes, String> {
    std::panic::catch_unwind(AssertUnwindSafe(|| {
        let proto = compile_detached_numeric_network(network)?;
        let mut typing = TypingContext::new(&NODE_REGISTRY);
        typing
            .update(&proto)
            .map_err(|error| format!("{error:?}"))?;
        let types = typing
            .type_of(proto.output)
            .ok_or_else(|| "Graphite did not resolve the selected output type.".to_owned())?;
        let supported = match types.return_value.nested_type() {
            Type::Item(element) | Type::List(element) => elements.contains(element.as_ref()),
            _ => false,
        };
        if types.call_argument != graphite_core_types::concrete!(Context<'static>) || !supported {
            return Err(incompatible_output.into());
        }
        Ok(NodeTypes {
            inputs: types.inputs.clone(),
            output: types.return_value.clone(),
        })
    }))
    .unwrap_or_else(|_| {
        Err("The pinned Graphite compiler stopped while typing the selected output.".into())
    })
}

fn compile_detached_numeric_network(network: NodeNetwork) -> Result<ProtoNetwork, String> {
    let branch_id = NUMERIC_NETWORK_WRAPPER;
    let mut network = NodeNetwork {
        nodes: [(
            branch_id,
            DocumentNode {
                implementation: DocumentNodeImplementation::Network(network),
                ..Default::default()
            },
        )]
        .into_iter()
        .collect(),
        exports: vec![NodeInput::node(branch_id, 0)],
        ..Default::default()
    };
    graphite_preprocessor::Preprocessor::new()
        .preprocess(&mut network, &|_| None)
        .map_err(|error| error.to_string())?;
    if !network.nodes.get(&branch_id).is_some_and(|branch| {
        matches!(
            branch.implementation,
            DocumentNodeImplementation::Network(_)
        )
    }) {
        return Err("Graphite changed the selected numeric branch during preprocessing.".into());
    }
    // The preprocessor injects registered scopes that the pure branch never uses.
    network.remove_dead_nodes(0);
    Compiler {}.compile_single(network)
}

pub fn evaluate_absolute_value_i64(value: i64) -> Result<i64, AddEvaluationError> {
    let node = graphite_math_nodes::AbsoluteValueNode::new(Input(Item::new_from_element(value)));
    evaluate_source_node(&node).map(Item::into_element)
}

pub fn evaluate_absolute_value_i64_list(values: &[i64]) -> Result<Vec<i64>, AddEvaluationError> {
    let node = graphite_math_nodes::AbsoluteValueNodeMapped::new(Input(numeric_items(values)));
    evaluate_source_node(&node).map(|items| items.into_iter().map(Item::into_element).collect())
}

pub fn evaluate_root(radicand: f64, degree: f64) -> Result<f64, AddEvaluationError> {
    root_value(radicand, degree)
}

pub fn evaluate_root_vector(
    radicand: [f64; 2],
    degree: [f64; 2],
) -> Result<[f64; 2], AddEvaluationError> {
    root_value(DVec2::from_array(radicand), DVec2::from_array(degree))
        .map(|result| result.to_array())
}

pub fn evaluate_root_scalar_vector(
    radicand: f64,
    degree: [f64; 2],
) -> Result<[f64; 2], AddEvaluationError> {
    root_value(radicand, DVec2::from_array(degree)).map(|result| result.to_array())
}

pub fn evaluate_root_vector_scalar(
    radicand: [f64; 2],
    degree: f64,
) -> Result<[f64; 2], AddEvaluationError> {
    root_value(DVec2::from_array(radicand), degree).map(|result| result.to_array())
}

pub fn evaluate_root_lists(
    radicands: &[f64],
    degrees: &[f64],
) -> Result<Vec<f64>, AddEvaluationError> {
    root_list_items(numeric_items(radicands), numeric_items(degrees))
        .map(|items| items.into_iter().map(Item::into_element).collect())
}

pub fn evaluate_root_vector_lists(
    radicands: &[[f64; 2]],
    degrees: &[[f64; 2]],
) -> Result<Vec<[f64; 2]>, AddEvaluationError> {
    root_list_items(vector_items(radicands), vector_items(degrees)).map(vector_elements)
}

pub fn evaluate_root_scalar_vector_lists(
    radicands: &[f64],
    degrees: &[[f64; 2]],
) -> Result<Vec<[f64; 2]>, AddEvaluationError> {
    root_list_items(numeric_items(radicands), vector_items(degrees)).map(vector_elements)
}

pub fn evaluate_root_vector_scalar_lists(
    radicands: &[[f64; 2]],
    degrees: &[f64],
) -> Result<Vec<[f64; 2]>, AddEvaluationError> {
    root_list_items(vector_items(radicands), numeric_items(degrees)).map(vector_elements)
}

fn root_value<Radicand, Degree>(
    radicand: Radicand,
    degree: Degree,
) -> Result<Radicand::Output, AddEvaluationError>
where
    Radicand: NthRoot<Degree> + Clone + Send + Sync + 'static,
    Degree: Clone + Send + Sync + 'static,
    Radicand::Output: Send + Sync + 'static,
{
    root_item(
        Item::new_from_element(radicand),
        Item::new_from_element(degree),
    )
    .map(Item::into_element)
}

fn root_item<Radicand, Degree>(
    radicand: Item<Radicand>,
    degree: Item<Degree>,
) -> Result<Item<Radicand::Output>, AddEvaluationError>
where
    Radicand: NthRoot<Degree> + Clone + Send + Sync + 'static,
    Degree: Clone + Send + Sync + 'static,
    Radicand::Output: Send + Sync + 'static,
{
    let node = graphite_math_nodes::RootNode::new(Input(radicand), Input(degree));
    futures::executor::block_on(AssertUnwindSafe(node.eval(Context::default())).catch_unwind())
        .map_err(|_| AddEvaluationError)
}

fn root_list_items<Radicand, Degree>(
    radicands: List<Radicand>,
    degrees: List<Degree>,
) -> Result<List<Radicand::Output>, AddEvaluationError>
where
    Radicand: NthRoot<Degree> + Clone + Send + Sync + 'static,
    Degree: Clone + Send + Sync + 'static,
    Radicand::Output: Clone + Send + Sync + 'static,
{
    let node = graphite_math_nodes::RootNodeMapped::new(Input(radicands), Input(degrees));
    futures::executor::block_on(AssertUnwindSafe(node.eval(Context::default())).catch_unwind())
        .map_err(|_| AddEvaluationError)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpuSvgArtboardParameters {
    pub location: DVec2,
    pub dimensions: DVec2,
    pub background: Color,
    pub clip: bool,
}

impl Default for CpuSvgArtboardParameters {
    fn default() -> Self {
        Self {
            location: DVec2::ZERO,
            dimensions: DVec2::new(1920., 1080.),
            background: Color::WHITE,
            clip: true,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CpuSvgEvaluationBudget {
    pub max_viewport_pixels: u32,
    pub max_output_bytes: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CpuSvgDocumentError {
    InvalidConfiguration,
    InvalidGeometry,
    InvalidBackground,
    InvalidPlacement,
    ViewportBudgetExceeded,
    InvalidSourceTemplate,
    StaleRevision,
    RevisionExhausted,
}

impl fmt::Display for CpuSvgDocumentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidConfiguration => {
                "The CPU SVG export requires a finite explicit render context."
            }
            Self::InvalidGeometry => "The Artboard geometry exceeds the finite SVG contract.",
            Self::InvalidBackground => "The Artboard background exceeds the finite SVG contract.",
            Self::InvalidPlacement => "The image placement exceeds the finite SVG contract.",
            Self::ViewportBudgetExceeded => "The viewport exceeds the supplied rendering budget.",
            Self::InvalidSourceTemplate => "The pinned original Artboard template is invalid.",
            Self::StaleRevision => "The edit belongs to an earlier document revision.",
            Self::RevisionExhausted => "The document revision is exhausted.",
        })
    }
}

impl std::error::Error for CpuSvgDocumentError {}

// The pinned DynamicExecutor boxes only String failures. Owning the message
// lets genuine completions cross the host worker boundary without moving its
// local interpreter future or erasing the execution error stage.
#[derive(Debug)]
pub struct CpuSvgExecutionError(String);

impl fmt::Display for CpuSvgExecutionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for CpuSvgExecutionError {}

#[derive(Debug)]
pub enum CpuSvgEvaluationError {
    Preprocessing(String),
    Compilation(String),
    Construction(Box<graphite_graph_craft::proto::GraphErrors>),
    Execution(CpuSvgExecutionError),
    UnexpectedContract,
    UnexpectedOutput,
    SourceDecodeFailed,
    UnexpectedDecodedImage,
    UnexpectedLayerMonitor,
    LayerThumbnailComplexity,
    OutputBudgetExceeded,
    SourcePanic(String),
}

impl fmt::Display for CpuSvgEvaluationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Preprocessing(error) => {
                write!(formatter, "Original preprocessing failed: {error}")
            }
            Self::Compilation(error) => write!(formatter, "Original compilation failed: {error}"),
            Self::Construction(errors) => {
                write!(formatter, "Original construction failed: {errors:?}")
            }
            Self::Execution(error) => write!(formatter, "Original evaluation failed: {error}"),
            Self::UnexpectedContract => {
                formatter.write_str("The original executor returned an unexpected type contract.")
            }
            Self::UnexpectedOutput => formatter
                .write_str("The original executor did not return SVG with embedded resources."),
            Self::SourceDecodeFailed => {
                formatter.write_str("The original image decoder returned its empty fallback.")
            }
            Self::UnexpectedDecodedImage => formatter
                .write_str("The evaluated image disagrees with its admitted source contract."),
            Self::UnexpectedLayerMonitor => formatter
                .write_str("Graphite could not verify the saved layer's thumbnail monitor."),
            Self::LayerThumbnailComplexity => {
                formatter.write_str("The layer is too complex for a Graphite thumbnail.")
            }
            Self::OutputBudgetExceeded => {
                formatter.write_str("The generated SVG exceeds the supplied output budget.")
            }
            Self::SourcePanic(error) => {
                write!(formatter, "Original SVG evaluation panicked: {error}")
            }
        }
    }
}

impl std::error::Error for CpuSvgEvaluationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Execution(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub enum CpuSvgAcceptanceError {
    ForeignOrStaleCompletion,
    Evaluation(CpuSvgEvaluationError),
}

impl fmt::Display for CpuSvgAcceptanceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ForeignOrStaleCompletion => formatter
                .write_str("The SVG completion is no longer owned by this document request."),
            Self::Evaluation(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for CpuSvgAcceptanceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Evaluation(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Clone)]
pub struct CpuSvgEncodedPngInput {
    source: Arc<PreparedEncodedPngSource>,
    placement: DAffine2,
}

impl CpuSvgEncodedPngInput {
    pub fn new(
        source: Arc<PreparedEncodedPngSource>,
        placement: DAffine2,
    ) -> Result<Self, CpuSvgDocumentError> {
        validate_placement(placement)?;
        Ok(Self { source, placement })
    }

    pub fn source(&self) -> &Arc<PreparedEncodedPngSource> {
        &self.source
    }

    pub fn placement(&self) -> DAffine2 {
        self.placement
    }
}

struct SvgCheckpoint {
    document_id_encoding: u64,
    node_id: NodeId,
    revision: u64,
    network: Arc<NodeNetwork>,
    encoded_png: Option<CpuSvgEncodedPngInput>,
    parameters: CpuSvgArtboardParameters,
    configuration: RenderConfig,
    budget: CpuSvgEvaluationBudget,
}

pub struct CpuSvgArtboardDocument {
    checkpoint: Arc<SvgCheckpoint>,
    pending: Option<Arc<()>>,
    accepted: Option<AcceptedCpuSvgOutput>,
}

#[derive(Clone, Copy, Debug)]
pub struct CpuSvgArtboardEditState {
    pub parameters: CpuSvgArtboardParameters,
    pub image_placement: Option<DAffine2>,
}

impl PartialEq for CpuSvgArtboardEditState {
    fn eq(&self, other: &Self) -> bool {
        let placement_bits = |placement: Option<DAffine2>| {
            placement.map(|placement| placement.to_cols_array().map(f64::to_bits))
        };
        same_parameters(self.parameters, other.parameters)
            && placement_bits(self.image_placement) == placement_bits(other.image_placement)
    }
}

impl CpuSvgArtboardDocument {
    pub fn new(
        document_id_encoding: u64,
        node_id: NodeId,
        parameters: CpuSvgArtboardParameters,
        configuration: RenderConfig,
        budget: CpuSvgEvaluationBudget,
    ) -> Result<Self, CpuSvgDocumentError> {
        Self::with_input(
            document_id_encoding,
            node_id,
            parameters,
            configuration,
            budget,
            None,
        )
    }

    pub fn new_with_encoded_png(
        document_id_encoding: u64,
        node_id: NodeId,
        parameters: CpuSvgArtboardParameters,
        configuration: RenderConfig,
        budget: CpuSvgEvaluationBudget,
        input: CpuSvgEncodedPngInput,
    ) -> Result<Self, CpuSvgDocumentError> {
        Self::with_input(
            document_id_encoding,
            node_id,
            parameters,
            configuration,
            budget,
            Some(input),
        )
    }

    fn with_input(
        document_id_encoding: u64,
        node_id: NodeId,
        parameters: CpuSvgArtboardParameters,
        configuration: RenderConfig,
        budget: CpuSvgEvaluationBudget,
        encoded_png: Option<CpuSvgEncodedPngInput>,
    ) -> Result<Self, CpuSvgDocumentError> {
        validate(parameters, configuration, budget)?;
        validate_input(encoded_png.as_ref(), parameters, configuration)?;
        Ok(Self {
            checkpoint: Arc::new(SvgCheckpoint {
                document_id_encoding,
                node_id,
                revision: 0,
                network: Arc::new(source_network(node_id, parameters, encoded_png.as_ref())?),
                encoded_png,
                parameters,
                configuration,
                budget,
            }),
            pending: None,
            accepted: None,
        })
    }

    pub(crate) fn from_persisted_checkpoint(
        document_id_encoding: u64,
        node_id: NodeId,
        revision: u64,
        parameters: CpuSvgArtboardParameters,
        configuration: RenderConfig,
        budget: CpuSvgEvaluationBudget,
        input: CpuSvgEncodedPngInput,
    ) -> Result<Self, CpuSvgDocumentError> {
        let mut document = Self::with_input(
            document_id_encoding,
            node_id,
            parameters,
            configuration,
            budget,
            Some(input),
        )?;
        Arc::get_mut(&mut document.checkpoint)
            .ok_or(CpuSvgDocumentError::InvalidSourceTemplate)?
            .revision = revision;
        Ok(document)
    }

    pub fn detach_for_edit(&self) -> Self {
        Self {
            checkpoint: self.checkpoint.clone(),
            pending: None,
            accepted: None,
        }
    }

    pub fn revision(&self) -> u64 {
        self.checkpoint.revision
    }
    pub fn node_id(&self) -> NodeId {
        self.checkpoint.node_id
    }
    pub fn document_id_encoding(&self) -> u64 {
        self.checkpoint.document_id_encoding
    }
    pub fn network(&self) -> &NodeNetwork {
        &self.checkpoint.network
    }
    pub fn parameters(&self) -> CpuSvgArtboardParameters {
        self.checkpoint.parameters
    }
    pub fn configuration(&self) -> RenderConfig {
        self.checkpoint.configuration
    }

    pub fn encoded_png_input(&self) -> Option<&CpuSvgEncodedPngInput> {
        self.checkpoint.encoded_png.as_ref()
    }

    pub fn edit_state(&self) -> CpuSvgArtboardEditState {
        CpuSvgArtboardEditState {
            parameters: self.parameters(),
            image_placement: self
                .encoded_png_input()
                .map(CpuSvgEncodedPngInput::placement),
        }
    }

    pub fn apply_encoded_png(
        &mut self,
        expected_revision: u64,
        parameters: CpuSvgArtboardParameters,
        configuration: RenderConfig,
        input: CpuSvgEncodedPngInput,
    ) -> Result<bool, CpuSvgDocumentError> {
        self.apply_input(expected_revision, parameters, configuration, Some(input))
    }

    pub fn apply(
        &mut self,
        expected_revision: u64,
        parameters: CpuSvgArtboardParameters,
        configuration: RenderConfig,
    ) -> Result<bool, CpuSvgDocumentError> {
        self.apply_input(
            expected_revision,
            parameters,
            configuration,
            self.checkpoint.encoded_png.clone(),
        )
    }

    fn apply_input(
        &mut self,
        expected_revision: u64,
        parameters: CpuSvgArtboardParameters,
        configuration: RenderConfig,
        encoded_png: Option<CpuSvgEncodedPngInput>,
    ) -> Result<bool, CpuSvgDocumentError> {
        if expected_revision != self.revision() {
            return Err(CpuSvgDocumentError::StaleRevision);
        }
        validate(parameters, configuration, self.checkpoint.budget)?;
        validate_input(encoded_png.as_ref(), parameters, configuration)?;
        let same_input = same_input(encoded_png.as_ref(), self.checkpoint.encoded_png.as_ref());
        if same_input
            && same_parameters(parameters, self.parameters())
            && same_configuration(configuration, self.configuration())
        {
            return Ok(false);
        }
        let revision = self
            .revision()
            .checked_add(1)
            .ok_or(CpuSvgDocumentError::RevisionExhausted)?;
        let network = if same_input && same_parameters(parameters, self.parameters()) {
            self.checkpoint.network.clone()
        } else {
            Arc::new(source_network(
                self.node_id(),
                parameters,
                encoded_png.as_ref(),
            )?)
        };
        self.checkpoint = Arc::new(SvgCheckpoint {
            document_id_encoding: self.document_id_encoding(),
            node_id: self.node_id(),
            revision,
            network,
            encoded_png,
            parameters,
            configuration,
            budget: self.checkpoint.budget,
        });
        self.pending = None;
        Ok(true)
    }

    pub fn submit(&mut self) -> CpuSvgEvaluation {
        let submission = Arc::new(());
        self.pending = Some(submission.clone());
        CpuSvgEvaluation {
            checkpoint: self.checkpoint.clone(),
            submission,
        }
    }

    pub fn cancel(&mut self) -> bool {
        self.pending.take().is_some()
    }
    pub fn is_pending(&self) -> bool {
        self.pending.is_some()
    }
    pub fn accepted(&self) -> Option<&AcceptedCpuSvgOutput> {
        self.accepted.as_ref()
    }
    pub fn accepted_is_current(&self) -> bool {
        self.accepted
            .as_ref()
            .is_some_and(|accepted| Arc::ptr_eq(&accepted.checkpoint, &self.checkpoint))
    }

    pub fn owns_current_output(&self, output: &AcceptedCpuSvgOutput) -> bool {
        Arc::ptr_eq(&output.checkpoint, &self.checkpoint)
            && self
                .accepted
                .as_ref()
                .is_some_and(|accepted| Arc::ptr_eq(&accepted.output, &output.output))
    }

    pub fn accept(
        &mut self,
        completion: CpuSvgCompletion,
    ) -> Result<&AcceptedCpuSvgOutput, CpuSvgAcceptanceError> {
        if !Arc::ptr_eq(&completion.checkpoint, &self.checkpoint)
            || !self
                .pending
                .as_ref()
                .is_some_and(|pending| Arc::ptr_eq(pending, &completion.submission))
        {
            return Err(CpuSvgAcceptanceError::ForeignOrStaleCompletion);
        }
        self.pending = None;
        let output = completion
            .result
            .map_err(CpuSvgAcceptanceError::Evaluation)?;
        let accepted = self.accepted.insert(AcceptedCpuSvgOutput {
            checkpoint: completion.checkpoint,
            output: Arc::new(output),
        });
        Ok(accepted)
    }
}

#[derive(Clone)]
pub struct AcceptedCpuSvgOutput {
    checkpoint: Arc<SvgCheckpoint>,
    output: Arc<RenderOutput>,
}

impl AcceptedCpuSvgOutput {
    pub fn output(&self) -> &RenderOutput {
        &self.output
    }
    pub fn output_lease(&self) -> Arc<RenderOutput> {
        self.output.clone()
    }
    pub fn revision(&self) -> u64 {
        self.checkpoint.revision
    }
    pub fn configuration(&self) -> RenderConfig {
        self.checkpoint.configuration
    }
    pub fn parameters(&self) -> CpuSvgArtboardParameters {
        self.checkpoint.parameters
    }
    pub fn encoded_png_input(&self) -> Option<&CpuSvgEncodedPngInput> {
        self.checkpoint.encoded_png.as_ref()
    }
    pub fn document_id_encoding(&self) -> u64 {
        self.checkpoint.document_id_encoding
    }
    pub fn node_id(&self) -> NodeId {
        self.checkpoint.node_id
    }
}

pub struct CpuSvgEvaluation {
    checkpoint: Arc<SvgCheckpoint>,
    submission: Arc<()>,
}

pub struct CpuSvgCompletion {
    checkpoint: Arc<SvgCheckpoint>,
    submission: Arc<()>,
    result: Result<RenderOutput, CpuSvgEvaluationError>,
}

impl CpuSvgCompletion {
    pub fn result(&self) -> Result<&RenderOutput, &CpuSvgEvaluationError> {
        self.result.as_ref()
    }
}

struct SvgPreferences(u32);
impl GetEditorPreferences for SvgPreferences {
    fn max_render_region_area(&self) -> u32 {
        self.0
    }
}

impl CpuSvgEvaluation {
    pub fn network(&self) -> &NodeNetwork {
        &self.checkpoint.network
    }

    pub async fn evaluate(self) -> CpuSvgCompletion {
        let result = evaluate_cpu_svg(
            &self.checkpoint.network,
            self.checkpoint.configuration,
            self.checkpoint.budget,
            self.checkpoint
                .encoded_png
                .as_ref()
                .map(|input| (self.checkpoint.node_id, input)),
        )
        .await;
        CpuSvgCompletion {
            checkpoint: self.checkpoint,
            submission: self.submission,
            result,
        }
    }
}

#[derive(Clone, Default)]
pub(crate) struct SavedGraphResources {
    hashes: BTreeMap<ResourceId, ResourceHash>,
    bytes: BTreeMap<ResourceHash, Resource>,
    image_sizes: BTreeMap<ResourceId, UVec2>,
}

impl SavedGraphResources {
    pub(crate) fn insert(&mut self, id: ResourceId, resource: Resource) {
        let hash = resource.hash();
        self.hashes.insert(id, hash);
        self.bytes.entry(hash).or_insert(resource);
    }

    pub(crate) fn insert_image(&mut self, id: ResourceId, resource: Resource, size: UVec2) {
        self.insert(id, resource);
        self.image_sizes.insert(id, size);
    }

    pub(crate) fn image_size(&self, id: ResourceId) -> Option<UVec2> {
        self.image_sizes.get(&id).copied()
    }

    pub(crate) fn resource(&self, id: ResourceId) -> Option<&Resource> {
        self.hashes.get(&id).and_then(|hash| self.bytes.get(hash))
    }

    fn is_empty(&self) -> bool {
        self.hashes.is_empty()
    }
}

impl LoadResource for SavedGraphResources {
    fn load(&self, hash: ResourceHash) -> ResourceFuture<'_> {
        Box::pin(std::future::ready(self.bytes.get(&hash).cloned()))
    }
}

pub(crate) async fn evaluate_cpu_svg(
    network: &NodeNetwork,
    configuration: RenderConfig,
    budget: CpuSvgEvaluationBudget,
    encoded_png: Option<(NodeId, &CpuSvgEncodedPngInput)>,
) -> Result<RenderOutput, CpuSvgEvaluationError> {
    evaluate_cpu_svg_with_resources(
        network,
        configuration,
        budget,
        encoded_png,
        &SavedGraphResources::default(),
    )
    .await
}

pub(crate) async fn evaluate_cpu_svg_with_resources(
    network: &NodeNetwork,
    configuration: RenderConfig,
    budget: CpuSvgEvaluationBudget,
    encoded_png: Option<(NodeId, &CpuSvgEncodedPngInput)>,
    resources: &SavedGraphResources,
) -> Result<RenderOutput, CpuSvgEvaluationError> {
    execute_checked_cpu_svg(
        network,
        configuration,
        budget,
        encoded_png,
        resources,
        budget.max_viewport_pixels,
    )
    .await
    .map(|(output, _)| output)
}

pub(crate) struct CanvasGraphRender {
    pub render: RenderOutput,
    pub path_sources: HashMap<NodeId, Vector>,
}

pub(crate) async fn evaluate_cpu_canvas_with_path_sources(
    network: &NodeNetwork,
    configuration: RenderConfig,
    budget: CpuSvgEvaluationBudget,
    resources: &SavedGraphResources,
    path_owners: &[NodeId],
    max_render_region_area: u32,
) -> Result<CanvasGraphRender, CpuSvgEvaluationError> {
    let (render, executor) = execute_checked_cpu_svg(
        network,
        configuration,
        budget,
        None,
        resources,
        max_render_region_area,
    )
    .await?;
    Ok(CanvasGraphRender {
        render,
        path_sources: read_path_source_monitors(&executor, path_owners),
    })
}

fn read_path_source_monitors(
    executor: &DynamicExecutor,
    path_owners: &[NodeId],
) -> HashMap<NodeId, Vector> {
    path_owners
        .iter()
        .filter_map(|&owner| {
            let record = executor
                .introspect(&[owner, crate::registry::PATH_CONTENT_MONITOR])
                .ok()?;
            let source = if let Some(record) =
                record.downcast_ref::<IORecord<Context<'static>, List<Vector>>>()
            {
                record.output.element(0).cloned().unwrap_or_default()
            } else {
                record
                    .downcast_ref::<IORecord<Context<'static>, Item<Vector>>>()?
                    .output
                    .element()
                    .clone()
            };
            Some((owner, source))
        })
        .collect()
}

async fn execute_checked_cpu_svg(
    network: &NodeNetwork,
    configuration: RenderConfig,
    budget: CpuSvgEvaluationBudget,
    encoded_png: Option<(NodeId, &CpuSvgEncodedPngInput)>,
    resources: &SavedGraphResources,
    max_render_region_area: u32,
) -> Result<(RenderOutput, DynamicExecutor), CpuSvgEvaluationError> {
    AssertUnwindSafe(async {
        // Both resource paths use memory-only proxies to keep rendering independent
        // of filesystem or host-service access.
        let mut application_io = PlatformApplicationIo::default();
        if let Some((_, input)) = encoded_png {
            if !resources.is_empty() {
                return Err(CpuSvgEvaluationError::UnexpectedContract);
            }
            let storage = HashMapResourceStorage::new();
            storage.store(input.source.encoded_bytes().as_ref());
            application_io.inject_resource_proxy(Box::new(storage));
        } else if !resources.is_empty() {
            application_io.inject_resource_proxy(Box::new(resources.clone()));
        }
        let (output, executor) = execute_source_render(
            network,
            configuration,
            max_render_region_area.min(budget.max_viewport_pixels),
            Arc::new(application_io),
            encoded_png,
            resources,
        )
        .await?;
        let RenderOutputType::Svg { svg, image_data } = &output.data else {
            return Err(CpuSvgEvaluationError::UnexpectedOutput);
        };
        if !image_data.is_empty() {
            return Err(CpuSvgEvaluationError::UnexpectedOutput);
        }
        if svg.len() > budget.max_output_bytes {
            return Err(CpuSvgEvaluationError::OutputBudgetExceeded);
        }
        Ok((output, executor))
    })
    .catch_unwind()
    .await
    .unwrap_or_else(|payload| Err(source_render_panic(payload)))
}

pub(crate) async fn evaluate_merge_thumbnail(
    network: &NodeNetwork,
    configuration: RenderConfig,
    budget: CpuSvgEvaluationBudget,
    owner: NodeId,
    monitor: NodeId,
    resources: &SavedGraphResources,
) -> Result<String, CpuSvgEvaluationError> {
    AssertUnwindSafe(async {
        let mut application_io = PlatformApplicationIo::default();
        if !resources.is_empty() {
            application_io.inject_resource_proxy(Box::new(resources.clone()));
        }
        let (_, executor) = execute_source_render(
            network,
            configuration,
            budget.max_viewport_pixels,
            Arc::new(application_io),
            None,
            resources,
        )
        .await?;
        let observed = executor
            .introspect(&[owner, monitor])
            .map_err(|_| CpuSvgEvaluationError::UnexpectedLayerMonitor)?;
        let content = &observed
            .downcast_ref::<IORecord<Context<'static>, List<Graphic>>>()
            .ok_or(CpuSvgEvaluationError::UnexpectedLayerMonitor)?
            .output;
        let owner_path = NodeIdPath::from(vec![owner]);
        if (0..content.len()).any(|index| {
            content.attribute::<NodeIdPath>(ATTR_EDITOR_LAYER_PATH, index) != Some(&owner_path)
        }) {
            return Err(CpuSvgEvaluationError::UnexpectedLayerMonitor);
        }
        if content.render_complexity() > 1000 {
            return Err(CpuSvgEvaluationError::LayerThumbnailComplexity);
        }
        let bounds = match graphic_list_bounding_box(content, DAffine2::IDENTITY) {
            RenderBoundingBox::Rectangle(bounds) if bounds[0] != bounds[1] => bounds,
            _ => [DVec2::ZERO, DVec2::ONE],
        };
        let size = bounds[1] - bounds[0];
        let center = bounds[0] + size / 2.;
        let half_extent = DVec2::new(size.x.max(size.y * 1.5), size.y.max(size.x / 1.5)) / 2.;
        let [min, max] = [center - half_extent, center + half_extent];
        if !min.is_finite() || !max.is_finite() || (max - min).min_element() <= 0. {
            return Err(CpuSvgEvaluationError::UnexpectedLayerMonitor);
        }
        let mut render = SvgRender::new();
        content.render_svg(
            &mut render,
            &RenderParams {
                footprint: Footprint {
                    transform: DAffine2::from_translation(min),
                    resolution: UVec2::new((max.x - min.x) as u32, (max.y - min.y) as u32),
                    quality: RenderQuality::Full,
                },
                thumbnail: true,
                ..Default::default()
            },
        );
        render.format_svg(min, max);
        let resolution = configuration.viewport.resolution;
        // Native rasterization needs explicit dimensions to fit the source viewBox.
        let svg = render.svg.to_svg_string().replacen(
            "<svg ",
            &format!(
                r#"<svg width="{}" height="{}" "#,
                resolution.x, resolution.y
            ),
            1,
        );
        if svg.len() > budget.max_output_bytes {
            return Err(CpuSvgEvaluationError::OutputBudgetExceeded);
        }
        Ok(svg)
    })
    .catch_unwind()
    .await
    .unwrap_or_else(|payload| Err(source_render_panic(payload)))
}

fn source_render_panic(payload: Box<dyn std::any::Any + Send>) -> CpuSvgEvaluationError {
    let detail = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| {
            payload
                .downcast_ref::<&str>()
                .map(|detail| (*detail).to_owned())
        })
        .unwrap_or_else(|| "Non-string panic payload".to_owned());
    CpuSvgEvaluationError::SourcePanic(detail)
}

async fn execute_source_render(
    network: &NodeNetwork,
    configuration: RenderConfig,
    max_render_region_area: u32,
    application_io: Arc<PlatformApplicationIo>,
    encoded_png: Option<(NodeId, &CpuSvgEncodedPngInput)>,
    resources: &SavedGraphResources,
) -> Result<(RenderOutput, DynamicExecutor), CpuSvgEvaluationError> {
    let api = Arc::new(PlatformEditorApi {
        application_io: Some(application_io),
        editor_preferences: Box::new(SvgPreferences(max_render_region_area)),
        ..PlatformEditorApi::default()
    });
    let mut network =
        graphite_interpreted_executor::util::wrap_network_in_scope(network.clone(), api);
    graphite_preprocessor::Preprocessor::new()
        .preprocess(&mut network, &|id| resources.hashes.get(&id).copied())
        .map_err(|error| CpuSvgEvaluationError::Preprocessing(error.to_string()))?;
    let proto = Compiler {}
        .compile_single(network)
        .map_err(CpuSvgEvaluationError::Compilation)?;
    let executor = DynamicExecutor::new(proto)
        .await
        .map_err(|errors| CpuSvgEvaluationError::Construction(Box::new(errors)))?;
    if executor.input_type() != Some(graphite_graph_craft::concrete!(Context<'static>))
        || executor.output_type() != Some(graphite_std::future!(Item<RenderOutput>))
    {
        return Err(CpuSvgEvaluationError::UnexpectedContract);
    }
    let value = Executor::execute(&&executor, configuration.into_context())
        .await
        .map_err(|error| {
            CpuSvgEvaluationError::Execution(CpuSvgExecutionError(error.to_string()))
        })?;
    if let Some((node, input)) = encoded_png {
        validate_decoded_image(&executor, node, input)?;
    }
    match value {
        TaggedValue::RenderOutput(output) => Ok((output, executor)),
        _ => Err(CpuSvgEvaluationError::UnexpectedOutput),
    }
}

#[derive(Debug, thiserror::Error)]
pub enum CanvasGpuError {
    #[error("Graphite could not initialize the GPU Canvas renderer.")]
    Unavailable,
    #[error("Graphite requires a finite raster Canvas view.")]
    InvalidConfiguration,
    #[error("The Graphite viewport exceeds the raster rendering budget.")]
    ViewportBudgetExceeded,
    #[error("Graphite did not return pixels for the requested raster viewport.")]
    UnexpectedOutput,
    #[error("{0}")]
    Evaluation(#[from] CpuSvgEvaluationError),
}

#[derive(Clone, Copy, Debug)]
pub struct BasicBrushStyle {
    pub color: Color,
    pub diameter: f64,
    pub hardness: f64,
    pub flow: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct BasicBrushRenderBudget {
    pub viewport: CpuSvgEvaluationBudget,
    pub strokes: crate::raster::BrushStrokeBudget,
    pub max_work: u64,
}

#[derive(Debug, thiserror::Error)]
pub enum BasicBrushRenderError {
    #[error("The brush renderer requires an axis-aligned, uniformly scaled raster viewport.")]
    InvalidFootprint,
    #[error("The brush style exceeds the finite range of the pinned rasterizer.")]
    InvalidStyle,
    #[error("The brush preview exceeds the padded tile or sample work budget.")]
    BudgetExceeded,
    #[error("The pinned Brush Strokes or Basic Brush template is unavailable.")]
    MissingTemplate,
    #[error(transparent)]
    Strokes(#[from] crate::raster::BrushStrokesError),
    #[error(transparent)]
    Canvas(#[from] CanvasGpuError),
}

pub struct CanvasGpuRenderer {
    application_io: Arc<PlatformApplicationIo>,
}

impl CanvasGpuRenderer {
    pub async fn new() -> Result<Self, CanvasGpuError> {
        let application_io = AssertUnwindSafe(PlatformApplicationIo::new())
            .catch_unwind()
            .await
            .map_err(|_| CanvasGpuError::Unavailable)?;
        if application_io.gpu_executor().is_none() {
            return Err(CanvasGpuError::Unavailable);
        }
        Ok(Self {
            application_io: Arc::new(application_io),
        })
    }

    pub async fn render_basic_brush(
        &self,
        strokes: Vec<Stroke>,
        style: BasicBrushStyle,
        configuration: RenderConfig,
        budget: BasicBrushRenderBudget,
    ) -> Result<RenderOutput, BasicBrushRenderError> {
        validate_basic_brush_work(&strokes, style, configuration, budget)?;
        let network = basic_brush_network(strokes, style)?;
        Ok(self
            .render(
                &network,
                configuration,
                budget.viewport,
                &SavedGraphResources::default(),
            )
            .await?)
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn metal_adapter_name(&self) -> Option<String> {
        let info = self
            .application_io
            .gpu_executor()?
            .context()
            .adapter
            .get_info();
        (info.backend.to_str() == "metal").then_some(info.name)
    }

    pub(crate) async fn render(
        &self,
        network: &NodeNetwork,
        configuration: RenderConfig,
        budget: CpuSvgEvaluationBudget,
        resources: &SavedGraphResources,
    ) -> Result<RenderOutput, CanvasGpuError> {
        self.render_with_path_sources(
            network,
            configuration,
            budget,
            resources,
            &[],
            budget.max_viewport_pixels,
        )
        .await
        .map(|output| output.render)
    }

    pub(crate) async fn render_with_path_sources(
        &self,
        network: &NodeNetwork,
        configuration: RenderConfig,
        budget: CpuSvgEvaluationBudget,
        resources: &SavedGraphResources,
        path_owners: &[NodeId],
        max_render_region_area: u32,
    ) -> Result<CanvasGraphRender, CanvasGpuError> {
        if configuration.export_format != ExportFormat::Raster
            || configuration.for_export
            || configuration.for_eyedropper
            || configuration.render_mode == RenderMode::SvgPreview
        {
            return Err(CanvasGpuError::InvalidConfiguration);
        }
        validate_viewport_configuration(configuration, budget).map_err(|error| match error {
            CpuSvgDocumentError::ViewportBudgetExceeded => CanvasGpuError::ViewportBudgetExceeded,
            _ => CanvasGpuError::InvalidConfiguration,
        })?;
        let executor = self
            .application_io
            .gpu_executor()
            .ok_or(CanvasGpuError::Unavailable)?;
        let resolution = configuration.viewport.resolution;
        if resolution.max_element() > executor.context().device.limits().max_texture_dimension_2d {
            return Err(CanvasGpuError::ViewportBudgetExceeded);
        }
        AssertUnwindSafe(async {
            let application_io = if resources.is_empty() {
                self.application_io.clone()
            } else {
                let mut application_io =
                    PlatformApplicationIo::new_with_context(executor.context().clone());
                application_io.inject_resource_proxy(Box::new(resources.clone()));
                Arc::new(application_io)
            };
            let (RenderOutput { data, metadata }, graph) = execute_source_render(
                network,
                configuration,
                max_render_region_area.min(budget.max_viewport_pixels),
                application_io,
                None,
                resources,
            )
            .await?;
            let RenderOutputType::Texture(texture) = data else {
                return Err(CanvasGpuError::UnexpectedOutput);
            };
            if texture.width() != resolution.x || texture.height() != resolution.y {
                return Err(CanvasGpuError::UnexpectedOutput);
            }
            let path_sources = read_path_source_monitors(&graph, path_owners);
            drop(graph);
            let raster = Raster::new_gpu(texture)
                .convert(Footprint::BOUNDLESS, executor)
                .await;
            let (data, width, height) = raster.to_flat_u8();
            if width != resolution.x
                || height != resolution.y
                || u64::try_from(data.len()).ok() != Some(u64::from(width) * u64::from(height) * 4)
            {
                return Err(CanvasGpuError::UnexpectedOutput);
            }
            Ok(CanvasGraphRender {
                render: RenderOutput {
                    data: RenderOutputType::Buffer {
                        data,
                        width,
                        height,
                    },
                    metadata,
                },
                path_sources,
            })
        })
        .catch_unwind()
        .await
        .unwrap_or_else(|payload| Err(source_render_panic(payload).into()))
    }
}

pub(crate) fn validate_basic_brush_work(
    strokes: &[Stroke],
    style: BasicBrushStyle,
    configuration: RenderConfig,
    budget: BasicBrushRenderBudget,
) -> Result<u64, BasicBrushRenderError> {
    let footprint = configuration.viewport;
    let transform = DAffine2::from_scale(DVec2::splat(configuration.scale)) * footprint.transform;
    let x_axis = transform.matrix2.x_axis;
    let y_axis = transform.matrix2.y_axis;
    let raster_scale = x_axis.x as f32;
    if configuration.export_format != ExportFormat::Raster
        || configuration.for_export
        || configuration.for_eyedropper
        || configuration.render_mode != RenderMode::Normal
        || !configuration.scale.is_finite()
        || configuration.scale <= 0.
        || !transform.is_finite()
        || raster_scale <= 0.
        || !raster_scale.is_finite()
        || x_axis.x != y_axis.y
        || x_axis.y != 0.
        || y_axis.x != 0.
        || footprint.resolution.min_element() == 0
    {
        return Err(BasicBrushRenderError::InvalidFootprint);
    }
    if ![style.diameter, style.hardness, style.flow]
        .into_iter()
        .all(f64::is_finite)
        || !style
            .color
            .to_gamma_srgb_channels()
            .into_iter()
            .all(f32::is_finite)
        || !(style.diameter.max(0.) as f32).is_finite()
        || !((style.diameter.max(0.) * x_axis.x) as f32).is_finite()
    {
        return Err(BasicBrushRenderError::InvalidStyle);
    }
    crate::raster::validate_brush_stroke_samples(strokes.iter(), budget.strokes)?;
    if u64::from(footprint.resolution.x) * u64::from(footprint.resolution.y)
        > u64::from(budget.viewport.max_viewport_pixels)
    {
        return Err(BasicBrushRenderError::BudgetExceeded);
    }

    let tile_size = f64::from(TILE_SIZE);
    let device_start = -transform.translation;
    let device_end = device_start + footprint.resolution.as_dvec2();
    let tile_start = (device_start / tile_size).floor();
    let tile_end = (device_end / tile_size).ceil();
    // The pinned tile walker visits neighboring signed tile coordinates.
    if !tile_start.is_finite()
        || !tile_end.is_finite()
        || [tile_start, tile_end]
            .iter()
            .any(|point| point.abs().max_element() > f64::from(i32::MAX - 1))
    {
        return Err(BasicBrushRenderError::InvalidFootprint);
    }
    let tiles = tile_end - tile_start;
    if tiles.min_element() < 1. || tiles.max_element() > f64::from(u32::MAX / TILE_SIZE) {
        return Err(BasicBrushRenderError::InvalidFootprint);
    }
    // A brush region adds two texels per side plus floor/ceil padding. Charging per tile
    // covers both merged and split render regions.
    let padded_tile = u64::from(TILE_SIZE + 6).pow(2);
    let texels = (tiles.x as u64 * tiles.y as u64).checked_mul(padded_tile);
    let pixels = texels.and_then(|area| area.checked_mul(strokes.len() as u64 + 2));
    let samples = strokes
        .iter()
        .map(|stroke| stroke.len() as u64)
        .sum::<u64>();
    // Each stylus segment can expand to at most 64 edges in the pinned pipeline.
    let work = pixels
        .and_then(|pixels| {
            samples
                .checked_mul(64)
                .and_then(|edges| pixels.checked_add(edges))
        })
        .filter(|&work| work <= budget.max_work)
        .ok_or(BasicBrushRenderError::BudgetExceeded)?;
    for (index, stroke) in strokes.iter().enumerate() {
        if stroke.position.iter().any(|&point| {
            let device = transform.transform_point2(point);
            !device.as_vec2().is_finite()
                || !((device - transform.translation).as_vec2()).is_finite()
        }) {
            return Err(crate::raster::BrushStrokesError::InvalidStroke { index }.into());
        }
    }
    Ok(work)
}

fn basic_brush_network(
    strokes: Vec<Stroke>,
    style: BasicBrushStyle,
) -> Result<NodeNetwork, BasicBrushRenderError> {
    use graphite_editor::messages::portfolio::document::node_graph::document_node_definitions::resolve_proto_node_type;

    let [strokes_id, brush_id, layer_id] = [1, 2, 3].map(NodeId);
    let mut strokes = resolve_proto_node_type(brush_strokes::IDENTIFIER)
        .ok_or(BasicBrushRenderError::MissingTemplate)?
        .node_template_input_override([
            Some(NodeInput::value(TaggedValue::Strokes(strokes), false)),
            Some(NodeInput::value(TaggedValue::Color(style.color), false)),
            Some(NodeInput::value(TaggedValue::Number(style.diameter), false)),
            Some(NodeInput::value(TaggedValue::Number(style.hardness), false)),
            Some(NodeInput::value(TaggedValue::Number(style.flow), false)),
        ]);
    let mut brush = resolve_proto_node_type(basic_brush::IDENTIFIER)
        .ok_or(BasicBrushRenderError::MissingTemplate)?
        .node_template_input_override([
            Some(NodeInput::node(strokes_id, 0)),
            Some(NodeInput::value(
                TaggedValue::BrushCache(BrushCache::default()),
                false,
            )),
        ]);
    // The pinned Canvas boundary memoizes the layer's Graphic list.
    let mut layer = crate::registry::merge_node_definition()
        .ok_or(BasicBrushRenderError::MissingTemplate)?
        .node_template_input_override([None, Some(NodeInput::node(brush_id, 0))]);
    strokes.normalize_stored_types();
    brush.normalize_stored_types();
    layer.normalize_stored_types();
    Ok(NodeNetwork {
        nodes: [
            (strokes_id, strokes.into_parts().0),
            (brush_id, brush.into_parts().0),
            (layer_id, layer.into_parts().0),
        ]
        .into_iter()
        .collect(),
        exports: vec![NodeInput::node(layer_id, 0)],
        ..Default::default()
    })
}

fn source_network(
    node_id: NodeId,
    parameters: CpuSvgArtboardParameters,
    encoded_png: Option<&CpuSvgEncodedPngInput>,
) -> Result<NodeNetwork, CpuSvgDocumentError> {
    // This fixture is emitted and round-tripped by the pinned editor's public template
    // API. Loading it avoids a second handwritten definition or production editor owner.
    let mut network: NodeNetwork = serde_json::from_str(include_str!("artboard-template.json"))
        .map_err(|_| CpuSvgDocumentError::InvalidSourceTemplate)?;
    let source_id = NodeId(7001);
    if network.nodes.len() != 1 || network.exports != vec![NodeInput::node(source_id, 0)] {
        return Err(CpuSvgDocumentError::InvalidSourceTemplate);
    }
    let mut node = network
        .nodes
        .remove(&source_id)
        .ok_or(CpuSvgDocumentError::InvalidSourceTemplate)?;
    for (index, value) in [
        (2, TaggedValue::DVec2(parameters.location)),
        (3, TaggedValue::DVec2(parameters.dimensions)),
        (4, TaggedValue::Color(parameters.background)),
        (5, TaggedValue::Bool(parameters.clip)),
    ] {
        let input = node
            .inputs
            .get_mut(index)
            .ok_or(CpuSvgDocumentError::InvalidSourceTemplate)?;
        let Some(original) = input.as_value() else {
            return Err(CpuSvgDocumentError::InvalidSourceTemplate);
        };
        if std::mem::discriminant(original) != std::mem::discriminant(&value) {
            return Err(CpuSvgDocumentError::InvalidSourceTemplate);
        }
        *input = NodeInput::value(value, false);
    }
    if let Some(input) = encoded_png {
        let [resource_id, decode_id, placement_id] = encoded_png_node_ids(node_id)?;
        let mut placement: DocumentNode =
            serde_json::from_str(include_str!("replace-transform-template.json"))
                .map_err(|_| CpuSvgDocumentError::InvalidSourceTemplate)?;
        if placement.implementation
            != DocumentNodeImplementation::ProtoNode(replace_transform::IDENTIFIER)
            || placement.inputs.len() != 2
            || placement
                .inputs
                .get(1)
                .and_then(NodeInput::as_value)
                .is_none_or(|value| !matches!(value, TaggedValue::DAffine2(_)))
        {
            return Err(CpuSvgDocumentError::InvalidSourceTemplate);
        }
        placement.inputs = vec![
            NodeInput::node(decode_id, 0),
            NodeInput::value(TaggedValue::DAffine2(input.placement), false),
        ];
        let content = node
            .inputs
            .get_mut(1)
            .ok_or(CpuSvgDocumentError::InvalidSourceTemplate)?;
        *content = NodeInput::node(placement_id, 0);
        network.nodes.extend([
            (
                resource_id,
                DocumentNode {
                    inputs: vec![
                        NodeInput::scope(editor_api::IDENTIFIER.as_static_str()),
                        NodeInput::value(
                            TaggedValue::ResourceHash(ResourceHash::from(
                                input.source.encoded_bytes().as_ref(),
                            )),
                            false,
                        ),
                    ],
                    implementation: DocumentNodeImplementation::ProtoNode(resource::IDENTIFIER),
                    ..DocumentNode::default()
                },
            ),
            (
                decode_id,
                DocumentNode {
                    inputs: vec![NodeInput::node(resource_id, 0)],
                    implementation: DocumentNodeImplementation::ProtoNode(decode_image::IDENTIFIER),
                    ..DocumentNode::default()
                },
            ),
            (placement_id, placement),
        ]);
    }
    network.nodes.insert(node_id, node);
    network.exports = vec![NodeInput::node(node_id, 0)];
    Ok(network)
}

fn validate_decoded_image(
    executor: &DynamicExecutor,
    node_id: NodeId,
    input: &CpuSvgEncodedPngInput,
) -> Result<(), CpuSvgEvaluationError> {
    // WriteAttribute in the authentic Artboard template promotes its Item to List.
    // Inspecting the existing monitor after execution avoids another pixel decode.
    let monitored = executor
        .introspect(&[node_id, NodeId(3)])
        .map_err(|_| CpuSvgEvaluationError::UnexpectedDecodedImage)?;
    let observed = monitored
        .downcast_ref::<IORecord<Context<'static>, List<Artboard>>>()
        .ok_or(CpuSvgEvaluationError::UnexpectedDecodedImage)?;
    if observed.output.len() != 1 {
        return Err(CpuSvgEvaluationError::UnexpectedDecodedImage);
    }
    let content = observed
        .output
        .element(0)
        .ok_or(CpuSvgEvaluationError::UnexpectedDecodedImage)?
        .as_graphic_list();
    if content.len() != 1 {
        return Err(CpuSvgEvaluationError::UnexpectedDecodedImage);
    }
    let (raster, placement) = match content.element(0) {
        Some(Graphic::RasterCPU(item)) => {
            (item.element(), item.attribute::<DAffine2>(ATTR_TRANSFORM))
        }
        Some(Graphic::RasterCPUList(list)) if list.len() == 1 => (
            list.element(0)
                .ok_or(CpuSvgEvaluationError::UnexpectedDecodedImage)?,
            list.attribute::<DAffine2>(ATTR_TRANSFORM, 0),
        ),
        _ => return Err(CpuSvgEvaluationError::UnexpectedDecodedImage),
    };
    let image = raster.data();
    if image.width == 0 && image.height == 0 && image.data.is_empty() {
        return Err(CpuSvgEvaluationError::SourceDecodeFailed);
    }
    let pixels = u64::from(input.source.width()) * u64::from(input.source.height());
    if image.width != input.source.width()
        || image.height != input.source.height()
        || u64::try_from(image.data.len()).ok() != Some(pixels)
        || placement.is_none_or(|placement| {
            placement.to_cols_array().map(f64::to_bits)
                != input.placement.to_cols_array().map(f64::to_bits)
        })
    {
        return Err(CpuSvgEvaluationError::UnexpectedDecodedImage);
    }
    Ok(())
}

fn same_input(
    first: Option<&CpuSvgEncodedPngInput>,
    second: Option<&CpuSvgEncodedPngInput>,
) -> bool {
    match (first, second) {
        (None, None) => true,
        (Some(first), Some(second)) => {
            Arc::ptr_eq(&first.source, &second.source)
                && first.placement.to_cols_array().map(f64::to_bits)
                    == second.placement.to_cols_array().map(f64::to_bits)
        }
        _ => false,
    }
}

fn validate_placement(placement: DAffine2) -> Result<(), CpuSvgDocumentError> {
    if !placement.is_finite() {
        return Err(CpuSvgDocumentError::InvalidPlacement);
    }
    Ok(())
}

fn validate_input(
    input: Option<&CpuSvgEncodedPngInput>,
    parameters: CpuSvgArtboardParameters,
    configuration: RenderConfig,
) -> Result<(), CpuSvgDocumentError> {
    let Some(input) = input else {
        return Ok(());
    };
    validate_placement(input.placement)?;
    let physical =
        DAffine2::from_scale(DVec2::splat(configuration.scale)) * configuration.viewport.transform;
    let logical = DAffine2::from_scale(DVec2::splat(1. / configuration.scale)) * physical;
    let location = parameters
        .location
        .min(parameters.location + parameters.dimensions);
    let artwork = DAffine2::from_translation(location) * input.placement;
    let transformations = [input.placement, artwork, logical * artwork];
    if transformations.into_iter().any(|transform| {
        !transform.is_finite()
            || [DVec2::ZERO, DVec2::X, DVec2::Y, DVec2::ONE]
                .into_iter()
                .any(|point| !transform.transform_point2(point).is_finite())
    }) {
        return Err(CpuSvgDocumentError::InvalidPlacement);
    }
    Ok(())
}

// Original CacheHash and serialization distinguish signed zeros. Numeric equality
// would discard an edit and could incorrectly reuse a different source network.
fn same_parameters(first: CpuSvgArtboardParameters, second: CpuSvgArtboardParameters) -> bool {
    first.location.to_array().map(f64::to_bits) == second.location.to_array().map(f64::to_bits)
        && first.dimensions.to_array().map(f64::to_bits)
            == second.dimensions.to_array().map(f64::to_bits)
        && [
            first.background.r(),
            first.background.g(),
            first.background.b(),
            first.background.a(),
        ]
        .map(f32::to_bits)
            == [
                second.background.r(),
                second.background.g(),
                second.background.b(),
                second.background.a(),
            ]
            .map(f32::to_bits)
        && first.clip == second.clip
}

fn same_configuration(first: RenderConfig, second: RenderConfig) -> bool {
    first.viewport.transform.to_cols_array().map(f64::to_bits)
        == second.viewport.transform.to_cols_array().map(f64::to_bits)
        && first.viewport.resolution == second.viewport.resolution
        && first.viewport.quality == second.viewport.quality
        && first.scale.to_bits() == second.scale.to_bits()
        && first.time.time.to_bits() == second.time.time.to_bits()
        && first.time.animation_time == second.time.animation_time
        && first.pointer.to_array().map(f64::to_bits) == second.pointer.to_array().map(f64::to_bits)
        && first.render_mode == second.render_mode
        && first.export_format == second.export_format
        && first.for_export == second.for_export
        && first.for_eyedropper == second.for_eyedropper
}

pub(crate) fn validate_svg_configuration(
    configuration: RenderConfig,
    budget: CpuSvgEvaluationBudget,
) -> Result<(), CpuSvgDocumentError> {
    if configuration.export_format != ExportFormat::Svg
        || configuration.render_mode != RenderMode::Normal
        || !configuration.for_export
        || configuration.for_eyedropper
    {
        return Err(CpuSvgDocumentError::InvalidConfiguration);
    }
    validate_viewport_configuration(configuration, budget)
}

fn validate_viewport_configuration(
    configuration: RenderConfig,
    budget: CpuSvgEvaluationBudget,
) -> Result<(), CpuSvgDocumentError> {
    let scale = configuration.scale;
    let viewport = configuration.viewport;
    let reciprocal = 1. / scale;
    let physical = DAffine2::from_scale(DVec2::splat(scale)) * viewport.transform;
    let logical = DAffine2::from_scale(DVec2::splat(reciprocal)) * physical;
    let resolution = viewport.resolution.as_dvec2() / scale;
    if !scale.is_finite()
        || scale <= 0.
        || !reciprocal.is_finite()
        || !viewport.transform.is_finite()
        || !physical.is_finite()
        || !logical.is_finite()
        || !viewport.transform.matrix2.x_axis.length().is_finite()
        || !resolution.is_finite()
        || resolution.min_element() <= 0.
        || !configuration.time.time.is_finite()
        || !configuration.pointer.is_finite()
    {
        return Err(CpuSvgDocumentError::InvalidConfiguration);
    }
    let pixels = u64::from(viewport.resolution.x) * u64::from(viewport.resolution.y);
    if pixels > u64::from(budget.max_viewport_pixels) {
        return Err(CpuSvgDocumentError::ViewportBudgetExceeded);
    }
    Ok(())
}

fn validate(
    parameters: CpuSvgArtboardParameters,
    configuration: RenderConfig,
    budget: CpuSvgEvaluationBudget,
) -> Result<(), CpuSvgDocumentError> {
    validate_svg_configuration(configuration, budget)?;
    let scale = configuration.scale;
    let physical = DAffine2::from_scale(DVec2::splat(scale)) * configuration.viewport.transform;
    let logical = DAffine2::from_scale(DVec2::splat(1. / scale)) * physical;
    if !parameters.location.is_finite()
        || !parameters.dimensions.is_finite()
        || !(parameters.location + parameters.dimensions).is_finite()
    {
        return Err(CpuSvgDocumentError::InvalidGeometry);
    }
    let location = parameters
        .location
        .min(parameters.location + parameters.dimensions);
    let dimensions = parameters.dimensions.abs().max(DVec2::ONE);
    let translated = physical * DAffine2::from_translation(location);
    let source_content = DAffine2::from_translation(parameters.location) * physical;
    if !(location + dimensions).is_finite()
        || !translated.is_finite()
        || !source_content.is_finite()
        || [
            location,
            location + dimensions,
            DVec2::new(location.x, location.y + dimensions.y),
            DVec2::new(location.x + dimensions.x, location.y),
        ]
        .into_iter()
        .any(|point| {
            !physical.transform_point2(point).is_finite()
                || !logical.transform_point2(point).is_finite()
        })
    {
        return Err(CpuSvgDocumentError::InvalidGeometry);
    }
    let color = parameters.background;
    if [color.r(), color.g(), color.b(), color.a()]
        .into_iter()
        .any(|channel| !channel.is_finite())
        || color
            .to_gamma_srgb_channels()
            .into_iter()
            .any(|channel| !channel.is_finite())
        || (color.a() < 1. && !(color.a() * 1000.).is_finite())
    {
        return Err(CpuSvgDocumentError::InvalidBackground);
    }
    Ok(())
}

#[cfg(test)]
#[path = "evaluate_tests.rs"]
mod tests;

pub(crate) fn encoded_png_node_ids(node_id: NodeId) -> Result<[NodeId; 3], CpuSvgDocumentError> {
    let mut identifiers = [7102, 7103, 7104, 7105]
        .into_iter()
        .map(NodeId)
        .filter(|identifier| *identifier != node_id);
    Ok([
        identifiers
            .next()
            .ok_or(CpuSvgDocumentError::InvalidSourceTemplate)?,
        identifiers
            .next()
            .ok_or(CpuSvgDocumentError::InvalidSourceTemplate)?,
        identifiers
            .next()
            .ok_or(CpuSvgDocumentError::InvalidSourceTemplate)?,
    ])
}
