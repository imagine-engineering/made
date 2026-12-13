use crate::numeric_input::{NumberInputConstraints, NumberInputError, evaluate_number_input};

fn original_real(expression: &str) -> f64 {
    graphite_math_parser::evaluate(expression)
        .expect("original parser accepts this expression")
        .expect("original evaluator accepts this expression")
        .as_real()
        .expect("original result is real")
}

#[test]
fn at_gra_node_001_3_nc01_animation_seconds_are_independent_of_wall_time() {
    use crate::Input;
    use graphite_core_types::{
        Node, OwnedContextImpl,
        list::{Item, List},
    };
    use graphite_std::animation::{AnimationTimeNode, AnimationTimeNodeMapped};
    futures::executor::block_on(async {
        let rate =
            |value| Item::new_from_element(value).with_attribute("origin", String::from("rate"));
        let scalar = AnimationTimeNode::new(Input(()), Input(rate(2.)));
        assert_eq!(scalar.eval(None).await, Item::new_from_element(0.));
        for wall_time in [0., 1_699_999_999_987.] {
            let context = OwnedContextImpl::default()
                .with_real_time(wall_time)
                .with_animation_time(0.5005)
                .into_context();
            assert_eq!(
                scalar.eval(context.clone()).await,
                Item::new_from_element(1.001)
            );
            for values in [vec![], vec![-1., 2., 0., 2.]] {
                let rates: List<f64> = values.iter().copied().map(rate).collect();
                let expected: List<f64> = values
                    .into_iter()
                    .map(|value| Item::new_from_element(value * 0.5005))
                    .collect();
                let output = AnimationTimeNodeMapped::new(Input(()), Input(rates))
                    .eval(context.clone())
                    .await;
                assert_eq!(output, expected);
            }
        }
    });
}

#[test]
fn at_gra_node_206_207_208_3_nc26_assertions_keep_order_and_attributes() {
    use crate::Input;
    use graphite_core_types::{
        Context, Node,
        list::{Item, List},
    };
    use graphite_math_nodes::{
        AsIntegerNode, AsIntegerNodeMapped, AsNumberNode, AsNumberNodeMapped,
    };
    futures::executor::block_on(async {
        let integer = Item::new_from_element(9_007_199_254_740_993_i64)
            .with_attribute("origin", String::from("integer"));
        let number =
            Item::new_from_element(-0.0_f64).with_attribute("origin", String::from("number"));
        let output = AsIntegerNode::new(Input(integer.clone()))
            .eval(Context::default())
            .await;
        assert_eq!(output, integer);
        let output = AsNumberNode::new(Input(number.clone()))
            .eval(Context::default())
            .await;
        assert_eq!(output.element().to_bits(), (-0.0_f64).to_bits());
        assert_eq!(output.attributes(), number.attributes());
        for values in [vec![], vec![i64::MIN, i64::MAX, 0, i64::MIN]] {
            let input: List<i64> = values
                .into_iter()
                .enumerate()
                .map(|(index, value)| Item::new_from_element(value).with_attribute("index", index))
                .collect();
            let output = AsIntegerNodeMapped::new(Input(input.clone()))
                .eval(Context::default())
                .await;
            assert_eq!(output, input);
        }
        for values in [vec![], vec![2.75, 0., -0., 2.75]] {
            let input: List<f64> = values
                .into_iter()
                .enumerate()
                .map(|(index, value)| Item::new_from_element(value).with_attribute("index", index))
                .collect();
            let output = AsNumberNodeMapped::new(Input(input.clone()))
                .eval(Context::default())
                .await;
            assert_eq!(output, input);
            assert!(
                output
                    .iter_element_values()
                    .zip(input.iter_element_values())
                    .all(|(actual, expected)| actual.to_bits() == expected.to_bits())
            );
        }
    });
}

#[test]
fn number_input_arithmetic_and_functions_use_original_expression_evaluation() {
    for (expression, expected) in [
        ("5+1*1+5", 11.),
        ("(5 + 3) * (2 + 6)", 64.),
        ("sqrt(16) + sqrt(9) * sqrt(4)", 10.),
        ("2sqrt(4)", 4.),
        ("sin(pi/2)", 1.),
        ("2^3", 8.),
        ("mod(-7, 3)", 2.),
    ] {
        let original = original_real(expression);
        assert!((original - expected).abs() <= 1e-10, "{expression}");
        let evaluated = evaluate_number_input(expression, NumberInputConstraints::default())
            .expect("same original expression is admitted");
        assert_eq!(evaluated.to_bits(), original.to_bits(), "{expression}");
    }
}

#[test]
fn number_input_scientific_notation_and_unicode_infinity_retain_source_values() {
    for (expression, expected) in [
        ("2e-1", 0.2),
        ("2E+1", 20.),
        ("2.5e3", 2500.),
        ("∞", f64::INFINITY),
        ("-∞", f64::NEG_INFINITY),
        ("1/0", f64::INFINITY),
    ] {
        assert_eq!(
            original_real(expression).to_bits(),
            expected.to_bits(),
            "{expression}"
        );
        assert_eq!(
            evaluate_number_input(expression, NumberInputConstraints::default())
                .expect("source real value")
                .to_bits(),
            expected.to_bits(),
            "{expression}"
        );
    }
    let bounded = NumberInputConstraints {
        minimum: Some(0.),
        maximum: Some(100.),
        is_integer: false,
    };
    assert_eq!(evaluate_number_input("∞", bounded), Ok(100.));
    assert_eq!(evaluate_number_input("-∞", bounded), Ok(0.));
}

#[test]
fn number_input_accepts_original_complex_expressions_only_after_real_reduction() {
    for (expression, expected) in [
        ("i * i", -1.),
        ("(1 + i) * (1 - i)", 2.),
        ("sqrt(-4) * sqrt(-4)", -4.),
    ] {
        assert_eq!(original_real(expression), expected, "{expression}");
        assert_eq!(
            evaluate_number_input(expression, NumberInputConstraints::default()),
            Ok(expected),
            "{expression}"
        );
    }
    for expression in ["i", "j", "sqrt(-1)", "I", "[1;2]"] {
        let original = graphite_math_parser::evaluate(expression)
            .expect("original expression parses")
            .expect("original non-real value evaluates");
        assert!(original.as_real().is_none(), "{expression}");
        assert_eq!(
            evaluate_number_input(expression, NumberInputConstraints::default()),
            Err(NumberInputError::NonReal),
            "{expression}"
        );
    }
}

#[test]
fn number_input_preserves_original_parse_errors_and_rejects_trailing_units_or_percent() {
    for expression in ["", "1.5.5", "2@", "sqrt(4)@", "(1", "50%", "5 % 3"] {
        let original = graphite_math_parser::evaluate(expression)
            .expect_err("original expression is malformed");
        let error = evaluate_number_input(expression, NumberInputConstraints::default())
            .expect_err("unchanged expression must fail parsing");
        assert_eq!(
            error,
            NumberInputError::Parse(original.to_string()),
            "{expression}"
        );
        assert_eq!(
            error.to_string(),
            format!("Invalid numeric expression: {original}")
        );
        if expression.contains('%') {
            assert!(original.to_string().contains("mod(a, b)"));
        }
    }
    let original = graphite_math_parser::evaluate("100px")
        .expect("source accepts implicit multiplication syntax")
        .expect_err("source has no variable binding for px");
    assert_eq!(
        evaluate_number_input("100px", NumberInputConstraints::default()),
        Err(NumberInputError::Evaluation(original.to_string()))
    );
    assert_eq!(
        evaluate_number_input("50", NumberInputConstraints::default()),
        Ok(50.)
    );
}

#[test]
fn number_input_indeterminate_forms_fail_before_clamping_or_integer_rounding() {
    let constraints = NumberInputConstraints {
        minimum: Some(0.),
        maximum: Some(100.),
        is_integer: true,
    };
    for expression in ["0/0", "inf - inf", "0 * inf", "sin(inf)", "mod(5, 0)"] {
        let original = graphite_math_parser::evaluate(expression)
            .expect("original indeterminate expression parses")
            .expect_err("original evaluator rejects indeterminate forms");
        let error = evaluate_number_input(expression, constraints)
            .expect_err("constraints cannot rescue an evaluator failure");
        assert_eq!(
            error,
            NumberInputError::Evaluation(original.to_string()),
            "{expression}"
        );
        assert_eq!(
            error.to_string(),
            format!("Numeric evaluation failed: {original}")
        );
    }
    assert_eq!(
        evaluate_number_input("sqrt(-1)", constraints),
        Err(NumberInputError::NonReal)
    );
    assert!(matches!(
        evaluate_number_input("25%", constraints),
        Err(NumberInputError::Parse(_))
    ));
}

#[test]
fn number_input_applies_minimum_then_maximum_then_round_without_reclamping() {
    for (expression, constraints, expected) in [
        (
            "-1",
            NumberInputConstraints {
                minimum: Some(0.),
                maximum: Some(100.),
                is_integer: false,
            },
            0.,
        ),
        (
            "150",
            NumberInputConstraints {
                minimum: Some(0.),
                maximum: Some(100.),
                is_integer: false,
            },
            100.,
        ),
        (
            "0",
            NumberInputConstraints {
                minimum: Some(10.),
                maximum: Some(5.),
                is_integer: false,
            },
            5.,
        ),
        (
            "0",
            NumberInputConstraints {
                minimum: Some(0.6),
                maximum: Some(1.4),
                is_integer: true,
            },
            1.,
        ),
        (
            "10",
            NumberInputConstraints {
                minimum: Some(1.2),
                maximum: Some(1.4),
                is_integer: true,
            },
            1.,
        ),
        (
            "-99",
            NumberInputConstraints {
                minimum: Some(1.6),
                maximum: Some(1.8),
                is_integer: true,
            },
            2.,
        ),
        (
            "-2.5",
            NumberInputConstraints {
                minimum: None,
                maximum: None,
                is_integer: true,
            },
            -3.,
        ),
        (
            "2.5",
            NumberInputConstraints {
                minimum: None,
                maximum: None,
                is_integer: true,
            },
            3.,
        ),
    ] {
        assert_eq!(
            evaluate_number_input(expression, constraints),
            Ok(expected),
            "{expression}, {constraints:?}"
        );
    }
}

#[test]
fn number_input_distinguishes_parser_zero_normalization_from_post_evaluation_rounding() {
    for expression in ["-0", "-0.0", "round(-0.25)", "0i - 0i"] {
        assert_eq!(
            original_real(expression).to_bits(),
            0_f64.to_bits(),
            "{expression}"
        );
        assert_eq!(
            evaluate_number_input(expression, NumberInputConstraints::default())
                .expect("source canonical zero")
                .to_bits(),
            0_f64.to_bits(),
            "{expression}"
        );
    }
    let rounded = evaluate_number_input(
        "-0.25",
        NumberInputConstraints {
            minimum: None,
            maximum: None,
            is_integer: true,
        },
    )
    .expect("widget rounds after source canonical evaluation");
    assert_eq!(rounded.to_bits(), (-0_f64).to_bits());
    assert_eq!(original_real("-0.25"), -0.25);
}

#[test]
fn number_input_failure_recovery_retains_caller_expression_and_constraints() {
    let constraints = NumberInputConstraints {
        minimum: Some(0.),
        maximum: Some(100.),
        is_integer: true,
    };
    let original_constraints = constraints;
    for malformed in ["50%", "2@", "0/0", "sqrt(-1)", "I", "100px"] {
        let expression = malformed.to_owned();
        let before = expression.clone();
        assert!(evaluate_number_input(&expression, constraints).is_err());
        assert_eq!(expression, before);
        assert_eq!(constraints, original_constraints);
        assert_eq!(evaluate_number_input("25 + 12.5", constraints), Ok(38.));
        assert_eq!(evaluate_number_input("25 + 12.5", constraints), Ok(38.));
    }
}

#[test]
fn mix_color_gamma_srgb_boundary_matches_original_channels_and_mode_opacity() {
    use graphite_core_types::{Color, blending::BlendMode, misc::Clampable as _};
    use graphite_raster_nodes::blending_nodes::blend_colors;

    let corpus = [
        ([0.2, 0.5, 0.9, 0.25], [0.8, 0.3, 0.1, 0.75]),
        ([0., 0., 0., 0.], [1., 1., 1., 1.]),
        ([1., 1., 1., 1.], [0., 0., 0., 0.]),
        ([0.7, 0.1, 0.3, -0.], [0.2, 0.9, 0.5, 1.]),
    ];
    for (over, under) in corpus {
        let [red, green, blue, alpha] = over;
        let original_over = Color::from_gamma_srgb_channels(red, green, blue, alpha);
        let [red, green, blue, alpha] = under;
        let original_under = Color::from_gamma_srgb_channels(red, green, blue, alpha);
        let original_input_bits = [over.map(f32::to_bits), under.map(f32::to_bits)];
        for mode in BlendMode::list().into_iter().flatten() {
            for opacity in [
                0.,
                25.,
                50.,
                100.,
                -10.,
                110.,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ] {
                let admitted = opacity.clamp_hard_min(0.).clamp_hard_max(100.);
                let expected = blend_colors(
                    original_over,
                    original_under,
                    *mode,
                    (admitted / 100.) as f32,
                )
                .to_gamma_srgb_channels();
                let result = crate::raster::evaluate_mix_color_gamma_srgb_channels(
                    over, under, *mode, opacity,
                )
                .expect("original generated Color Mix constructor");
                assert_eq!(
                    result.map(f32::to_bits),
                    expected.map(f32::to_bits),
                    "{mode:?}/{opacity}"
                );
                assert_eq!(
                    [over.map(f32::to_bits), under.map(f32::to_bits)],
                    original_input_bits
                );
            }
        }
    }
}

#[test]
fn at_gra_node_036_176_nc23_reads_each_mapped_string_in_context() {
    use crate::evaluate::{StringOperation, StringRowSource};
    use graphite_graph_craft::document::{
        DocumentNode, DocumentNodeImplementation, NodeId, NodeInput, value::TaggedValue,
    };
    use graphite_std::text_nodes::{map_string, read_string, string_split};
    futures::executor::block_on(async {
        let text = |s: &str| NodeInput::value(TaggedValue::String(s.into()), false);
        let split = DocumentNode {
            implementation: DocumentNodeImplementation::ProtoNode(string_split::IDENTIFIER),
            inputs: vec![
                text("α,,👩‍💻,"),
                text(","),
                NodeInput::value(TaggedValue::Bool(false), false),
            ],
            ..Default::default()
        };
        let reader = DocumentNode {
            implementation: DocumentNodeImplementation::ProtoNode(read_string::IDENTIFIER),
            context_features: graphite_core_types::ContextDependencies {
                extract: graphite_core_types::ContextFeatures::VARARGS,
                ..Default::default()
            },
            ..Default::default()
        };
        let map = |input| DocumentNode {
            implementation: DocumentNodeImplementation::ProtoNode(map_string::IDENTIFIER),
            inputs: vec![NodeInput::node(NodeId(1), 0), input],
            ..Default::default()
        };
        let wired = map(NodeInput::node(NodeId(2), 0));
        let strings =
            StringOperation::map(&wired, &split, StringRowSource::resolve(&reader, None), 64)
                .await
                .expect("map reader");
        assert_eq!(
            strings
                .iter_element_values()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            ["α", "", "👩‍💻", ""]
        );
        let constant = map(text("界"));
        let target = DocumentNode {
            implementation: DocumentNodeImplementation::ProtoNode(
                graphite_std::text_nodes::string_join::IDENTIFIER,
            ),
            inputs: vec![
                NodeInput::node(NodeId(3), 0),
                text(":"),
                NodeInput::value(TaggedValue::Bool(false), false),
            ],
            ..Default::default()
        };
        let mapped = || crate::evaluate::StringListSource::Map {
            node: &constant,
            split: &split,
            reader: None,
        };
        assert_eq!(
            StringOperation::join(&target, mapped(), 64).await,
            Ok("界:界:界:界".into())
        );
        assert!(StringOperation::join(&target, mapped(), 20).await.is_err());
        let strings = StringOperation::map(&constant, &split, None, 64)
            .await
            .expect("map constant");
        assert_eq!(
            strings
                .iter_element_values()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            ["界"; 4]
        );
        assert_eq!(
            StringOperation::Read.evaluate(&reader, 64).await,
            Ok(TaggedValue::String(String::new()))
        );
        assert!(
            StringOperation::map(&wired, &split, None, 64)
                .await
                .is_err()
        );
        assert!(StringRowSource::resolve(&split, None).is_none());
        assert!(
            StringOperation::map(
                &constant,
                &split,
                StringRowSource::resolve(&reader, None),
                64
            )
            .await
            .is_err()
        );
        let missing_context = DocumentNode {
            context_features: Default::default(),
            ..reader
        };
        assert!(StringRowSource::resolve(&missing_context, None).is_none());
        let many = DocumentNode {
            inputs: vec![
                text(",,,,,,,,,,,,,,,"),
                text(","),
                NodeInput::value(TaggedValue::Bool(false), false),
            ],
            ..split
        };
        assert!(
            StringOperation::map(&map(text(&"x".repeat(32))), &many, None, 64)
                .await
                .is_err()
        );
    });
}

#[test]
fn at_gra_node_182_190_nc23_split_and_join_list_boundaries() {
    use crate::evaluate::{StringListSource, StringOperation};
    use graphite_graph_craft::document::{
        DocumentNode, DocumentNodeImplementation, NodeId, NodeInput, value::TaggedValue,
    };
    use graphite_std::text_nodes::{string_join, string_split};
    futures::executor::block_on(async {
        let string = |text: &str| NodeInput::value(TaggedValue::String(text.into()), false);
        let flag = |v| NodeInput::value(TaggedValue::Bool(v), false);
        let split = |text: &str, delimiter: &str, escaping| DocumentNode {
            implementation: DocumentNodeImplementation::ProtoNode(string_split::IDENTIFIER),
            inputs: vec![string(text), string(delimiter), flag(escaping)],
            ..Default::default()
        };
        let join = |separator: &str, escaping| DocumentNode {
            implementation: DocumentNodeImplementation::ProtoNode(string_join::IDENTIFIER),
            inputs: vec![
                NodeInput::node(NodeId(1), 0),
                string(separator),
                flag(escaping),
            ],
            ..Default::default()
        };
        for (text, delimiter, escaping, rows) in [
            ("", "/", false, vec![""]),
            ("a\nβ\n", r"\n", true, vec!["a", "β", ""]),
            ("a\nβ\n", r"\n", false, vec!["a\nβ\n"]),
            ("πxππ", "π", false, vec!["", "x", "", ""]),
            ("界π", "", false, vec!["", "界", "π", ""]),
        ] {
            let source = split(text, delimiter, escaping);
            let list = StringOperation::split(&source, 64)
                .await
                .expect("String Split");
            assert!(
                list.iter_element_values()
                    .map(String::as_str)
                    .eq(rows.iter().copied())
            );
            for (escape, separator) in [(true, "\t"), (false, r"\t")] {
                assert_eq!(
                    StringOperation::join(
                        &join(r"\t", escape),
                        StringListSource::Split(&source),
                        64
                    )
                    .await,
                    Ok(rows.join(separator))
                );
            }
        }
        let source = split("a,b", ",", false);
        let mut target = join(",", false);
        assert!(
            StringOperation::join(&target, StringListSource::Split(&source), 4)
                .await
                .is_err()
        );
        target.inputs = vec![NodeInput::node(NodeId(1), 1), string(","), flag(false)];
        assert!(
            StringOperation::join(&target, StringListSource::Split(&source), 64)
                .await
                .is_err()
        );
        assert!(
            StringOperation::split(&split("1234", "", false), 4)
                .await
                .is_err()
        );
        let mut hidden = source.clone();
        hidden.visible = false;
        assert!(
            StringOperation::join(&join(",", false), StringListSource::Split(&hidden), 64)
                .await
                .is_err()
        );
        assert!(StringOperation::split(&target, 64).await.is_err());
        let mut connected = source;
        connected.inputs = vec![NodeInput::node(NodeId(2), 0), string(","), flag(false)];
        assert!(StringOperation::split(&connected, 64).await.is_err());
    });
}

#[test]
fn at_gra_node_175_177_nc23_formats_text_with_original_properties() {
    use crate::evaluate::StringOperation;
    use graphite_graph_craft::document::{
        DocumentNode, DocumentNodeImplementation, NodeId, NodeInput, value::TaggedValue,
    };
    use graphite_std::text_nodes::{StringCapitalization::*, format_number, string_capitalization};
    let text = |s: &str| NodeInput::value(TaggedValue::String(s.into()), false);
    let flag = |v| NodeInput::value(TaggedValue::Bool(v), false);
    let integer = |v| NodeInput::value(TaggedValue::Integer(v), false);
    let number = |v| NodeInput::value(TaggedValue::Number(v), false);
    let evaluate = |identifier, inputs| {
        let node = DocumentNode {
            implementation: DocumentNodeImplementation::ProtoNode(identifier),
            inputs,
            ..Default::default()
        };
        let operation = StringOperation::from_node(&node).expect("pinned identifier");
        futures::executor::block_on(operation.evaluate(&node, 64))
    };
    for (value, places, fixed, grouping, threshold, expected) in [
        (-12345.5, 3, true, true, true, "-12_345,500"),
        (1234., 2, false, true, true, "1234"),
        (1234., 2, true, true, false, "1_234,00"),
        (10000., 0, true, true, true, "10_000"),
        (12345.5, 5, false, false, false, "12345,5"),
    ] {
        assert_eq!(
            evaluate(
                format_number::IDENTIFIER,
                vec![
                    number(value),
                    integer(places),
                    text(","),
                    flag(fixed),
                    flag(grouping),
                    text("_"),
                    flag(threshold)
                ]
            ),
            Ok(TaggedValue::String(expected.into()))
        );
    }
    for (value, places) in [(0., -1), (1., 65), (1., i64::MAX), (f64::INFINITY, 2)] {
        assert!(
            evaluate(
                format_number::IDENTIFIER,
                vec![
                    number(value),
                    integer(places),
                    text("."),
                    flag(true),
                    flag(false),
                    text(","),
                    flag(false)
                ]
            )
            .is_err()
        );
    }
    for (value, style, enabled, joiner, expected) in [
        ("MIX_ed", LowerCase, true, "-", "mix_ed"),
        ("straße", UpperCase, true, "_", "STRASSE"),
        ("hello world", CapitalCase, true, "_", "Hello_World"),
        (
            "on the origin of species",
            HeadlineCase,
            true,
            "-",
            "On-the-Origin-of-Species",
        ),
        ("hello WORLD", SentenceCase, true, " ", "Hello world"),
        ("hello world", CamelCase, true, "", "helloWorld"),
        ("hello_world", CapitalCase, false, "-", "Hello_World"),
    ] {
        assert_eq!(
            evaluate(
                string_capitalization::IDENTIFIER,
                vec![
                    text(value),
                    NodeInput::value(TaggedValue::StringCapitalization(style), false),
                    flag(enabled),
                    text(joiner)
                ]
            ),
            Ok(TaggedValue::String(expected.into()))
        );
    }
    for style in [NodeInput::node(NodeId(7), 0), text("UpperCase")] {
        assert!(
            evaluate(
                string_capitalization::IDENTIFIER,
                vec![text("example"), style, flag(false), text("")]
            )
            .is_err()
        );
    }
}

#[test]
fn at_gra_node_181_184_185_186_187_189_192_193_nc23_string_operations() {
    use crate::evaluate::StringOperation;
    use graphite_graph_craft::document::{
        DocumentNode, DocumentNodeImplementation, NodeId, NodeInput, value::TaggedValue,
    };
    use graphite_std::text_nodes::{
        string_find_index, string_occurrences, string_pad, string_repeat, string_replace,
        string_slice, string_to_number, string_truncate,
    };
    let text = |s: &str| NodeInput::value(TaggedValue::String(s.into()), false);
    let flag = |v| NodeInput::value(TaggedValue::Bool(v), false);
    let integer = |v| NodeInput::value(TaggedValue::Integer(v), false);
    let number = |v| NodeInput::value(TaggedValue::Number(v), false);
    let evaluate = |identifier, inputs| {
        let node = DocumentNode {
            implementation: DocumentNodeImplementation::ProtoNode(identifier),
            inputs,
            ..Default::default()
        };
        let operation = StringOperation::from_node(&node).expect("pinned identifier");
        futures::executor::block_on(operation.evaluate(&node, 64))
    };
    for (substring, from_end, expected) in [
        ("界", false, 1.),
        ("界", true, 3.),
        ("", true, 4.),
        ("", false, 0.),
        ("absent", false, -1.),
    ] {
        assert_eq!(
            evaluate(
                string_find_index::IDENTIFIER,
                vec![text("👩‍💻界e\u{301}界"), text(substring), flag(from_end)]
            ),
            Ok(TaggedValue::Number(expected))
        );
    }
    for (substring, overlap, expected) in [
        ("ππ", true, 3.),
        ("ππ", false, 2.),
        ("ππx", true, 0.),
        ("", true, 0.),
    ] {
        assert_eq!(
            evaluate(
                string_occurrences::IDENTIFIER,
                vec![text("ππππ"), text(substring), flag(overlap)]
            ),
            Ok(TaggedValue::Number(expected))
        );
    }
    for (length, pad, delimiter, end, result) in [
        (4, "ab", ".", false, "aba7.25"),
        (4, "0", ".", true, "7.2500"),
        (4, "#", "", false, "7.25"),
        (5, "", "", true, "7.25"),
    ] {
        assert_eq!(
            evaluate(
                string_pad::IDENTIFIER,
                vec![
                    text("7.25"),
                    integer(length),
                    text(pad),
                    text(delimiter),
                    flag(end)
                ]
            ),
            Ok(TaggedValue::String(result.into()))
        );
    }
    for (escaping, expected) in [(true, "x\nx"), (false, r"x\nx")] {
        assert_eq!(
            evaluate(
                string_repeat::IDENTIFIER,
                vec![text("x"), integer(2), text(r"\n"), flag(escaping)]
            ),
            Ok(TaggedValue::String(expected.into()))
        );
    }
    for (from, to, expected) in [("π", "界", "界界"), ("", "-", "-π-π-"), ("ππ", "", "")] {
        assert_eq!(
            evaluate(
                string_replace::IDENTIFIER,
                vec![text("ππ"), text(from), text(to)]
            ),
            Ok(TaggedValue::String(expected.into()))
        );
    }
    for (start, end, expected) in [
        (1, 0, "👩‍💻π"),
        (-2, -1, "👩‍💻"),
        (3, 2, ""),
        (i64::MIN, i64::MAX, "e\u{301}👩‍💻π"),
    ] {
        assert_eq!(
            evaluate(
                string_slice::IDENTIFIER,
                vec![text("e\u{301}👩‍💻π"), integer(start), integer(end)]
            ),
            Ok(TaggedValue::String(expected.into()))
        );
    }
    for (length, expected) in [(0, ""), (1, "."), (2, ".."), (3, "👩‍💻.."), (4, "👩‍💻πab")]
    {
        assert_eq!(
            evaluate(
                string_truncate::IDENTIFIER,
                vec![text("👩‍💻πab"), integer(length), text("..")]
            ),
            Ok(TaggedValue::String(expected.into()))
        );
    }
    for (input, expected) in [("  1e-3 ", 0.001), ("∞", f64::INFINITY), ("bad", -4.5)] {
        assert_eq!(
            evaluate(
                string_to_number::IDENTIFIER,
                vec![text(input), number(-4.5)]
            ),
            Ok(TaggedValue::Number(expected))
        );
    }
    for count in [0, -1, 65, i64::MAX] {
        assert!(
            evaluate(
                string_repeat::IDENTIFIER,
                vec![text(""), integer(count), text(""), flag(false)]
            )
            .is_err()
        );
    }
    for length in [-1, i64::MAX] {
        assert!(
            evaluate(
                string_pad::IDENTIFIER,
                vec![text("x"), integer(length), text("#"), text(""), flag(false)]
            )
            .is_err()
        );
    }
    assert!(
        evaluate(
            string_truncate::IDENTIFIER,
            vec![text("x"), integer(-1), text("")]
        )
        .is_err()
    );
    assert!(
        evaluate(
            string_slice::IDENTIFIER,
            vec![text("x"), number(1.), integer(1)]
        )
        .is_err()
    );
    assert!(
        evaluate(
            string_to_number::IDENTIFIER,
            vec![text("x"), number(f64::NAN)]
        )
        .is_err()
    );
    assert!(
        evaluate(
            string_replace::IDENTIFIER,
            vec![text(&"a".repeat(30)), text(""), text(&"b".repeat(30))]
        )
        .is_err()
    );
    assert!(
        evaluate(
            string_find_index::IDENTIFIER,
            vec![NodeInput::node(NodeId(9), 0), text(""), flag(true)]
        )
        .is_err()
    );
}

#[test]
fn at_gra_node_178_179_180_183_188_191_nc23_literal_string_outputs() {
    use crate::evaluate::StringOperation;
    use graphite_graph_craft::document::{
        DocumentNode, DocumentNodeImplementation, NodeId, NodeInput, value::TaggedValue,
    };
    use graphite_std::text_nodes::{
        string_concatenate, string_contains, string_escape, string_length, string_reverse,
        string_trim,
    };

    let string = |text: &str| NodeInput::value(TaggedValue::String(text.to_owned()), true);
    let flag = |value| NodeInput::value(TaggedValue::Bool(value), false);
    let node = |identifier, inputs| DocumentNode {
        implementation: DocumentNodeImplementation::ProtoNode(identifier),
        inputs,
        ..Default::default()
    };
    let evaluate = |node: &DocumentNode| {
        let operation = StringOperation::from_node(node).expect("pinned text identifier");
        futures::executor::block_on(operation.evaluate(node, 64))
    };
    for (text, reversed, length) in [
        ("", "", 0.),
        ("abc", "cba", 3.),
        ("e\u{301}界👩‍💻", "👩‍💻界e\u{301}", 3.),
        ("かな", "なか", 2.),
    ] {
        assert_eq!(
            evaluate(&node(string_length::IDENTIFIER, vec![string(text)])),
            Ok(TaggedValue::Number(length))
        );
        assert_eq!(
            evaluate(&node(string_reverse::IDENTIFIER, vec![string(text)])),
            Ok(TaggedValue::String(reversed.to_owned()))
        );
        assert_eq!(
            evaluate(&node(
                string_concatenate::IDENTIFIER,
                vec![string(text), string("π")]
            )),
            Ok(TaggedValue::String(format!("{text}π")))
        );
    }
    for (start, end, expected) in [
        (true, true, "界"),
        (true, false, "界\t"),
        (false, true, " 界"),
        (false, false, " 界\t"),
    ] {
        assert_eq!(
            evaluate(&node(
                string_trim::IDENTIFIER,
                vec![string(" 界\t"), flag(start), flag(end)]
            )),
            Ok(TaggedValue::String(expected.into()))
        );
        assert_eq!(
            evaluate(&node(
                string_contains::IDENTIFIER,
                vec![string("abca"), string("a"), flag(start), flag(end)]
            )),
            Ok(TaggedValue::Bool(true))
        );
        assert_eq!(
            evaluate(&node(
                string_contains::IDENTIFIER,
                vec![string("abca"), string("bc"), flag(start), flag(end)]
            )),
            Ok(TaggedValue::Bool(!start && !end))
        );
    }
    for (text, unescape, expected) in [(r"\n\t\\", true, "\n\t\\"), ("\n\t\\", false, r"\n\t\\")] {
        assert_eq!(
            evaluate(&node(
                string_escape::IDENTIFIER,
                vec![string(text), flag(unescape)]
            )),
            Ok(TaggedValue::String(expected.into()))
        );
    }
    for inputs in [
        vec![],
        vec![flag(false)],
        vec![NodeInput::node(NodeId(42), 0)],
        vec![string("a"), string("b")],
        vec![string(&"é".repeat(33))],
    ] {
        assert!(evaluate(&node(string_length::IDENTIFIER, inputs)).is_err());
    }
    let mut wrong = node(string_length::IDENTIFIER, vec![string("x")]);
    wrong.visible = false;
    assert!(evaluate(&wrong).is_err());
    wrong.visible = true;
    wrong.call_argument = graphite_core_types::concrete!(bool);
    assert!(evaluate(&wrong).is_err());
    assert!(StringOperation::from_node(&DocumentNode::default()).is_none());
}
