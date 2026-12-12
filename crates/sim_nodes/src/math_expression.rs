use crate::{
    NativeNodeContext, NativeNodeFailure, NativeNodeOutcome, NativePrimitive, NativeValue,
    generated_utilities_01::{convert_number, interrupted, invalid},
};
use std::collections::BTreeMap;
use tree_sitter::{Node, Parser};

type Result<T> = std::result::Result<T, NativeNodeFailure>;

#[derive(Clone, Copy)]
enum Number {
    Integer(i128),
    Float(f64),
    Boolean(bool),
}

impl Number {
    fn integer(self) -> Result<i128> {
        match self {
            Self::Integer(value) => Ok(value),
            Self::Boolean(value) => Ok(i128::from(value)),
            Self::Float(_) => Err(invalid("Expected an integer")),
        }
    }

    fn float(self) -> f64 {
        match self {
            Self::Integer(value) => value as f64,
            Self::Boolean(value) => f64::from(value),
            Self::Float(value) => value,
        }
    }

    fn primitive(self) -> Result<NativePrimitive> {
        match self {
            Self::Integer(value) => i64::try_from(value)
                .map(NativePrimitive::Integer)
                .or_else(|_| u64::try_from(value).map(NativePrimitive::UnsignedInteger))
                .map_err(|_| overflow()),
            Self::Boolean(value) => Ok(NativePrimitive::Boolean(value)),
            Self::Float(value) => Ok(NativePrimitive::Number(value)),
        }
    }

    fn truth(self) -> bool {
        self.float() != 0.0
    }

    fn compare(self, other: Self) -> std::cmp::Ordering {
        fn compare_integer(left: i128, right: f64) -> std::cmp::Ordering {
            if right >= i128::MAX as f64 {
                return std::cmp::Ordering::Less;
            }
            if right < i128::MIN as f64 {
                return std::cmp::Ordering::Greater;
            }
            left.cmp(&(right as i128)).then_with(|| {
                if right.fract() == 0.0 {
                    std::cmp::Ordering::Equal
                } else {
                    0.0_f64.total_cmp(&right.fract())
                }
            })
        }
        match (self.integer(), other.integer()) {
            (Ok(left), Ok(right)) => left.cmp(&right),
            (Ok(left), _) => compare_integer(left, other.float()),
            (_, Ok(right)) => compare_integer(right, self.float()).reverse(),
            _ if self.float() == other.float() => std::cmp::Ordering::Equal,
            _ => self.float().total_cmp(&other.float()),
        }
    }
}

fn overflow() -> NativeNodeFailure {
    invalid("Math expression exceeds the supported numeric range")
}

fn finite(value: f64) -> Result<Number> {
    if value.is_finite() {
        Ok(Number::Float(value))
    } else {
        Err(invalid("Math expression produced a non-finite result"))
    }
}

pub(crate) fn execute(
    context: &NativeNodeContext,
    mut inputs: BTreeMap<String, NativeValue>,
) -> Result<NativeNodeOutcome> {
    let Some(NativeValue::Primitive {
        value: NativePrimitive::String(expression),
    }) = inputs.remove("expression")
    else {
        return Err(invalid("Expected a math expression"));
    };
    let source = expression.trim();
    if source.is_empty() {
        return Err(invalid("Expression cannot be empty."));
    }
    if source.len() > 16_384 {
        return Err(invalid("Math expression exceeds 16384 bytes"));
    }
    // The grammar accepts a line break after an operator even outside a group.
    // Python requires an explicit continuation in that case.
    let mut nesting = 0_usize;
    let mut lines = source.lines().peekable();
    while let Some(line) = lines.next() {
        for byte in line.bytes().take_while(|byte| *byte != b'#') {
            match byte {
                b'(' | b'[' => nesting += 1,
                b')' | b']' => nesting = nesting.saturating_sub(1),
                _ => {}
            }
        }
        if nesting == 0 && lines.peek().is_some() && !line.ends_with('\\') {
            return Err(syntax());
        }
    }
    let mut values = BTreeMap::new();
    for (name, input) in inputs {
        let name = name
            .strip_prefix("values.")
            .filter(|name| name.len() == 1 && name.bytes().all(|byte| byte.is_ascii_lowercase()))
            .ok_or_else(|| invalid("Unexpected math input"))?;
        let NativeValue::Primitive { value } = input else {
            return Err(invalid("Expected a numeric math input"));
        };
        let value = match value {
            NativePrimitive::Integer(value) => Number::Integer(i128::from(value)),
            NativePrimitive::UnsignedInteger(value) => Number::Integer(i128::from(value)),
            NativePrimitive::Boolean(value) => Number::Boolean(value),
            NativePrimitive::Number(value) => finite(value)?,
            _ => return Err(invalid("Expected a numeric math input")),
        };
        values.insert(name.to_owned(), value);
    }
    if !values.contains_key("a") {
        return Err(invalid("Missing values.a"));
    }
    let mut parser = Parser::new();
    parser
        .set_language(&tree_sitter_python::LANGUAGE.into())
        .map_err(|error| invalid(error.to_string()))?;
    let tree = parser.parse(source, None).ok_or_else(syntax)?;
    let root = tree.root_node();
    if root.has_error() || root.named_child_count() != 1 {
        return Err(syntax());
    }
    let statement = root.named_child(0).ok_or_else(syntax)?;
    if statement.kind() != "expression_statement" || statement.named_child_count() != 1 {
        return Err(syntax());
    }
    let evaluator = Evaluator {
        context,
        source,
        values,
    };
    let result = evaluator.evaluate(statement.named_child(0).ok_or_else(syntax)?, 0)?;
    let [float, integer] = convert_number(result.primitive()?)?;
    Ok(NativeNodeOutcome::Values {
        outputs: [float, integer, NativePrimitive::Boolean(result.truth())]
            .into_iter()
            .map(|value| NativeValue::Primitive { value })
            .collect(),
        ui: None,
        effects: Vec::new(),
    })
}

fn syntax() -> NativeNodeFailure {
    invalid("Expected a single supported numeric expression")
}

struct Evaluator<'a> {
    context: &'a NativeNodeContext,
    source: &'a str,
    values: BTreeMap<String, Number>,
}

impl Evaluator<'_> {
    fn text(&self, node: Node<'_>) -> Result<&str> {
        self.source.get(node.byte_range()).ok_or_else(syntax)
    }

    fn evaluate(&self, node: Node<'_>, depth: usize) -> Result<Number> {
        self.context
            .cancellation
            .check()
            .map_err(|_| interrupted("ComfyMathExpression"))?;
        if depth > 64 {
            return Err(invalid("Math expression is nested too deeply"));
        }
        let field = |name| node.child_by_field_name(name).ok_or_else(syntax);
        let child = |index| node.named_child(index).ok_or_else(syntax);
        let evaluate = |child| self.evaluate(child, depth + 1);
        match node.kind() {
            "identifier" => {
                let name = self.text(node)?;
                self.values
                    .get(name)
                    .copied()
                    .ok_or_else(|| invalid(format!("Unknown math input: {name}")))
            }
            "true" | "false" => Ok(Number::Boolean(node.kind() == "true")),
            "integer" => {
                let digits = self.text(node)?.replace('_', "").to_ascii_lowercase();
                let (radix, digits) = [("0x", 16), ("0o", 8), ("0b", 2)]
                    .into_iter()
                    .find_map(|(prefix, radix)| {
                        digits.strip_prefix(prefix).map(|text| (radix, text))
                    })
                    .unwrap_or((10, digits.as_str()));
                if radix == 10 && digits.starts_with('0') && digits.bytes().any(|byte| byte != b'0')
                {
                    return Err(syntax());
                }
                i128::from_str_radix(digits, radix)
                    .map(Number::Integer)
                    .map_err(|_| overflow())
            }
            "float" => finite(
                self.text(node)?
                    .replace('_', "")
                    .parse()
                    .map_err(|_| syntax())?,
            ),
            "parenthesized_expression" => evaluate(child(0)?),
            "conditional_expression" => {
                evaluate(child(if evaluate(child(1)?)?.truth() { 0 } else { 2 })?)
            }
            "not_operator" => Ok(Number::Boolean(!evaluate(field("argument")?)?.truth())),
            "unary_operator" => {
                let value = evaluate(field("argument")?)?;
                match self.text(field("operator")?)? {
                    "-" => match value {
                        Number::Float(value) => finite(-value),
                        value => value
                            .integer()?
                            .checked_neg()
                            .map(Number::Integer)
                            .ok_or_else(overflow),
                    },
                    "+" => match value {
                        Number::Float(_) => Ok(value),
                        value => Ok(Number::Integer(value.integer()?)),
                    },
                    "~" => Ok(Number::Integer(!value.integer()?)),
                    _ => Err(syntax()),
                }
            }
            "boolean_operator" | "binary_operator" => {
                let left = evaluate(field("left")?)?;
                let operator = self.text(field("operator")?)?;
                match operator {
                    "and" if !left.truth() => Ok(left),
                    "or" if left.truth() => Ok(left),
                    "and" | "or" => evaluate(field("right")?),
                    _ => binary(left, operator, evaluate(field("right")?)?),
                }
            }
            "comparison_operator" => {
                let mut left = evaluate(child(0)?)?;
                let mut cursor = node.walk();
                for (index, operator) in node
                    .children_by_field_name("operators", &mut cursor)
                    .enumerate()
                {
                    let operator = self.text(operator)?;
                    let operand = child(index as u32 + 1)?;
                    if matches!(operator, "in" | "not in") && self.text(operand)? == "values" {
                        if index + 2 != node.named_child_count() {
                            return Err(syntax());
                        }
                        let contains = self
                            .values
                            .values()
                            .any(|right| left.compare(*right).is_eq());
                        return Ok(Number::Boolean(contains == (operator == "in")));
                    }
                    let right = evaluate(operand)?;
                    let order = left.compare(right);
                    let matched = match operator {
                        "==" => order.is_eq(),
                        "!=" => order.is_ne(),
                        "<" => order.is_lt(),
                        "<=" => order.is_le(),
                        ">" => order.is_gt(),
                        ">=" => order.is_ge(),
                        _ => return Err(syntax()),
                    };
                    if !matched {
                        return Ok(Number::Boolean(false));
                    }
                    left = right;
                }
                Ok(Number::Boolean(true))
            }
            "subscript"
                if self.text(field("value")?)? == "values" && node.named_child_count() == 2 =>
            {
                let index = evaluate(field("subscript")?)?.integer()?;
                let index = if index < 0 {
                    index + self.values.len() as i128
                } else {
                    index
                };
                usize::try_from(index)
                    .ok()
                    .and_then(|index| self.values.values().nth(index))
                    .copied()
                    .ok_or_else(|| invalid("Math input index is out of bounds"))
            }
            "call" if field("function")?.kind() == "identifier" => {
                let function = self.text(field("function")?)?;
                let arguments = field("arguments")?;
                if arguments.named_child_count() == 1
                    && self.text(arguments.named_child(0).ok_or_else(syntax)?)? == "values"
                {
                    return aggregate(function, self.values.values().copied());
                }
                let mut cursor = arguments.walk();
                let arguments = arguments
                    .named_children(&mut cursor)
                    .map(evaluate)
                    .collect::<Result<Vec<_>>>()?;
                call(function, &arguments)
            }
            _ => Err(syntax()),
        }
    }
}

fn binary(left: Number, operator: &str, right: Number) -> Result<Number> {
    if matches!(operator, "/" | "//" | "%") && !right.truth() {
        return Err(invalid("Division by zero"));
    }
    if operator == "**" && (left.float().abs() > 4_000_000.0 || right.float().abs() > 4_000_000.0) {
        return Err(invalid("Power exceeds the expression limit"));
    }
    if let (Ok(left), Ok(right)) = (left.integer(), right.integer()) {
        let result = match operator {
            "+" => left.checked_add(right),
            "-" => left.checked_sub(right),
            "*" => left.checked_mul(right),
            "/" => return finite(left as f64 / right as f64),
            "//" | "%" => {
                let remainder = left.checked_rem(right).ok_or_else(overflow)?;
                let adjust = remainder != 0 && (remainder < 0) != (right < 0);
                if operator == "%" {
                    Some(if adjust { remainder + right } else { remainder })
                } else {
                    left.checked_div(right)
                        .and_then(|value| value.checked_sub(i128::from(adjust)))
                }
            }
            "**" | "pow" if right >= 0 => {
                left.checked_pow(u32::try_from(right).map_err(|_| overflow())?)
            }
            "**" | "pow" => return finite((left as f64).powf(right as f64)),
            "&" => Some(left & right),
            "|" => Some(left | right),
            "^" => Some(left ^ right),
            "<<" | ">>" if (0..=10000).contains(&right) => {
                if left == 0 {
                    Some(0)
                } else if operator == ">>" {
                    Some(left >> right.min(127))
                } else {
                    left.checked_shl(right as u32)
                        .filter(|value| value >> right == left)
                }
            }
            _ => return Err(syntax()),
        };
        return result.map(Number::Integer).ok_or_else(overflow);
    }
    let (left, right) = (left.float(), right.float());
    finite(match operator {
        "+" => left + right,
        "-" => left - right,
        "*" => left * right,
        "/" => left / right,
        "**" | "pow" => left.powf(right),
        "//" | "%" => {
            // Python rounds the quotient after removing the signed remainder.
            let remainder = left % right;
            let adjust = remainder != 0.0 && (remainder < 0.0) != (right < 0.0);
            if operator == "//" {
                ((left - remainder) / right).round() - f64::from(adjust)
            } else if adjust {
                remainder + right
            } else if remainder == 0.0 {
                0.0_f64.copysign(right)
            } else {
                remainder
            }
        }
        _ => return Err(syntax()),
    })
}

fn aggregate(function: &str, mut values: impl Iterator<Item = Number>) -> Result<Number> {
    match function {
        "sum" => values.try_fold(Number::Integer(0), |total, value| binary(total, "+", value)),
        "min" | "max" => values
            .reduce(|current, next| {
                let order = current.compare(next);
                if (function == "min" && order.is_gt()) || (function == "max" && order.is_lt()) {
                    next
                } else {
                    current
                }
            })
            .ok_or_else(syntax),
        _ => Err(syntax()),
    }
}

fn call(function: &str, arguments: &[Number]) -> Result<Number> {
    match (function, arguments) {
        ("min" | "max", [] | [_]) => Err(syntax()),
        ("sum" | "min" | "max", _) => aggregate(function, arguments.iter().copied()),
        ("int", []) => Ok(Number::Integer(0)),
        ("float", []) => finite(0.0),
        ("pow", [base, exponent]) => {
            if exponent.float().abs() > 4000.0 {
                return Err(invalid("Exponent exceeds maximum allowed (4000)"));
            }
            binary(*base, "pow", *exponent)
        }
        ("log", [value, base]) if base.float() > 0.0 => finite(value.float().log(base.float())),
        ("round", [value, digits]) => {
            let digits = digits.integer()?;
            if digits >= 0 {
                if let Ok(integer) = value.integer() {
                    return Ok(Number::Integer(integer));
                }
                let precision = digits.min(324) as usize;
                finite(
                    format!("{:.*}", precision, value.float())
                        .parse()
                        .map_err(|_| overflow())?,
                )
            } else if let Ok(integer) = value.integer() {
                if digits < -38 {
                    return Ok(Number::Integer(0));
                }
                let scale = 10_i128.pow((-digits) as u32);
                let quotient = integer / scale;
                let remainder = (integer % scale).abs();
                let round_up =
                    remainder > scale / 2 || (remainder == scale / 2 && quotient % 2 != 0);
                let rounded = quotient + if round_up { integer.signum() } else { 0 };
                rounded
                    .checked_mul(scale)
                    .map(Number::Integer)
                    .ok_or_else(overflow)
            } else if digits < -308 {
                finite(0.0_f64.copysign(value.float()))
            } else {
                let scale = 10_f64.powi(-digits as i32);
                finite((value.float() / scale).round_ties_even() * scale)
            }
        }
        ("abs" | "int" | "ceil" | "floor" | "round", [value]) if value.integer().is_ok() => {
            let integer = value.integer()?;
            if function == "abs" {
                integer
                    .checked_abs()
                    .map(Number::Integer)
                    .ok_or_else(overflow)
            } else {
                Ok(Number::Integer(integer))
            }
        }
        (_, [value]) => {
            let value = value.float();
            let result = match function {
                "float" => value,
                "abs" => value.abs(),
                "sqrt" => value.sqrt(),
                "sin" => value.sin(),
                "cos" => value.cos(),
                "tan" => value.tan(),
                "log" => value.ln(),
                "log2" => value.log2(),
                "log10" => value.log10(),
                "int" => value.trunc(),
                "round" => value.round_ties_even(),
                "ceil" => value.ceil(),
                "floor" => value.floor(),
                _ => return Err(invalid(format!("Unsupported math function: {function}"))),
            };
            if matches!(function, "int" | "round" | "ceil" | "floor") {
                if !(i128::MIN as f64..i128::MAX as f64).contains(&result) {
                    return Err(overflow());
                }
                Ok(Number::Integer(result as i128))
            } else {
                finite(result)
            }
        }
        _ => Err(invalid(format!(
            "Invalid arguments for math function: {function}"
        ))),
    }
}
