use num_bigint::BigInt;
use num_rational::Ratio;
use num_traits::{Signed, ToPrimitive};

const SOURCE_DECIMAL_DIGIT_LIMIT: usize = 4300;

// The pinned Python 3.12 Unicode database admits decimal digits but excludes
// other numeric characters, including superscripts and fractions.
const SOURCE_DECIMAL_ZEROS: [u32; 68] = [
    0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66,
    0xde6, 0xe50, 0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90,
    0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0, 0xff10,
    0x104a0, 0x10d30, 0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0, 0x11650,
    0x116c0, 0x11730, 0x118e0, 0x11950, 0x11c50, 0x11d50, 0x11da0, 0x11f50, 0x16a60, 0x16ac0,
    0x16b50, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e4f0, 0x1e950,
    0x1fbf0,
];

pub(crate) fn parse_source_decimal_integer(value: &str) -> Option<BigInt> {
    let value = value.trim_matches(|character: char| {
        character.is_whitespace() || matches!(character, '\u{001c}'..='\u{001f}')
    });
    let value = value.strip_prefix('+').unwrap_or(value);
    let mut digits = Vec::new();
    let mut previous_was_digit = false;
    for character in value.chars() {
        if character == '_' && previous_was_digit {
            previous_was_digit = false;
            continue;
        }
        let scalar = u32::from(character);
        let index = SOURCE_DECIMAL_ZEROS.partition_point(|zero| *zero <= scalar);
        let zero = SOURCE_DECIMAL_ZEROS.get(index.checked_sub(1)?)?;
        let digit = scalar - zero;
        if digit >= 10 || digits.len() == SOURCE_DECIMAL_DIGIT_LIMIT {
            return None;
        }
        digits.push(b'0' + u8::try_from(digit).ok()?);
        previous_was_digit = true;
    }
    if !previous_was_digit {
        return None;
    }
    BigInt::parse_bytes(&digits, 10)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PositiveIntegerRatioError {
    NonPositivePart,
    ConversionUnavailable,
}

pub(crate) fn positive_integer_ratio_to_f64(
    numerator: BigInt,
    denominator: BigInt,
) -> Result<f64, PositiveIntegerRatioError> {
    if !numerator.is_positive() || !denominator.is_positive() {
        return Err(PositiveIntegerRatioError::NonPositivePart);
    }
    // Rounding each integer before division loses source admissions near 0.25
    // and 4. The rational owner rounds the quotient once, without a GCD pass.
    Ratio::new_raw(numerator, denominator)
        .to_f64()
        .filter(|value| value.is_finite())
        .ok_or(PositiveIntegerRatioError::ConversionUnavailable)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_integer_division_preserves_source_rounding_boundaries()
    -> Result<(), PositiveIntegerRatioError> {
        for (numerator, denominator, expected_bits) in [
            (
                4_611_686_018_427_388_417,
                1_152_921_504_606_847_104,
                0x4010000000000000,
            ),
            (
                1_152_921_504_606_847_104,
                4_611_686_018_427_388_417,
                0x3fd0000000000000,
            ),
            ((1 << 53) + 1, 1 << 51, 0x4010000000000000),
            ((1 << 53) + 2, 1 << 51, 0x4010000000000001),
            ((1 << 54) - 1, 1 << 56, 0x3fd0000000000000),
            ((1 << 54) - 2, 1 << 56, 0x3fcfffffffffffff),
            (1, 3, 0x3fd5555555555555),
            (u64::MAX, u64::MAX, 0x3ff0000000000000),
            (1, 18446744073709551615, 0x3bf0000000000000),
            (18446744073709551615, 1, 0x43f0000000000000),
            (9007199254740992, 9007199254740992, 0x3ff0000000000000),
            (9223372036854775807, 9223372036854775807, 0x3ff0000000000000),
            (9223372036854775808, 9223372036854775808, 0x3ff0000000000000),
        ] {
            assert_eq!(
                positive_integer_ratio_to_f64(numerator.into(), denominator.into())?.to_bits(),
                expected_bits
            );
        }
        Ok(())
    }

    #[test]
    fn source_decimal_groups_and_large_integer_limit_are_exact()
    -> Result<(), Box<dyn std::error::Error>> {
        for zero in SOURCE_DECIMAL_ZEROS {
            for value in 0..10 {
                let digit = char::from_u32(zero + value).ok_or("invalid source decimal group")?;
                assert_eq!(
                    parse_source_decimal_integer(&digit.to_string()),
                    Some(BigInt::from(value))
                );
            }
        }
        for invalid in ["¹", "Ⅳ", "＋１", "١__٢", "−1", "_1", "+_1", "1_"] {
            assert_eq!(parse_source_decimal_integer(invalid), None, "{invalid}");
        }
        let at_limit = parse_source_decimal_integer(&"٩".repeat(4300))
            .ok_or("source decimal digit limit rejected")?;
        let ascii_limit =
            parse_source_decimal_integer(&"9".repeat(4300)).ok_or("ASCII source limit rejected")?;
        assert_eq!(at_limit, ascii_limit);
        assert_eq!(parse_source_decimal_integer(&"9".repeat(4301)), None);
        assert_eq!(
            positive_integer_ratio_to_f64(at_limit, ascii_limit).map(f64::to_bits),
            Ok(1.0_f64.to_bits()),
        );
        Ok(())
    }

    #[test]
    fn positive_integer_division_rejects_zero_parts() {
        for (numerator, denominator) in [(0, 0), (1, 0), (0, 1)] {
            assert_eq!(
                positive_integer_ratio_to_f64(numerator.into(), denominator.into()),
                Err(PositiveIntegerRatioError::NonPositivePart)
            );
        }
    }
}
