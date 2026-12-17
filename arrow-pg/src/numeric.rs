//! A bound numeric parameter, read exactly into the 38 digits of a
//! Decimal128, as PostgreSQL's numeric_recv and numeric_in read it: a value
//! of more digits, or of a scale past 38, fails with 22003 rather than being
//! rounded (rust_decimal holds 28).

use std::error::Error;
use std::fmt;

use pgwire::types::FromSqlText;
use pgwire::types::format::FormatOptions;
use postgres_types::{FromSql, Type};

/// The digits a Decimal128 holds.
const MAX_DIGITS: usize = 38;

/// A numeric's unscaled value and its scale (the digits after the point the
/// client sent, numeric's dscale).
#[derive(Debug, PartialEq, Eq)]
pub struct NumericParam {
    pub mantissa: i128,
    pub scale: u8,
}

impl NumericParam {
    /// The precision of a Decimal128 that holds it.
    pub fn precision(&self) -> u8 {
        let digits = self
            .mantissa
            .unsigned_abs()
            .checked_ilog10()
            .map_or(1, |l| l + 1);
        // At most 38 digits and a scale of at most 38 (`parsed`).
        (digits as u8).max(self.scale).max(1)
    }
}

/// A numeric past what a Decimal128 holds: PostgreSQL's
/// numeric_value_out_of_range (22003).
#[derive(Debug)]
pub struct NumericRange(String);

impl fmt::Display for NumericRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "numeric parameter {} is past 38 digits", self.0)
    }
}

impl Error for NumericRange {}

/// `negative`, the integer digits `int` and the fraction digits `frac` as a
/// numeric of scale `frac.len()`.
fn parsed(
    negative: bool,
    int: &str,
    frac: &str,
) -> Result<NumericParam, Box<dyn Error + Sync + Send>> {
    let digits = format!("{int}{frac}");
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("invalid numeric: {int}.{frac}").into());
    }
    let significant = digits.trim_start_matches('0');
    if significant.len() > MAX_DIGITS || frac.len() > MAX_DIGITS {
        return Err(Box::new(NumericRange(format!("{int}.{frac}"))));
    }
    let magnitude: i128 = match significant {
        "" => 0,
        s => s.parse()?,
    };
    Ok(NumericParam {
        mantissa: if negative { -magnitude } else { magnitude },
        scale: frac.len() as u8,
    })
}

impl<'a> FromSql<'a> for NumericParam {
    /// numeric_send's form: the count of base-10000 digits, the weight of the
    /// first, the sign, the scale, then the digits.
    fn from_sql(_ty: &Type, raw: &'a [u8]) -> Result<Self, Box<dyn Error + Sync + Send>> {
        let word = |i: usize| -> Result<u16, Box<dyn Error + Sync + Send>> {
            let b = raw
                .get(2 * i..2 * i + 2)
                .ok_or("a numeric shorter than its header")?;
            Ok(u16::from_be_bytes([b[0], b[1]]))
        };
        let (count, weight) = (usize::from(word(0)?), i64::from(word(1)? as i16));
        let (sign, scale) = (word(2)?, usize::from(word(3)?));
        if sign != 0 && sign != 0x4000 {
            return Err("a NaN or infinite numeric is not supported".into());
        }
        let groups = (0..count)
            .map(|i| word(4 + i).map(|d| format!("{d:04}")))
            .collect::<Result<Vec<_>, _>>()?;
        // The groups at weight 0 and above are the integer part; a fraction
        // group past the last one sent is zero.
        let int_groups = usize::try_from(weight + 1).unwrap_or(0);
        let zero = "0000".to_owned();
        let int: String = (0..int_groups)
            .map(|i| groups.get(i).unwrap_or(&zero).as_str())
            .collect();
        let lead = usize::try_from(-weight - 1).unwrap_or(0);
        let frac_groups = groups.get(int_groups..).unwrap_or_default();
        let mut frac = "0000".repeat(lead) + &frac_groups.concat();
        if scale > frac.len() {
            frac.push_str(&"0".repeat(scale - frac.len()));
        }
        // numeric_send writes no nonzero digit past its scale.
        frac.truncate(scale);
        parsed(sign == 0x4000, &int, &frac)
    }

    fn accepts(ty: &Type) -> bool {
        ty == &Type::NUMERIC
    }
}

impl<'a> FromSqlText<'a> for NumericParam {
    /// numeric_in's form: an optional sign, digits with an optional point, and
    /// an optional exponent.
    fn from_sql_text(
        _ty: &Type,
        input: &'a [u8],
        _options: &FormatOptions,
    ) -> Result<Self, Box<dyn Error + Sync + Send>> {
        let text = std::str::from_utf8(input)?.trim();
        let (negative, unsigned) = match text.as_bytes().first() {
            Some(b'-') => (true, &text[1..]),
            Some(b'+') => (false, &text[1..]),
            _ => (false, text),
        };
        let (number, exponent) = match unsigned.split_once(['e', 'E']) {
            Some((n, e)) => (n, e.parse::<i64>()?),
            None => (unsigned, 0),
        };
        let (int, frac) = number.split_once('.').unwrap_or((number, ""));
        if int.is_empty() && frac.is_empty() {
            return Err(format!("invalid numeric: {text}").into());
        }
        // The exponent moves the point; a scale below 0 pads the integer.
        let digits = format!("{int}{frac}");
        let scale = i64::try_from(frac.len())? - exponent;
        if scale > MAX_DIGITS as i64 || -scale > MAX_DIGITS as i64 {
            return Err(Box::new(NumericRange(text.to_owned())));
        }
        if scale <= 0 {
            let int = digits + &"0".repeat(usize::try_from(-scale)?);
            return parsed(negative, &int, "");
        }
        let split = digits.len().saturating_sub(usize::try_from(scale)?);
        let int = format!(
            "{}{}",
            "0".repeat(usize::try_from(scale)?.saturating_sub(digits.len())),
            &digits[..split]
        );
        parsed(negative, &int, &digits[split..])
    }
}

#[cfg(test)]
mod tests {
    use bytes::{BufMut, BytesMut};

    use super::*;

    fn binary(groups: &[u16], weight: i16, negative: bool, scale: u16) -> Vec<u8> {
        let mut out = BytesMut::new();
        out.put_u16(groups.len() as u16);
        out.put_i16(weight);
        out.put_u16(if negative { 0x4000 } else { 0 });
        out.put_u16(scale);
        groups.iter().for_each(|g| out.put_u16(*g));
        out.to_vec()
    }

    fn text(s: &str) -> Result<NumericParam, Box<dyn Error + Sync + Send>> {
        NumericParam::from_sql_text(&Type::NUMERIC, s.as_bytes(), &FormatOptions::default())
    }

    /// A numeric is read exactly in both formats, 30 fraction digits too
    /// (rust_decimal rounds past 28), and one past 38 digits fails with
    /// 22003's error.
    #[test]
    fn numerics_are_read_exactly() {
        let n = |mantissa, scale| NumericParam { mantissa, scale };
        // 2.7, -0.05, 1e30, 0
        let read = |b: Vec<u8>| NumericParam::from_sql(&Type::NUMERIC, &b).unwrap();
        assert_eq!(read(binary(&[2, 7000], 0, false, 1)), n(27, 1));
        assert_eq!(read(binary(&[500], -1, true, 2)), n(-5, 2));
        assert_eq!(read(binary(&[100], 7, false, 0)), n(10i128.pow(30), 0));
        assert_eq!(read(binary(&[], 0, false, 0)), n(0, 0));
        // 0.123456789012345678901234567891
        let groups = [1234, 5678, 9012, 3456, 7890, 1234, 5678, 9100];
        let exact = n(123456789012345678901234567891, 30);
        assert_eq!(read(binary(&groups, -1, false, 30)), exact);
        assert_eq!(text("0.123456789012345678901234567891").unwrap(), exact);
        assert_eq!(text("-1.5e2").unwrap(), n(-150, 0));
        assert_eq!(text("25e-1").unwrap(), n(25, 1));
        assert_eq!(text("2.70").unwrap(), n(270, 2));

        let past = binary(&[1000; 10], 9, false, 0);
        let e = NumericParam::from_sql(&Type::NUMERIC, &past).unwrap_err();
        assert!(e.downcast_ref::<NumericRange>().is_some());
        let e = text("1e40").unwrap_err();
        assert!(e.downcast_ref::<NumericRange>().is_some());
        assert!(text("abc").is_err());
    }
}
