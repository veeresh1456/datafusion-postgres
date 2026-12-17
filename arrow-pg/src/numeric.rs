//! A bound numeric parameter read exactly, as PostgreSQL's numeric_recv and
//! numeric_in read it, into its digits and scale: the server binds it as a
//! Decimal128 when it fits 38 digits and as a Decimal256 when it fits 76, as
//! DataFusion types a SQL literal of more than 38 digits, so the column's cast
//! rounds it once (Python's `Decimal(0.1)` has 55 digits). A value past 76
//! digits or a scale past 76 fails with 22003 rather than being rounded twice;
//! fraction zeros past the last nonzero digit don't count. A result numeric
//! (`NumericOut`) is written from its unscaled integer and scale, as
//! numeric_out and numeric_send write it, at any scale a Decimal128 has.

use std::error::Error;
use std::fmt;
use std::num::IntErrorKind;

use bytes::{BufMut, BytesMut};
use pgwire::types::format::FormatOptions;
use pgwire::types::{FromSqlText, ToSqlText};
use postgres_types::{FromSql, IsNull, ToSql, Type};

/// The digits a Decimal256 holds.
pub const MAX_DIGITS: usize = 76;

/// PostgreSQL 17's bound on a text numeric's exponent: numeric.c
/// `set_var_from_str` (REL_17_STABLE numeric.c:7183) fails with "value
/// overflows numeric format" (22003) once `exponent > PG_INT32_MAX / 2`, on the
/// exponent's magnitude, so ±1073741823 is accepted.
const MAX_EXPONENT: u64 = (i32::MAX / 2) as u64;

/// A numeric: its sign, the digits of its unscaled value without leading
/// zeros ("0" for zero), and its scale (the digits after the point).
#[derive(Debug, PartialEq, Eq)]
pub struct NumericParam {
    pub negative: bool,
    pub digits: String,
    pub scale: u8,
}

impl NumericParam {
    /// The precision of a decimal that holds it.
    pub fn precision(&self) -> u8 {
        // At most 76 digits and a scale of at most 76 (`normalized`).
        (self.digits.len() as u8).max(self.scale).max(1)
    }
}

/// A numeric past what a Decimal256 holds, or an exponent past PostgreSQL's:
/// numeric_value_out_of_range (22003), with its message.
#[derive(Debug)]
pub struct NumericRange(String);

impl NumericRange {
    fn digits(value: &str) -> BoxError {
        Box::new(NumericRange(format!(
            "numeric parameter {value} is past 76 digits"
        )))
    }

    fn exponent() -> BoxError {
        Box::new(NumericRange("value overflows numeric format".to_owned()))
    }
}

impl fmt::Display for NumericRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for NumericRange {}

/// A binary numeric whose digit is not base 10000: PostgreSQL's
/// numeric_recv gives invalid_binary_representation (22P03).
#[derive(Debug)]
pub struct NumericBinary(u16);

impl fmt::Display for NumericBinary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid digit in external \"numeric\" value: {}", self.0)
    }
}

impl Error for NumericBinary {}

type BoxError = Box<dyn Error + Sync + Send>;

/// The numeric of sign `negative`, integer digits `int` and fraction digits
/// `frac` (ASCII digits, checked by the caller).
fn normalized(negative: bool, int: &str, frac: &str) -> Result<NumericParam, BoxError> {
    let int = int.trim_start_matches('0');
    // Zeros past the last nonzero fraction digit hold no value; they are kept
    // only while the scale fits.
    let frac = match int.len() + frac.len() > MAX_DIGITS || frac.len() > MAX_DIGITS {
        true => frac.trim_end_matches('0'),
        false => frac,
    };
    let digits = format!("{int}{frac}");
    let significant = digits.trim_start_matches('0');
    if significant.len() > MAX_DIGITS || frac.len() > MAX_DIGITS {
        return Err(NumericRange::digits(&format!("{int}.{frac}")));
    }
    let digits = match significant {
        "" => "0".to_owned(),
        s => s.to_owned(),
    };
    Ok(NumericParam {
        negative: negative && digits != "0",
        digits,
        scale: frac.len() as u8,
    })
}

impl<'a> FromSql<'a> for NumericParam {
    /// numeric_send's form: the count of base-10000 digits, the weight of the
    /// first, the sign, the scale, then the digits.
    fn from_sql(_ty: &Type, raw: &'a [u8]) -> Result<Self, BoxError> {
        let word = |i: usize| -> Result<u16, BoxError> {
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
        let mut groups = Vec::with_capacity(count);
        for i in 0..count {
            let d = word(4 + i)?;
            if d >= 10000 {
                return Err(Box::new(NumericBinary(d)));
            }
            groups.push(format!("{d:04}"));
        }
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
        normalized(sign == 0x4000, &int, &frac)
    }

    fn accepts(ty: &Type) -> bool {
        ty == &Type::NUMERIC
    }
}

/// `s` without its underscores, which PostgreSQL 17's numeric_in allows only
/// between two digits (`1_000.5`, `1e1_0`); None for one elsewhere.
fn without_underscores(s: &str) -> Option<String> {
    let b = s.as_bytes();
    let digit = |i: Option<usize>| i.and_then(|i| b.get(i)).is_some_and(u8::is_ascii_digit);
    let placed =
        (0..b.len()).all(|i| b[i] != b'_' || (digit(i.checked_sub(1)) && digit(Some(i + 1))));
    placed.then(|| s.replace('_', ""))
}

impl<'a> FromSqlText<'a> for NumericParam {
    /// numeric_in's form: optional spaces, an optional sign, digits with an
    /// optional point, and an optional exponent, underscores between digits.
    fn from_sql_text(
        _ty: &Type,
        input: &'a [u8],
        _options: &FormatOptions,
    ) -> Result<Self, BoxError> {
        // C's isspace, which numeric_in skips: no other Unicode space.
        let text = std::str::from_utf8(input)?
            .trim_matches(|c| matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0B' | '\x0C'));
        let invalid =
            || -> BoxError { format!("invalid input syntax for type numeric: \"{text}\"").into() };
        let (negative, unsigned) = match text.strip_prefix('-') {
            Some(t) => (true, t),
            None => (false, text.strip_prefix('+').unwrap_or(text)),
        };
        let (number, exponent) = match unsigned.split_once(['e', 'E']) {
            Some((n, e)) => (n, Some(e)),
            None => (unsigned, None),
        };
        let number = without_underscores(number).ok_or_else(invalid)?;
        let (int, frac) = number.split_once('.').unwrap_or((number.as_str(), ""));
        let ascii = int.bytes().chain(frac.bytes()).all(|b| b.is_ascii_digit());
        if !ascii || (int.is_empty() && frac.is_empty()) {
            return Err(invalid());
        }
        let exponent = match exponent {
            None => 0,
            Some(e) => match without_underscores(e).ok_or_else(invalid)?.parse::<i64>() {
                Ok(e) if e.unsigned_abs() <= MAX_EXPONENT => e,
                Ok(_) => return Err(NumericRange::exponent()),
                Err(e)
                    if matches!(
                        e.kind(),
                        IntErrorKind::PosOverflow | IntErrorKind::NegOverflow
                    ) =>
                {
                    return Err(NumericRange::exponent());
                }
                Err(_) => return Err(invalid()),
            },
        };
        let digits = format!("{int}{frac}");
        if digits.bytes().all(|b| b == b'0') {
            // A zero keeps its scale, as numeric_in's dscale (`0.00` is 0.00).
            let scale = (i64::try_from(frac.len())? - exponent).clamp(0, MAX_DIGITS as i64);
            return normalized(negative, "", &"0".repeat(usize::try_from(scale)?));
        }
        // The point's place among the digits, after the exponent moves it.
        let point = i64::try_from(int.len())? + exponent;
        let len = i64::try_from(digits.len())?;
        // Past 76 places either way the value can't fit: refused before the
        // zeros are written out.
        if point > len + MAX_DIGITS as i64 || point < -(MAX_DIGITS as i64) {
            return Err(NumericRange::digits(text));
        }
        if point <= 0 {
            let frac = "0".repeat(usize::try_from(-point)?) + &digits;
            return normalized(negative, "", &frac);
        }
        let point = usize::try_from(point)?;
        if point >= digits.len() {
            let int = digits.clone() + &"0".repeat(point - digits.len());
            return normalized(negative, &int, "");
        }
        normalized(negative, &digits[..point], &digits[point..])
    }
}

/// A numeric to send: a Decimal128's (or a u64's) unscaled value and scale,
/// written as PostgreSQL's numeric_out (every scale digit, no exponent) and
/// numeric_send (base-10000 digits) write it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NumericOut {
    pub mantissa: i128,
    pub scale: i8,
}

impl NumericOut {
    /// Its integer digits ("0" when none) and its `scale` fraction digits.
    fn parts(&self) -> (String, String) {
        let digits = self.mantissa.unsigned_abs().to_string();
        // A negative scale (arrow allows one) multiplies by a power of ten.
        let Ok(scale) = usize::try_from(self.scale) else {
            let zeros = usize::from(self.scale.unsigned_abs());
            return match self.mantissa {
                0 => ("0".to_owned(), String::new()),
                _ => (digits + &"0".repeat(zeros), String::new()),
            };
        };
        match digits.len().checked_sub(scale) {
            Some(0) | None => ("0".to_owned(), "0".repeat(scale - digits.len()) + &digits),
            Some(split) => (digits[..split].to_owned(), digits[split..].to_owned()),
        }
    }
}

impl ToSqlText for NumericOut {
    fn to_sql_text(
        &self,
        ty: &Type,
        out: &mut BytesMut,
        _options: &FormatOptions,
    ) -> Result<IsNull, BoxError> {
        if !matches!(*ty, Type::NUMERIC | Type::NUMERIC_ARRAY) {
            return Err(Box::new(postgres_types::WrongType::new::<NumericOut>(
                ty.clone(),
            )));
        }
        let (int, frac) = self.parts();
        if self.mantissa < 0 {
            out.put_u8(b'-');
        }
        out.put_slice(int.as_bytes());
        if !frac.is_empty() {
            out.put_u8(b'.');
            out.put_slice(frac.as_bytes());
        }
        Ok(IsNull::No)
    }
}

impl ToSql for NumericOut {
    /// numeric_send's form: the count of base-10000 digits, the weight of the
    /// first, the sign, the scale, then the digits, without leading or
    /// trailing zero digits (a zero has none, weight 0).
    fn to_sql(&self, _ty: &Type, out: &mut BytesMut) -> Result<IsNull, BoxError> {
        let (int, frac) = self.parts();
        let int = int.trim_start_matches('0');
        let lead = (4 - int.len() % 4) % 4;
        let trail = (4 - frac.len() % 4) % 4;
        let digits = format!("{}{int}{frac}{}", "0".repeat(lead), "0".repeat(trail));
        let mut groups: Vec<u16> = digits
            .as_bytes()
            .chunks(4)
            .map(|c| c.iter().fold(0, |n, d| n * 10 + u16::from(d - b'0')))
            .collect();
        let mut weight = i16::try_from((lead + int.len()) / 4)? - 1;
        while groups.first() == Some(&0) {
            groups.remove(0);
            weight -= 1;
        }
        while groups.last() == Some(&0) {
            groups.pop();
        }
        if groups.is_empty() {
            weight = 0;
        }
        out.put_i16(i16::try_from(groups.len())?);
        out.put_i16(weight);
        out.put_u16(if self.mantissa < 0 { 0x4000 } else { 0 });
        out.put_u16(u16::try_from(frac.len())?);
        groups.iter().for_each(|g| out.put_u16(*g));
        Ok(IsNull::No)
    }

    fn accepts(ty: &Type) -> bool {
        *ty == Type::NUMERIC
    }

    postgres_types::to_sql_checked!();
}

#[cfg(test)]
mod tests {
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

    fn out_text(mantissa: i128, scale: i8) -> String {
        let mut out = BytesMut::new();
        let n = NumericOut { mantissa, scale };
        n.to_sql_text(&Type::NUMERIC, &mut out, &FormatOptions::default())
            .unwrap();
        String::from_utf8(out.to_vec()).unwrap()
    }

    /// The binary form read back through numeric_recv's decoding (`from_sql`),
    /// and its header words.
    fn out_binary(mantissa: i128, scale: i8) -> (Vec<u16>, NumericParam) {
        let mut out = BytesMut::new();
        NumericOut { mantissa, scale }
            .to_sql(&Type::NUMERIC, &mut out)
            .unwrap();
        let words = out
            .chunks(2)
            .map(|w| u16::from_be_bytes([w[0], w[1]]))
            .collect();
        (words, NumericParam::from_sql(&Type::NUMERIC, &out).unwrap())
    }

    /// A result numeric is written as numeric_out and numeric_send write it,
    /// at scales past rust_decimal's 28 too.
    #[test]
    fn numerics_are_written_exactly() {
        let max = 10i128.pow(38) - 1;
        let cases: [(i128, i8, &str); 9] = [
            (0, 0, "0"),
            (42, 0, "42"),
            (-42, 0, "-42"),
            (0, 2, "0.00"),
            (1, 30, "0.000000000000000000000000000001"),
            (
                -123456789012345678901234567891,
                30,
                "-0.123456789012345678901234567891",
            ),
            (1, 38, "0.00000000000000000000000000000000000001"),
            (max, 0, "99999999999999999999999999999999999999"),
            (-max, 38, "-0.99999999999999999999999999999999999999"),
        ];
        for (m, s, want) in cases {
            assert_eq!(out_text(m, s), want);
            let (_, read) = out_binary(m, s);
            assert_eq!(read.digits, m.unsigned_abs().to_string(), "{want}");
            assert_eq!((read.scale, read.negative), (s as u8, m < 0), "{want}");
        }
        assert_eq!(out_text(12, -2), "1200");
        // 12.30: one group 12, one 3000, weight 0, scale 2; zero: no digits
        assert_eq!(out_binary(1230, 2).0, vec![2, 0, 0, 2, 12, 3000]);
        assert_eq!(out_binary(0, 2).0, vec![0, 0, 0, 2]);
        // 0.0001: weight -1, one group 1
        assert_eq!(out_binary(1, 4).0, vec![1, 0xFFFF, 0, 4, 1]);
    }

    fn text(s: &str) -> Result<NumericParam, BoxError> {
        NumericParam::from_sql_text(&Type::NUMERIC, s.as_bytes(), &FormatOptions::default())
    }

    fn n(value: i128, scale: u8) -> NumericParam {
        NumericParam {
            negative: value < 0,
            digits: value.unsigned_abs().to_string(),
            scale,
        }
    }

    /// A numeric is read exactly in both formats, 30 fraction digits too
    /// (rust_decimal rounds past 28), an exponent moving the point either way;
    /// one past 76 digits fails with 22003's error, a base-10000 digit past
    /// 9999 with 22P03's, and no input panics.
    #[test]
    fn numerics_are_read_exactly() {
        let read = |b: Vec<u8>| NumericParam::from_sql(&Type::NUMERIC, &b).unwrap();
        // 2.7, -0.05, 1e30, 0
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
        assert_eq!(text("1E-7").unwrap(), n(1, 7));
        assert_eq!(text("1.5e-8").unwrap(), n(15, 9));
        assert_eq!(text("-2e-3").unwrap(), n(-2, 3));
        // 1.5 with 80 zeros after it (a scale past 76, the zeros dropped), and
        // 50 digits (a Decimal256's)
        assert_eq!(text(&format!("1.5{}", "0".repeat(80))).unwrap(), n(15, 1));
        let wide = text(&"9".repeat(50)).unwrap();
        assert_eq!((wide.digits.len(), wide.scale), (50, 0));

        let past = binary(&[1000; 20], 19, false, 0);
        let e = NumericParam::from_sql(&Type::NUMERIC, &past).unwrap_err();
        assert!(e.downcast_ref::<NumericRange>().is_some());
        let e = NumericParam::from_sql(&Type::NUMERIC, &binary(&[12345], 0, false, 0)).unwrap_err();
        assert!(e.downcast_ref::<NumericBinary>().is_some());
        for range in ["1e80", "1e-9223372036854775808", "1e99999999999999999999"] {
            let e = text(range).unwrap_err();
            assert!(e.downcast_ref::<NumericRange>().is_some(), "{range}");
        }
        for invalid in ["abc", "€e-1", "1.2.3", "", "e5", "1e"] {
            assert!(text(invalid).is_err(), "{invalid}");
        }
        assert_eq!(text("0e5000").unwrap(), n(0, 0));
        // A zero keeps its scale; underscores between digits; C's spaces only
        assert_eq!(text("0.00").unwrap(), n(0, 2));
        assert_eq!(text("-0.0").unwrap(), n(0, 1));
        assert_eq!(text("0.00e1").unwrap(), n(0, 1));
        assert_eq!(text("1_000.5").unwrap(), n(10005, 1));
        assert_eq!(text("1e1_0").unwrap(), n(10i128.pow(10), 0));
        assert_eq!(text(" \t2.5\n").unwrap(), n(25, 1));
        assert_eq!(text("0e1073741823").unwrap(), n(0, 0));
        for invalid in ["_1", "1_", "1__0", "1_.5", "1._5", "1e_1", "\u{a0}1"] {
            assert!(text(invalid).is_err(), "{invalid}");
        }
        let e = text("1e1073741824").unwrap_err();
        assert!(e.downcast_ref::<NumericRange>().is_some());
    }
}
