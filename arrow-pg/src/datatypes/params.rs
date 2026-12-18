//! A bound parameter's value as PostgreSQL's exec_bind_message reads it.
//!
//! In the text format, bool, int2/4/8, float4/8, bytea, date, time, timestamp,
//! timestamptz and the arrays of these and of text, varchar and bpchar are
//! read by the server's own PostgreSQL input functions ([`set_param_input`],
//! registered once, as the jsonb printer is): pgwire's text parsers are not
//! PostgreSQL's (`''` collapsed, chrono's dates, Rust's `parse`, a naive array
//! split). A numeric keeps 11b's exact reader ([`crate::numeric`]), its array's
//! elements split by the server's array_in. Text, varchar, bpchar and an
//! untyped value are their bytes, in either format.
//!
//! In the binary format the decoders are the wire's, with the checks that keep
//! a value from being misread: text of invalid UTF-8 fails with 22021, a date
//! or a timestamp outside the range the wire prints (0001-01-01, as a BC one
//! would print as another day, to 262143-12-31) or one of PostgreSQL's
//! infinity sentinels with 22008, a time past 23:59:59.999999 with 22008
//! (time_recv's range, less 24:00:00, which a time here can't hold), and an
//! interval holding PostgreSQL 17's infinity with 22008.

use std::error::Error;
use std::fmt;
use std::sync::{Arc, OnceLock};

use datafusion::arrow::array::{Array, ListArray, StringArray};
use datafusion::arrow::datatypes::{DataType, IntervalUnit, TimeUnit};
use datafusion::scalar::ScalarValue;
use pg_interval::Interval;
use pgwire::api::Type;
use pgwire::api::portal::Portal;
use pgwire::error::{ErrorInfo, PgWireError, PgWireResult};
use pgwire::types::FromSqlText;
use pgwire::types::format::FormatOptions;
use postgres_types::FromSql;

use super::declared_param_type;
use super::df::{
    coerce_float_value, coerce_int_value, coerce_interval_value, numeric_list, numeric_range,
};

type BoxError = Box<dyn Error + Sync + Send>;

/// Reads a parameter's text as a value of the given type (the parameter's
/// natural Arrow type, [`declared_param_type`]), as that type's PostgreSQL
/// input function does, failing with its SQLSTATE.
pub type TextInput = fn(text: &str, target: &DataType) -> PgWireResult<ScalarValue>;

/// Splits an array's text into its elements' texts (None for an unquoted
/// NULL), as PostgreSQL's array_in reads it.
pub type ArrayInput = fn(text: &str) -> PgWireResult<Vec<Option<String>>>;

/// The server's text input of parameters.
#[derive(Clone, Copy)]
pub struct ParamInput {
    pub value: TextInput,
    pub elements: ArrayInput,
}

static INPUT: OnceLock<ParamInput> = OnceLock::new();

/// Registers the text input of parameters, once per process. Returns false,
/// keeping the first, if one was registered already.
pub fn set_param_input(input: ParamInput) -> bool {
    INPUT.set(input).is_ok()
}

/// A day and an instant as days and microseconds since 1970: 0001-01-01, the
/// first the wire prints (a BC one would print as another), and the last it
/// sends (chrono's).
const FIRST_DAY: i64 = -719_162;
const LAST_DAY: i64 = 95_026_601;
const MICROS_PER_DAY: i64 = 86_400_000_000;
/// PostgreSQL's epoch, 2000-01-01, in days and microseconds since 1970.
const PG_EPOCH_DAYS: i64 = 10_957;
const PG_EPOCH_MICROS: i64 = PG_EPOCH_DAYS * MICROS_PER_DAY;

/// A decode error with its SQLSTATE, carried through pgwire's parse error.
#[derive(Debug)]
pub(crate) struct ParamError {
    code: &'static str,
    message: String,
}

impl ParamError {
    fn boxed(code: &'static str, message: impl Into<String>) -> BoxError {
        Box::new(ParamError {
            code,
            message: message.into(),
        })
    }
}

impl fmt::Display for ParamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl Error for ParamError {}

pub(crate) fn user_error(code: &str, message: impl Into<String>) -> PgWireError {
    PgWireError::UserError(Box::new(ErrorInfo::new(
        "ERROR".to_owned(),
        code.to_owned(),
        message.into(),
    )))
}

/// A decode that failed with a [`ParamError`] as its SQLSTATE; any other as
/// it is.
pub(crate) fn coded(e: PgWireError) -> PgWireError {
    match &e {
        PgWireError::FailedToParseParameter(source) => match source.downcast_ref::<ParamError>() {
            Some(p) => user_error(p.code, p.message.clone()),
            None => e,
        },
        _ => e,
    }
}

/// `raw` as text: 22021 for invalid UTF-8.
fn checked_utf8(raw: &[u8]) -> Result<&str, BoxError> {
    std::str::from_utf8(raw)
        .map_err(|_| ParamError::boxed("22021", "invalid byte sequence for encoding \"UTF8\""))
}

/// A text, varchar or bpchar parameter, in either format, as its bytes; a
/// `bpchar`'s without its trailing spaces, which bpchar ignores, so it is
/// stored and compared as PostgreSQL's assignment and comparison read it.
pub(crate) fn text<S>(portal: &Portal<S>, i: usize, bpchar: bool) -> PgWireResult<Option<String>> {
    match portal.parameters.get(i) {
        Some(Some(raw)) => checked_utf8(raw)
            .map(|t| match bpchar {
                true => Some(t.trim_end_matches(' ').to_owned()),
                false => Some(t.to_owned()),
            })
            .map_err(|e| coded(PgWireError::FailedToParseParameter(e))),
        _ => Ok(None),
    }
}

/// The natural Arrow type of a parameter the server's input reads in the text
/// format; None for one the fork reads (numeric, the text types, jsonb, uuid,
/// ...). An interval is read so though it is not declared (a use types it).
fn read_by_input(pg_type: &Type) -> Option<DataType> {
    let interval = || DataType::Interval(IntervalUnit::MonthDayNano);
    match *pg_type {
        Type::INTERVAL => return Some(interval()),
        Type::INTERVAL_ARRAY => return Some(DataType::new_list(interval(), true)),
        _ => {}
    }
    let read = matches!(
        *pg_type,
        Type::BOOL
            | Type::INT2
            | Type::INT4
            | Type::INT8
            | Type::FLOAT4
            | Type::FLOAT8
            | Type::BYTEA
            | Type::DATE
            | Type::TIME
            | Type::TIMESTAMP
            | Type::TIMESTAMPTZ
            | Type::BOOL_ARRAY
            | Type::INT2_ARRAY
            | Type::INT4_ARRAY
            | Type::INT8_ARRAY
            | Type::FLOAT4_ARRAY
            | Type::FLOAT8_ARRAY
            | Type::BYTEA_ARRAY
            | Type::DATE_ARRAY
            | Type::TIME_ARRAY
            | Type::TIMESTAMP_ARRAY
            | Type::TIMESTAMPTZ_ARRAY
            | Type::TEXT_ARRAY
            | Type::VARCHAR_ARRAY
            | Type::BPCHAR_ARRAY
    );
    read.then(|| declared_param_type(pg_type)).flatten()
}

/// A text-format parameter the server's input reads, as the plan's type
/// (`inferred`); None for a NULL, a binary one, or a type the fork reads.
pub(crate) fn text_value<S>(
    portal: &Portal<S>,
    i: usize,
    pg_type: &Type,
    inferred: Option<&DataType>,
) -> PgWireResult<Option<ScalarValue>> {
    let Some(Some(raw)) = portal.parameters.get(i) else {
        return Ok(None);
    };
    if portal.parameter_format.is_binary(i) {
        return Ok(None);
    }
    let target = read_by_input(pg_type);
    if target.is_none() && *pg_type != Type::NUMERIC_ARRAY {
        return Ok(None);
    }
    let text = checked_utf8(raw).map_err(|e| coded(PgWireError::FailedToParseParameter(e)))?;
    let Some(input) = INPUT.get() else {
        return Err(user_error(
            "XX000",
            "no text input of parameters is registered",
        ));
    };
    let Some(target) = target else {
        // numeric[]: array_in's elements, each read exactly by numeric_in.
        let options = FormatOptions::default();
        let elements = (input.elements)(text)?
            .iter()
            .map(|e| {
                e.as_ref()
                    .map(|e| {
                        crate::numeric::NumericParam::from_sql_text(
                            &Type::NUMERIC,
                            e.as_bytes(),
                            &options,
                        )
                    })
                    .transpose()
                    .map_err(|e| numeric_range(PgWireError::FailedToParseParameter(e)))
            })
            .collect::<PgWireResult<Vec<_>>>()?;
        return numeric_list(Some(elements)).map(Some);
    };
    let mut value = (input.value)(text, &target)?;
    if *pg_type == Type::BPCHAR_ARRAY {
        value = bpchar_elements(value)?;
    }
    coerced(value, inferred).map(Some)
}

/// A bpchar[]'s text elements without their trailing spaces, which bpchar
/// ignores, as a bpchar parameter is read ([`text`]): `code = ANY ($1)` with
/// `{"a  "}` matches a char(n) column's `a`, as PostgreSQL's bpchar[] does.
pub(crate) fn bpchar_elements(v: ScalarValue) -> PgWireResult<ScalarValue> {
    let ScalarValue::List(list) = v else {
        return Ok(v);
    };
    let Some(texts) = list.values().as_any().downcast_ref::<StringArray>() else {
        return Ok(ScalarValue::List(list));
    };
    let trimmed: StringArray = texts
        .iter()
        .map(|t| t.map(|t| t.trim_end_matches(' ')))
        .collect();
    let (field, offsets, _, nulls) = Arc::unwrap_or_clone(list).into_parts();
    ListArray::try_new(field, offsets, Arc::new(trimmed), nulls)
        .map(|l| ScalarValue::List(Arc::new(l)))
        .map_err(|e| user_error("XX000", e.to_string()))
}

/// A parameter read at its natural type as the plan's type, as the binary
/// decoders give it: an integer or a float checked into the plan's numeric
/// type, a timestamp or a time at the plan's unit, a list with the plan's
/// element field (its `pg.type`); anything else as it is.
pub(crate) fn coerced(v: ScalarValue, inferred: Option<&DataType>) -> PgWireResult<ScalarValue> {
    match (v, inferred) {
        (ScalarValue::Time64Microsecond(us), t) => time_at(us, t),
        (v, None) => Ok(v),
        (ScalarValue::Int16(n), Some(t)) => coerce_int_value(n.map(i64::from), t),
        (ScalarValue::Int32(n), Some(t)) => coerce_int_value(n.map(i64::from), t),
        (ScalarValue::Int64(n), Some(t)) => coerce_int_value(n, t),
        (ScalarValue::Float32(f), Some(t)) => coerce_float_value(f.map(f64::from), t),
        (ScalarValue::Float64(f), Some(t)) => coerce_float_value(f, t),
        (ScalarValue::TimestampMicrosecond(us, zone), Some(t)) => timestamp_at(us, zone, t),
        (ScalarValue::IntervalMonthDayNano(Some(i)), Some(t)) => {
            let us = i.nanoseconds.div_euclid(1000);
            coerce_interval_value(Some(Interval::new(i.months, i.days, us)), t)
        }
        (ScalarValue::List(l), Some(t)) => Ok(ScalarValue::List(relisted(l, t)?)),
        (v, _) => Ok(v),
    }
}

/// A list of the plan's list type when only its element field differs (its
/// name, nullability or `pg.type`): the same buffers under that field.
pub(crate) fn relisted(list: Arc<ListArray>, inferred: &DataType) -> PgWireResult<Arc<ListArray>> {
    let DataType::List(field) = inferred else {
        return Ok(list);
    };
    let DataType::List(own) = list.data_type() else {
        return Ok(list);
    };
    if own == field || own.data_type() != field.data_type() {
        return Ok(list);
    }
    let (_, offsets, values, nulls) = Arc::unwrap_or_clone(list).into_parts();
    ListArray::try_new(Arc::clone(field), offsets, values, nulls)
        .map(Arc::new)
        .map_err(|e| user_error("XX000", e.to_string()))
}

fn out_of_range(what: &str) -> PgWireError {
    user_error("22008", format!("{what} out of range"))
}

/// Microseconds since 1970 at the plan's timestamp type: its unit, and its
/// zone for a timestamptz (`zone` Some); a timestamp keeps no zone.
pub(crate) fn timestamp_at(
    us: Option<i64>,
    zone: Option<Arc<str>>,
    inferred: &DataType,
) -> PgWireResult<ScalarValue> {
    let DataType::Timestamp(unit, tz) = inferred else {
        return Err(user_error(
            "22023",
            format!("Cannot coerce a timestamp to {inferred:?}"),
        ));
    };
    let tz = zone.and(tz.clone());
    Ok(match unit {
        TimeUnit::Second => ScalarValue::TimestampSecond(us.map(|t| t.div_euclid(1_000_000)), tz),
        TimeUnit::Millisecond => {
            ScalarValue::TimestampMillisecond(us.map(|t| t.div_euclid(1000)), tz)
        }
        TimeUnit::Microsecond => ScalarValue::TimestampMicrosecond(us, tz),
        TimeUnit::Nanosecond => {
            let ns = us
                .map(|t| t.checked_mul(1000).ok_or_else(|| out_of_range("timestamp")))
                .transpose()?;
            ScalarValue::TimestampNanosecond(ns, tz)
        }
    })
}

/// Microseconds since midnight at the plan's time type; nanoseconds where the
/// plan has none, as the fork binds a time.
pub(crate) fn time_at(us: Option<i64>, inferred: Option<&DataType>) -> PgWireResult<ScalarValue> {
    Ok(match inferred {
        Some(DataType::Time64(TimeUnit::Microsecond)) => ScalarValue::Time64Microsecond(us),
        Some(DataType::Time32(TimeUnit::Millisecond)) => {
            ScalarValue::Time32Millisecond(us.map(|t| (t / 1000) as i32))
        }
        Some(DataType::Time32(TimeUnit::Second)) => {
            ScalarValue::Time32Second(us.map(|t| (t / 1_000_000) as i32))
        }
        _ => ScalarValue::Time64Nanosecond(us.map(|t| t * 1000)),
    })
}

/// A binary interval: PostgreSQL 17's infinity (every field at its end)
/// fails with 22008, as an interval here can't hold it and would compute it
/// as a finite one; so does a time part past what nanoseconds hold (about
/// 2,562,047 hours), which every decoder multiplies by 1000.
pub(crate) fn finite(i: Interval) -> PgWireResult<Interval> {
    let fields = (i.months, i.days, i.microseconds);
    let infinite =
        fields == (i32::MAX, i32::MAX, i64::MAX) || fields == (i32::MIN, i32::MIN, i64::MIN);
    match infinite || i.microseconds.checked_mul(1000).is_none() {
        true => Err(out_of_range("interval")),
        false => Ok(i),
    }
}

/// Implements the text form, which the server's input reads before a decoder
/// is reached, as an error.
macro_rules! binary_only {
    ($t:ty) => {
        impl<'a> FromSqlText<'a> for $t {
            fn from_sql_text(
                _ty: &Type,
                _input: &'a [u8],
                _options: &FormatOptions,
            ) -> Result<Self, BoxError> {
                Err("a text-format parameter is read by the server's input".into())
            }
        }
    };
}

/// A binary text, varchar or bpchar (an array's element too).
#[derive(Debug)]
pub(crate) struct PgText(pub String);

impl<'a> FromSql<'a> for PgText {
    fn from_sql(_ty: &Type, raw: &'a [u8]) -> Result<Self, BoxError> {
        checked_utf8(raw).map(|t| PgText(t.to_owned()))
    }

    fn accepts(ty: &Type) -> bool {
        matches!(*ty, Type::TEXT | Type::VARCHAR | Type::BPCHAR)
    }
}

binary_only!(PgText);

/// A binary date (date_send: days since 2000-01-01) as days since 1970.
#[derive(Debug)]
pub(crate) struct PgDate(pub i32);

impl<'a> FromSql<'a> for PgDate {
    fn from_sql(_ty: &Type, raw: &'a [u8]) -> Result<Self, BoxError> {
        let days = i64::from(i32::from_be_bytes(raw.try_into()?)) + PG_EPOCH_DAYS;
        match (FIRST_DAY..=LAST_DAY).contains(&days) {
            true => Ok(PgDate(days as i32)),
            false => Err(ParamError::boxed("22008", "date out of range")),
        }
    }

    fn accepts(ty: &Type) -> bool {
        *ty == Type::DATE
    }
}

binary_only!(PgDate);

/// A binary timestamp or timestamptz (microseconds since 2000-01-01) as
/// microseconds since 1970.
#[derive(Debug)]
pub(crate) struct PgTimestamp(pub i64);

impl<'a> FromSql<'a> for PgTimestamp {
    fn from_sql(_ty: &Type, raw: &'a [u8]) -> Result<Self, BoxError> {
        let at = i64::from_be_bytes(raw.try_into()?).checked_add(PG_EPOCH_MICROS);
        match at
            .filter(|t| (FIRST_DAY * MICROS_PER_DAY..(LAST_DAY + 1) * MICROS_PER_DAY).contains(t))
        {
            Some(t) => Ok(PgTimestamp(t)),
            None => Err(ParamError::boxed("22008", "timestamp out of range")),
        }
    }

    fn accepts(ty: &Type) -> bool {
        matches!(*ty, Type::TIMESTAMP | Type::TIMESTAMPTZ)
    }
}

binary_only!(PgTimestamp);

/// A binary time (microseconds since midnight).
#[derive(Debug)]
pub(crate) struct PgTime(pub i64);

impl<'a> FromSql<'a> for PgTime {
    fn from_sql(_ty: &Type, raw: &'a [u8]) -> Result<Self, BoxError> {
        let us = i64::from_be_bytes(raw.try_into()?);
        match (0..MICROS_PER_DAY).contains(&us) {
            true => Ok(PgTime(us)),
            false => Err(ParamError::boxed("22008", "time out of range")),
        }
    }

    fn accepts(ty: &Type) -> bool {
        *ty == Type::TIME
    }
}

binary_only!(PgTime);

/// A binary array's header (array_send's: its dimension count, a flag, the
/// element oid, then each dimension's length and lower bound) checked as
/// PostgreSQL's array_recv checks it: elements, each at least its 4-byte
/// length, needing more bytes than the message holds fail with 22P03, before a
/// decoder sizes a vector by the header's count. A lower bound other than 1
/// fails with 0A000: a list keeps none, so `$1[1]` would read another element;
/// an empty array takes any.
pub(crate) fn array_header(raw: &[u8]) -> PgWireResult<()> {
    let word = |i: usize| {
        let b = raw.get(4 * i..4 * i + 4)?;
        Some(i32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    };
    let insufficient = || user_error("22P03", "insufficient data left in message");
    let (Some(dims), Some(_), Some(_)) = (word(0), word(1), word(2)) else {
        return Err(insufficient());
    };
    // The element count, when the message holds a length for each.
    let held = || -> Option<u64> {
        let dims = usize::try_from(dims).ok()?;
        let header = 12usize.checked_add(dims.checked_mul(8)?)?;
        let mut elements = 1u64;
        for d in 0..dims {
            let length = u64::try_from(word(3 + 2 * d)?).ok()?;
            elements = elements.checked_mul(length)?;
        }
        let left = raw.len().checked_sub(header)? as u64;
        let count = if dims == 0 { 0 } else { elements };
        (count.checked_mul(4)? <= left).then_some(count)
    };
    let Some(count) = held() else {
        return Err(insufficient());
    };
    // An empty array is `{}` whatever its bounds, as array_recv returns it.
    let bounds = if count == 0 {
        0
    } else {
        usize::try_from(dims).unwrap_or(0)
    };
    if (0..bounds).any(|d| word(4 + 2 * d) != Some(1)) {
        return Err(user_error(
            "0A000",
            "an array lower bound other than 1 is not supported",
        ));
    }
    Ok(())
}
