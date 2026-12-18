use std::iter;
use std::sync::Arc;

use arrow_schema::IntervalUnit;
use datafusion::arrow::datatypes::{DataType, TimeUnit, i256};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::ParamValues;
use datafusion::prelude::*;
use datafusion::scalar::ScalarValue;
use futures::{StreamExt, stream};
use pg_interval::Interval;
use pgwire::api::Type;
use pgwire::api::portal::{Format, Portal};
use pgwire::api::results::QueryResponse;
use pgwire::error::{ErrorInfo, PgWireError, PgWireResult};
use pgwire::messages::data::DataRow;
use pgwire::types::format::FormatOptions;

use super::{arrow_schema_to_pg_fields, encode_recordbatch, into_pg_type, param_zone, params};

pub async fn encode_dataframe(
    df: DataFrame,
    format: &Format,
    data_format_options: Option<Arc<FormatOptions>>,
) -> PgWireResult<QueryResponse> {
    let fields = Arc::new(arrow_schema_to_pg_fields(
        df.schema().as_arrow(),
        format,
        data_format_options,
    )?);

    let recordbatch_stream = df
        .execute_stream()
        .await
        .map_err(|e| PgWireError::ApiError(Box::new(e)))?;

    let fields_ref = fields.clone();
    let pg_row_stream = recordbatch_stream
        .map(move |rb: datafusion::error::Result<RecordBatch>| {
            let row_stream: Box<dyn Iterator<Item = PgWireResult<DataRow>> + Send + Sync> = match rb
            {
                Ok(rb) => encode_recordbatch(fields_ref.clone(), rb),
                Err(e) => Box::new(iter::once(Err(PgWireError::ApiError(e.into())))),
            };
            stream::iter(row_stream)
        })
        .flatten();
    Ok(QueryResponse::new(fields, pg_row_stream))
}

fn invalid_parameter_error(msg: impl Into<String>) -> PgWireError {
    PgWireError::UserError(Box::new(ErrorInfo::new(
        "ERROR".to_owned(),
        "22023".to_owned(),
        msg.into(),
    )))
}

fn out_of_range_error(source: &str, value: i64, target: &DataType) -> PgWireError {
    invalid_parameter_error(format!(
        "{} value {} is out of range for {:?}",
        source, value, target
    ))
}

fn checked_int_cast<T>(value: i64, target: &DataType) -> PgWireResult<T>
where
    T: TryFrom<i64>,
{
    T::try_from(value).map_err(|_| out_of_range_error("INT", value, target))
}

pub(crate) fn coerce_int_value(value: Option<i64>, target: &DataType) -> PgWireResult<ScalarValue> {
    match target {
        DataType::Int8 => Ok(ScalarValue::Int8(
            value.map(|n| checked_int_cast(n, target)).transpose()?,
        )),
        DataType::Int16 => Ok(ScalarValue::Int16(
            value.map(|n| checked_int_cast(n, target)).transpose()?,
        )),
        DataType::Int32 => Ok(ScalarValue::Int32(
            value.map(|n| checked_int_cast(n, target)).transpose()?,
        )),
        DataType::Int64 => Ok(ScalarValue::Int64(value)),
        DataType::UInt8 => Ok(ScalarValue::UInt8(
            value.map(|n| checked_int_cast(n, target)).transpose()?,
        )),
        DataType::UInt16 => Ok(ScalarValue::UInt16(
            value.map(|n| checked_int_cast(n, target)).transpose()?,
        )),
        DataType::UInt32 => Ok(ScalarValue::UInt32(
            value.map(|n| checked_int_cast(n, target)).transpose()?,
        )),
        DataType::UInt64 => Ok(ScalarValue::UInt64(
            value.map(|n| checked_int_cast(n, target)).transpose()?,
        )),
        DataType::Float32 => Ok(ScalarValue::Float32(value.map(|n| n as f32))),
        DataType::Float64 => Ok(ScalarValue::Float64(value.map(|n| n as f64))),
        DataType::Timestamp(TimeUnit::Second, _) => Ok(ScalarValue::TimestampSecond(value, None)),
        DataType::Timestamp(TimeUnit::Millisecond, _) => Ok(ScalarValue::TimestampMillisecond(
            value.map(|n| n * 1000),
            None,
        )),
        DataType::Timestamp(TimeUnit::Microsecond, _) => Ok(ScalarValue::TimestampMicrosecond(
            value.map(|n| n * 1_000_000),
            None,
        )),
        DataType::Timestamp(TimeUnit::Nanosecond, _) => Ok(ScalarValue::TimestampNanosecond(
            value.map(|n| n * 1_000_000_000),
            None,
        )),
        _ => Err(invalid_parameter_error(format!(
            "Cannot coerce integer value to {:?}",
            target
        ))),
    }
}

fn checked_float_cast<T>(value: f64, target: &DataType) -> PgWireResult<T>
where
    T: TryFrom<i64>,
{
    if !value.is_finite() {
        return Err(invalid_parameter_error(format!(
            "FLOAT value {} is out of range for {:?}",
            value, target
        )));
    }
    let n = value as i64;
    if (n as f64 - value).abs() > f64::EPSILON {
        return Err(out_of_range_error("FLOAT", n, target));
    }
    T::try_from(n).map_err(|_| out_of_range_error("FLOAT", n, target))
}

/// A bound numeric as a decimal of its own precision and scale, a Decimal128
/// when it fits 38 digits and a Decimal256 past them (as DataFusion types a SQL
/// literal); a NULL of the inferred type.
fn numeric_scalar(
    value: Option<crate::numeric::NumericParam>,
    inferred: Option<&DataType>,
) -> PgWireResult<ScalarValue> {
    let unparsed = || invalid_parameter_error("a numeric's digits did not parse");
    Ok(match (value, inferred) {
        (Some(v), _) if v.precision() <= 38 => {
            let m: i128 = v.digits.parse().map_err(|_| unparsed())?;
            let m = if v.negative { -m } else { m };
            ScalarValue::Decimal128(Some(m), v.precision(), v.scale as i8)
        }
        (Some(v), _) => {
            let m = i256::from_string(&v.digits).ok_or_else(unparsed)?;
            let m = if v.negative { m.wrapping_neg() } else { m };
            ScalarValue::Decimal256(Some(m), v.precision(), v.scale as i8)
        }
        (None, Some(t)) => {
            ScalarValue::try_from(t).map_err(|e| PgWireError::ApiError(Box::new(e)))?
        }
        (None, None) => ScalarValue::Decimal128(None, 38, 0),
    })
}

/// A bound array as a list of `element`'s scalars, a NULL array as a NULL list.
fn listed<T>(
    values: Option<Vec<Option<T>>>,
    element: impl Fn(Option<T>) -> ScalarValue,
    t: DataType,
) -> ScalarValue {
    match values {
        Some(values) => {
            let scalars: Vec<ScalarValue> = values.into_iter().map(element).collect();
            ScalarValue::List(ScalarValue::new_list_nullable(&scalars, &t))
        }
        None => ScalarValue::new_null_list(t, true, 1),
    }
}

/// A bound numeric[] exactly, as a bound numeric is (`numeric_scalar`): every
/// element at the array's widest scale, in a decimal of 38 digits when each
/// fits there, else of 76; past 76 it is numeric_value_out_of_range (22003).
pub(crate) fn numeric_list(
    values: Option<Vec<Option<crate::numeric::NumericParam>>>,
) -> PgWireResult<ScalarValue> {
    let Some(values) = values else {
        return Ok(ScalarValue::new_null_list(
            DataType::Decimal128(38, 0),
            true,
            1,
        ));
    };
    let present = || values.iter().flatten();
    let scale = present().map(|v| v.scale).max().unwrap_or(0);
    let int_digits = present()
        .map(|v| v.digits.len().saturating_sub(usize::from(v.scale)))
        .max()
        .unwrap_or(0);
    let digits = int_digits + usize::from(scale);
    if digits > 76 {
        return Err(PgWireError::UserError(Box::new(ErrorInfo::new(
            "ERROR".to_owned(),
            "22003".to_owned(),
            format!("a numeric[] of {digits} digits at one scale is out of range"),
        ))));
    }
    let unparsed = || invalid_parameter_error("a numeric's digits did not parse");
    // Its digits at the array's scale, signed.
    let at_scale = |v: &crate::numeric::NumericParam| {
        let zeros = "0".repeat(usize::from(scale - v.scale));
        (v.negative, format!("{}{zeros}", v.digits))
    };
    let s = scale as i8;
    let (t, scalars) = if digits <= 38 {
        let t = DataType::Decimal128(38, s);
        let element = |v: &Option<crate::numeric::NumericParam>| -> PgWireResult<ScalarValue> {
            let m = match v {
                Some(v) => {
                    let (negative, m) = at_scale(v);
                    let m: i128 = m.parse().map_err(|_| unparsed())?;
                    Some(if negative { -m } else { m })
                }
                None => None,
            };
            Ok(ScalarValue::Decimal128(m, 38, s))
        };
        (
            t,
            values
                .iter()
                .map(element)
                .collect::<PgWireResult<Vec<_>>>()?,
        )
    } else {
        let t = DataType::Decimal256(76, s);
        let element = |v: &Option<crate::numeric::NumericParam>| -> PgWireResult<ScalarValue> {
            let m = match v {
                Some(v) => {
                    let (negative, m) = at_scale(v);
                    let m = i256::from_string(&m).ok_or_else(unparsed)?;
                    Some(if negative { m.wrapping_neg() } else { m })
                }
                None => None,
            };
            Ok(ScalarValue::Decimal256(m, 76, s))
        };
        (
            t,
            values
                .iter()
                .map(element)
                .collect::<PgWireResult<Vec<_>>>()?,
        )
    };
    Ok(ScalarValue::List(ScalarValue::new_list_nullable(
        &scalars, &t,
    )))
}

/// A numeric past the 76 digits a bound decimal holds as PostgreSQL's
/// numeric_value_out_of_range, and a binary one whose digit is not base 10000
/// as its invalid_binary_representation, rather than a parse error.
pub(crate) fn numeric_range(e: PgWireError) -> PgWireError {
    let code = match &e {
        PgWireError::FailedToParseParameter(source) => {
            if source
                .downcast_ref::<crate::numeric::NumericRange>()
                .is_some()
            {
                "22003"
            } else if source
                .downcast_ref::<crate::numeric::NumericBinary>()
                .is_some()
            {
                "22P03"
            } else {
                return e;
            }
        }
        _ => return e,
    };
    PgWireError::UserError(Box::new(ErrorInfo::new(
        "ERROR".to_owned(),
        code.to_owned(),
        e.to_string(),
    )))
}

pub(crate) fn coerce_float_value(
    value: Option<f64>,
    target: &DataType,
) -> PgWireResult<ScalarValue> {
    match target {
        DataType::Int8 => Ok(ScalarValue::Int8(
            value.map(|n| checked_float_cast(n, target)).transpose()?,
        )),
        DataType::Int16 => Ok(ScalarValue::Int16(
            value.map(|n| checked_float_cast(n, target)).transpose()?,
        )),
        DataType::Int32 => Ok(ScalarValue::Int32(
            value.map(|n| checked_float_cast(n, target)).transpose()?,
        )),
        DataType::Int64 => Ok(ScalarValue::Int64(
            value.map(|n| checked_float_cast(n, target)).transpose()?,
        )),
        DataType::UInt8 => Ok(ScalarValue::UInt8(
            value.map(|n| checked_float_cast(n, target)).transpose()?,
        )),
        DataType::UInt16 => Ok(ScalarValue::UInt16(
            value.map(|n| checked_float_cast(n, target)).transpose()?,
        )),
        DataType::UInt32 => Ok(ScalarValue::UInt32(
            value.map(|n| checked_float_cast(n, target)).transpose()?,
        )),
        DataType::UInt64 => Ok(ScalarValue::UInt64(
            value.map(|n| checked_float_cast(n, target)).transpose()?,
        )),
        DataType::Float32 => Ok(ScalarValue::Float32(value.map(|n| n as f32))),
        DataType::Float64 => Ok(ScalarValue::Float64(value)),
        _ => Err(invalid_parameter_error(format!(
            "Cannot coerce float value to {:?}",
            target
        ))),
    }
}

pub(crate) fn coerce_interval_value(
    value: Option<Interval>,
    target: &DataType,
) -> PgWireResult<ScalarValue> {
    match target {
        DataType::Interval(IntervalUnit::YearMonth) => Ok(match value {
            Some(i) => {
                if i.days != 0 || i.microseconds != 0 {
                    return Err(invalid_parameter_error(
                        "Cannot coerce INTERVAL with days or time components to YearMonth interval",
                    ));
                }
                ScalarValue::IntervalYearMonth(Some(i.months))
            }
            None => ScalarValue::IntervalYearMonth(None),
        }),
        DataType::Interval(IntervalUnit::DayTime) => Ok(match value {
            Some(i) => {
                if i.months != 0 {
                    return Err(invalid_parameter_error(
                        "Cannot coerce INTERVAL with months component to DayTime interval",
                    ));
                }
                if i.microseconds % 1000 != 0 {
                    return Err(invalid_parameter_error(
                        "Cannot coerce INTERVAL with sub-millisecond precision to DayTime interval",
                    ));
                }
                // A day-time interval holds about 24.8 days of time in its milliseconds: past them,
                // PostgreSQL's interval field overflow, never a wrapped value.
                let millis = i32::try_from(i.microseconds / 1000).map_err(|_| {
                    params::user_error("22015", "interval field value out of range")
                })?;
                ScalarValue::new_interval_dt(i.days, millis)
            }
            None => ScalarValue::IntervalDayTime(None),
        }),
        DataType::Interval(IntervalUnit::MonthDayNano) | DataType::Duration(_) => Ok(match value {
            Some(i) => ScalarValue::new_interval_mdn(i.months, i.days, i.microseconds * 1_000i64),
            None => ScalarValue::IntervalMonthDayNano(None),
        }),
        _ => Err(invalid_parameter_error(format!(
            "Cannot coerce INTERVAL to {:?}",
            target
        ))),
    }
}

/// A Postgres `oid` parameter decoded as a signed `i32`.
///
/// Postgres has no unsigned integer types, and DataFusion catalog `oid` columns
/// are stored as `Int32`, so decode the 4-byte OID value directly as `i32`
/// rather than going through `u32`.
#[derive(Debug)]
struct OidParam(i32);

impl<'a> postgres_types::FromSql<'a> for OidParam {
    fn from_sql(
        _ty: &Type,
        raw: &'a [u8],
    ) -> Result<Self, Box<dyn std::error::Error + Sync + Send>> {
        if raw.len() != 4 {
            return Err("oid parameter must be exactly 4 bytes".into());
        }
        Ok(OidParam(i32::from_be_bytes([
            raw[0], raw[1], raw[2], raw[3],
        ])))
    }

    fn accepts(ty: &Type) -> bool {
        ty == &Type::OID
    }
}

impl<'a> pgwire::types::FromSqlText<'a> for OidParam {
    fn from_sql_text(
        _ty: &Type,
        input: &'a [u8],
        _format_options: &FormatOptions,
    ) -> Result<Self, Box<dyn std::error::Error + Sync + Send>> {
        let text = std::str::from_utf8(input)?;
        let value: i64 = text.trim().parse()?;
        Ok(OidParam(value as i32))
    }
}

/// Decode a pgvector `vector` parameter value sent by a client over the wire.
#[cfg(feature = "pgvector")]
#[derive(Debug)]
struct VectorParam(Vec<f32>);

#[cfg(feature = "pgvector")]
impl VectorParam {
    /// The pgvector binary layout is a big-endian `u16` dimension, an unused
    /// `u16` that must be 0, then that many big-endian IEEE float32 elements.
    fn from_binary(raw: &[u8]) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        if raw.len() < 4 {
            return Err("vector parameter binary payload too short".into());
        }
        let dim = u16::from_be_bytes([raw[0], raw[1]]) as usize;
        let unused = u16::from_be_bytes([raw[2], raw[3]]);
        if unused != 0 {
            return Err("vector parameter binary payload has a non-zero unused word".into());
        }
        if dim == 0 {
            return Err("vector parameter dimension must be positive".into());
        }
        if raw.len() != 4 + dim * 4 {
            return Err("vector parameter binary payload has wrong length".into());
        }
        let mut values = Vec::with_capacity(dim);
        for i in 0..dim {
            let off = 4 + i * 4;
            values.push(f32::from_be_bytes([
                raw[off],
                raw[off + 1],
                raw[off + 2],
                raw[off + 3],
            ]));
        }
        Ok(VectorParam(values))
    }

    /// The pgvector text form is `[1,2,3]`.
    fn from_text(raw: &[u8]) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let text = std::str::from_utf8(raw)?;
        parse_vector_text(text)
            .map(VectorParam)
            .ok_or_else(|| "invalid pgvector text parameter (expected e.g. [1,2,3])".into())
    }
}

/// Parse a pgvector text literal such as `[1,2,3]` into its `f32` elements.
///
/// This is the single home for the pgvector text format: it is used by the
/// wire parameter decoder above and by the SQL-level rewrite in
/// `datafusion-postgres`. It rejects malformed input and non-finite elements
/// (`inf`/`NaN`), which cannot be re-rendered as valid SQL number literals.
pub fn parse_vector_text(text: &str) -> Option<Vec<f32>> {
    let text = text.trim();
    if !(text.starts_with('[') && text.ends_with(']') && text.len() >= 2) {
        return None;
    }
    let inner = &text[1..text.len() - 1];
    if inner.trim().is_empty() {
        return None;
    }
    let mut values = Vec::new();
    for part in inner.split(',') {
        let value: f32 = part.trim().parse().ok()?;
        if !value.is_finite() {
            return None;
        }
        values.push(value);
    }
    Some(values)
}

#[cfg(feature = "pgvector")]
impl<'a> postgres_types::FromSql<'a> for VectorParam {
    fn from_sql(
        _ty: &Type,
        raw: &'a [u8],
    ) -> Result<Self, Box<dyn std::error::Error + Sync + Send>> {
        VectorParam::from_binary(raw)
    }

    fn accepts(ty: &Type) -> bool {
        ty.oid() == crate::datatypes::PG_VECTOR_TYPE_OID
    }
}

#[cfg(feature = "pgvector")]
impl<'a> pgwire::types::FromSqlText<'a> for VectorParam {
    fn from_sql_text(
        _ty: &Type,
        input: &'a [u8],
        _format_options: &FormatOptions,
    ) -> Result<Self, Box<dyn std::error::Error + Sync + Send>> {
        VectorParam::from_text(input)
    }
}

/// Turn a decoded vector parameter into the DataFusion scalar expected by the
/// `vector(n)` column it is bound to.
#[cfg(feature = "pgvector")]
fn vector_param_to_scalar(
    value: Option<VectorParam>,
    inferred: Option<&DataType>,
) -> PgWireResult<ScalarValue> {
    use datafusion::arrow::array::FixedSizeListArray;
    use datafusion::arrow::buffer::NullBuffer;
    use datafusion::arrow::datatypes::Field as ArrowField;

    let (dim, inner) = match inferred {
        Some(DataType::FixedSizeList(field, n)) => (*n as usize, Arc::new(field.as_ref().clone())),
        Some(DataType::List(field)) => (0, Arc::new(field.as_ref().clone())),
        _ => (
            0,
            Arc::new(ArrowField::new_list_field(DataType::Float32, true)),
        ),
    };

    let Some(VectorParam(values)) = value else {
        // SQL NULL vector: a single null FixedSizeList element.
        let inner = ArrowField::new_list_field(DataType::Float32, true);
        let values = datafusion::arrow::array::Float32Array::from(vec![0.0f32; dim]);
        let array = FixedSizeListArray::try_new(
            Arc::new(inner),
            dim as i32,
            Arc::new(values),
            Some(NullBuffer::from(vec![false])),
        )
        .map_err(|e| invalid_parameter_error(e.to_string()))?;
        return Ok(ScalarValue::FixedSizeList(Arc::new(array)));
    };

    // Fixed-dimension vector column (`vector(n)`): honor the declared size.
    if dim > 0 {
        if values.len() != dim {
            return Err(invalid_parameter_error(format!(
                "expected {dim} dimensions for vector parameter, got {}",
                values.len()
            )));
        }
        let array = FixedSizeListArray::try_new(
            Arc::new(inner.as_ref().clone()),
            dim as i32,
            Arc::new(datafusion::arrow::array::Float32Array::from(values)),
            None,
        )
        .map_err(|e| invalid_parameter_error(e.to_string()))?;
        return Ok(ScalarValue::FixedSizeList(Arc::new(array)));
    }

    // Bare `vector` (no declared dimension): a plain list of float32.
    let scalars: Vec<ScalarValue> = values
        .into_iter()
        .map(|v| ScalarValue::Float32(Some(v)))
        .collect();
    Ok(ScalarValue::List(ScalarValue::new_list_nullable(
        &scalars,
        &DataType::Float32,
    )))
}

/// Deserialize client provided parameter data.
///
/// First we try to use the type information from `pg_type_hint`, which is
/// provided by the client.
/// If the type is empty or unknown, we fallback to datafusion inferenced type
/// from `inferenced_types`.
/// An error will be raised when neither sources can provide type information.
///
/// This is a convenience wrapper that passes no server-decided parameter types
/// (see [`deserialize_parameters_with_server_types`]).
pub fn deserialize_parameters<S>(
    portal: &Portal<S>,
    inferenced_types: &[Option<&DataType>],
) -> PgWireResult<ParamValues>
where
    S: Clone,
{
    deserialize_parameters_with_server_types(portal, inferenced_types, &[])
}

/// Deserialize client provided parameter data using the server-decided
/// parameter wire types.
///
/// pgwire does not persist the parameter types it advertised in
/// `ParameterDescription` onto the portal, so the caller recomputes them from
/// the logical plan (see the planner's parameter overrides) and passes them in
/// `server_types` (positionally aligned with the parameters). A value of `None`
/// for a position means "no server-decided type", falling back to the client's
/// `pg_type_hint` and then the DataFusion-inferred type.
///
/// This is what lets semantically-typed parameters (e.g. a pgvector `vector`
/// bound to a `vector(n)` column) be decoded with their real wire format rather
/// than the physical Arrow type mapping (`FixedSizeList` -> `float4[]`).
pub fn deserialize_parameters_with_server_types<S>(
    portal: &Portal<S>,
    inferenced_types: &[Option<&DataType>],
    server_types: &[Option<&Type>],
) -> PgWireResult<ParamValues>
where
    S: Clone,
{
    fn get_pg_type(
        server_type: Option<&Type>,
        pg_type_hint: Option<Type>,
        inferenced_type: Option<&DataType>,
    ) -> PgWireResult<Type> {
        // The client-provided hint (Parse parameter type OIDs) wins: it is the
        // type the client actually encoded the parameter with. The
        // server-decided type is only a fallback for clients that send no
        // types (e.g. tokio-postgres); it carries the semantically-typed
        // overrides (oid-alias, pgvector) that the physical Arrow mapping
        // would otherwise lose.
        let hint = pg_type_hint.filter(|t| *t != Type::UNKNOWN);
        // An unspecified or varchar[] array a char(n) column types is read as
        // its bpchar[], its elements without their trailing spaces, as
        // PostgreSQL resolves bpchar = varchar as bpchar; a text[] stays text.
        if matches!(hint, None | Some(Type::VARCHAR_ARRAY))
            && inferenced_type.is_some_and(super::is_bpchar_list)
        {
            Ok(Type::BPCHAR_ARRAY)
        } else if let Some(ty) = hint {
            Ok(ty)
        } else if let Some(ty) = server_type
            && *ty != Type::UNKNOWN
        {
            Ok(ty.clone())
        } else if let Some(infer_type) = inferenced_type {
            into_pg_type(infer_type)
        } else {
            Ok(Type::UNKNOWN)
        }
    }

    let param_len = portal.parameter_len();
    let mut deserialized_params = Vec::with_capacity(param_len);
    for i in 0..param_len {
        let inferenced_type = inferenced_types.get(i).and_then(|v| v.to_owned());
        let server_type = server_types.get(i).and_then(|t| *t);
        let pg_type = get_pg_type(
            server_type,
            portal
                .statement
                .parameter_types
                .get(i)
                .and_then(|f| f.clone()),
            inferenced_type,
        )?;
        if let (postgres_types::Kind::Array(_), Some(Some(raw))) =
            (pg_type.kind(), portal.parameters.get(i))
            && portal.parameter_format.is_binary(i)
        {
            params::array_header(raw)?;
        }
        // A text-format value of a type the server's input reads.
        if let Some(value) = params::text_value(portal, i, &pg_type, inferenced_type)? {
            deserialized_params.push(value);
            continue;
        }
        // enumerate all supported parameter types and deserialize the
        // type to ScalarValue, with data coercion when server-inferred
        // types are available

        // pgvector `vector` parameters (binary or text form).
        #[cfg(feature = "pgvector")]
        if pg_type.oid() == crate::datatypes::PG_VECTOR_TYPE_OID {
            let value: Option<VectorParam> = portal.parameter(i, &pg_type)?;
            deserialized_params.push(vector_param_to_scalar(value, inferenced_type)?);
            continue;
        }

        match pg_type {
            Type::BOOL => {
                let value = portal.parameter::<bool>(i, &pg_type)?;
                deserialized_params.push(ScalarValue::Boolean(value));
            }
            Type::CHAR => {
                let value = portal.parameter::<i8>(i, &pg_type)?;
                deserialized_params.push(ScalarValue::Int8(value));
            }
            Type::INT2 => {
                let value = portal.parameter::<i16>(i, &pg_type)?;
                match inferenced_type {
                    Some(target) => {
                        deserialized_params
                            .push(coerce_int_value(value.map(|n| n as i64), target)?);
                    }
                    None => {
                        deserialized_params.push(ScalarValue::Int16(value));
                    }
                }
            }
            Type::INT4 => {
                let value = portal.parameter::<i32>(i, &pg_type)?;
                match inferenced_type {
                    Some(target) => {
                        deserialized_params
                            .push(coerce_int_value(value.map(|n| n as i64), target)?);
                    }
                    None => {
                        deserialized_params.push(ScalarValue::Int32(value));
                    }
                }
            }
            Type::INT8 => {
                let value = portal.parameter::<i64>(i, &pg_type)?;
                match inferenced_type {
                    Some(target) => {
                        deserialized_params.push(coerce_int_value(value, target)?);
                    }
                    None => {
                        deserialized_params.push(ScalarValue::Int64(value));
                    }
                }
            }
            Type::TEXT | Type::VARCHAR | Type::BPCHAR => {
                let value = params::text(portal, i, pg_type == Type::BPCHAR)?;
                match inferenced_type {
                    Some(DataType::LargeUtf8) => {
                        deserialized_params.push(ScalarValue::LargeUtf8(value));
                    }
                    _ => {
                        deserialized_params.push(ScalarValue::Utf8(value));
                    }
                }
            }
            Type::BYTEA => {
                let value = portal.parameter::<Vec<u8>>(i, &pg_type)?;
                deserialized_params.push(ScalarValue::Binary(value));
            }

            Type::FLOAT4 => {
                let value = portal.parameter::<f32>(i, &pg_type)?;
                match inferenced_type {
                    Some(target) => {
                        deserialized_params
                            .push(coerce_float_value(value.map(|n| n as f64), target)?);
                    }
                    None => {
                        deserialized_params.push(ScalarValue::Float32(value));
                    }
                }
            }
            Type::FLOAT8 => {
                let value = portal.parameter::<f64>(i, &pg_type)?;
                match inferenced_type {
                    Some(target) => {
                        deserialized_params.push(coerce_float_value(value, target)?);
                    }
                    None => {
                        deserialized_params.push(ScalarValue::Float64(value));
                    }
                }
            }
            Type::NUMERIC => {
                // Exactly, at its own precision and scale whatever the plan
                // inferred, so the plan's coercion compares or casts it as
                // PostgreSQL's numeric is: a rescale or an integer conversion
                // here would round or truncate it.
                let value = portal
                    .parameter::<crate::numeric::NumericParam>(i, &pg_type)
                    .map_err(numeric_range)?;
                deserialized_params.push(numeric_scalar(value, inferenced_type)?);
            }
            Type::TIMESTAMP | Type::TIMESTAMPTZ => {
                let value = portal
                    .parameter::<params::PgTimestamp>(i, &pg_type)
                    .map_err(params::coded)?;
                let zone = (pg_type == Type::TIMESTAMPTZ).then(param_zone);
                let at = ScalarValue::TimestampMicrosecond(value.map(|t| t.0), zone);
                deserialized_params.push(params::coerced(at, inferenced_type)?);
            }
            Type::DATE => {
                let value = portal
                    .parameter::<params::PgDate>(i, &pg_type)
                    .map_err(params::coded)?;
                deserialized_params.push(ScalarValue::Date32(value.map(|d| d.0)));
            }
            Type::TIME => {
                let value = portal
                    .parameter::<params::PgTime>(i, &pg_type)
                    .map_err(params::coded)?;
                deserialized_params.push(params::time_at(value.map(|t| t.0), inferenced_type)?);
            }
            Type::UUID => {
                let value = portal.parameter::<String>(i, &pg_type)?;
                // Store UUID as string for now
                deserialized_params.push(ScalarValue::Utf8(value));
            }
            Type::JSON | Type::JSONB => {
                // Its text, which the planner reads as json input (String
                // accepts neither type).
                let value = portal.parameter::<crate::jsonb::JsonbParam>(i, &pg_type)?;
                deserialized_params.push(ScalarValue::Utf8(value.map(|v| v.0)));
            }
            Type::INTERVAL => {
                let value = portal.parameter::<Interval>(i, &pg_type)?;
                let value = value.map(params::finite).transpose()?;
                match inferenced_type {
                    Some(target) => {
                        deserialized_params.push(coerce_interval_value(value, target)?);
                    }
                    None => {
                        let scalar_value = if let Some(i) = value {
                            ScalarValue::new_interval_mdn(
                                i.months,
                                i.days,
                                i.microseconds * 1_000i64,
                            )
                        } else {
                            ScalarValue::IntervalMonthDayNano(None)
                        };

                        deserialized_params.push(scalar_value);
                    }
                }
            }
            // Array types support
            Type::BOOL_ARRAY => {
                let value = portal.parameter::<Vec<Option<bool>>>(i, &pg_type)?;
                match value {
                    Some(values) => {
                        let scalar_values: Vec<ScalarValue> =
                            values.into_iter().map(ScalarValue::Boolean).collect();
                        deserialized_params.push(ScalarValue::List(
                            ScalarValue::new_list_nullable(&scalar_values, &DataType::Boolean),
                        ));
                    }
                    None => {
                        deserialized_params.push(ScalarValue::new_null_list(
                            DataType::Boolean,
                            true,
                            1,
                        ));
                    }
                }
            }
            Type::INT2_ARRAY => {
                let value = portal.parameter::<Vec<Option<i16>>>(i, &pg_type)?;
                match value {
                    Some(values) => {
                        let scalar_values: Vec<ScalarValue> =
                            values.into_iter().map(ScalarValue::Int16).collect();
                        deserialized_params.push(ScalarValue::List(
                            ScalarValue::new_list_nullable(&scalar_values, &DataType::Int16),
                        ));
                    }
                    None => {
                        deserialized_params.push(ScalarValue::new_null_list(
                            DataType::Int16,
                            true,
                            1,
                        ));
                    }
                }
            }
            Type::INT4_ARRAY => {
                let value = portal.parameter::<Vec<Option<i32>>>(i, &pg_type)?;
                match value {
                    Some(values) => {
                        let scalar_values: Vec<ScalarValue> =
                            values.into_iter().map(ScalarValue::Int32).collect();
                        deserialized_params.push(ScalarValue::List(
                            ScalarValue::new_list_nullable(&scalar_values, &DataType::Int32),
                        ));
                    }
                    None => {
                        deserialized_params.push(ScalarValue::new_null_list(
                            DataType::Int32,
                            true,
                            1,
                        ));
                    }
                }
            }
            // oid[] (asyncpg's `$1::oid[]`), its oids as the Int32 catalog
            // columns hold them; the plan's cast gives the list its oid item.
            Type::OID_ARRAY => {
                let value = portal.parameter::<Vec<Option<OidParam>>>(i, &pg_type)?;
                deserialized_params.push(match value {
                    Some(values) => {
                        let scalar_values: Vec<ScalarValue> = values
                            .into_iter()
                            .map(|v| ScalarValue::Int32(v.map(|v| v.0)))
                            .collect();
                        ScalarValue::List(ScalarValue::new_list_nullable(
                            &scalar_values,
                            &DataType::Int32,
                        ))
                    }
                    None => ScalarValue::new_null_list(DataType::Int32, true, 1),
                });
            }
            Type::INT8_ARRAY => {
                let value = portal.parameter::<Vec<Option<i64>>>(i, &pg_type)?;
                match value {
                    Some(values) => {
                        let scalar_values: Vec<ScalarValue> =
                            values.into_iter().map(ScalarValue::Int64).collect();
                        deserialized_params.push(ScalarValue::List(
                            ScalarValue::new_list_nullable(&scalar_values, &DataType::Int64),
                        ));
                    }
                    None => {
                        deserialized_params.push(ScalarValue::new_null_list(
                            DataType::Int64,
                            true,
                            1,
                        ));
                    }
                }
            }
            Type::FLOAT4_ARRAY => {
                let value = portal.parameter::<Vec<Option<f32>>>(i, &pg_type)?;
                match value {
                    Some(values) => {
                        let scalar_values: Vec<ScalarValue> =
                            values.into_iter().map(ScalarValue::Float32).collect();
                        deserialized_params.push(ScalarValue::List(
                            ScalarValue::new_list_nullable(&scalar_values, &DataType::Float32),
                        ));
                    }
                    None => {
                        deserialized_params.push(ScalarValue::new_null_list(
                            DataType::Float32,
                            true,
                            1,
                        ));
                    }
                }
            }
            Type::FLOAT8_ARRAY => {
                let value = portal.parameter::<Vec<Option<f64>>>(i, &pg_type)?;
                match value {
                    Some(values) => {
                        let scalar_values: Vec<ScalarValue> =
                            values.into_iter().map(ScalarValue::Float64).collect();
                        deserialized_params.push(ScalarValue::List(
                            ScalarValue::new_list_nullable(&scalar_values, &DataType::Float64),
                        ));
                    }
                    None => {
                        deserialized_params.push(ScalarValue::new_null_list(
                            DataType::Float64,
                            true,
                            1,
                        ));
                    }
                }
            }
            Type::TEXT_ARRAY | Type::VARCHAR_ARRAY | Type::BPCHAR_ARRAY => {
                let value = portal
                    .parameter::<Vec<Option<params::PgText>>>(i, &pg_type)
                    .map_err(params::coded)?;
                let text = |t: Option<params::PgText>| ScalarValue::Utf8(t.map(|t| t.0));
                let mut list = listed(value, text, DataType::Utf8);
                if pg_type == Type::BPCHAR_ARRAY {
                    list = params::bpchar_elements(list)?;
                }
                deserialized_params.push(params::coerced(list, inferenced_type)?);
            }
            Type::BYTEA_ARRAY => {
                let value = portal.parameter::<Vec<Option<Vec<u8>>>>(i, &pg_type)?;
                deserialized_params.push(listed(value, ScalarValue::Binary, DataType::Binary));
            }
            Type::INTERVAL_ARRAY => {
                let value = portal.parameter::<Vec<Option<Interval>>>(i, &pg_type)?;
                for v in value.iter().flatten().flatten() {
                    params::finite(*v)?;
                }
                match value {
                    Some(values) => {
                        let scalar_values: Vec<ScalarValue> = values
                            .into_iter()
                            .map(|i| {
                                if let Some(i) = i {
                                    ScalarValue::new_interval_mdn(
                                        i.months,
                                        i.days,
                                        i.microseconds * 1_000i64,
                                    )
                                } else {
                                    ScalarValue::IntervalMonthDayNano(None)
                                }
                            })
                            .collect();
                        deserialized_params.push(ScalarValue::List(
                            ScalarValue::new_list_nullable(
                                &scalar_values,
                                &DataType::Interval(IntervalUnit::MonthDayNano),
                            ),
                        ));
                    }
                    None => {
                        deserialized_params.push(ScalarValue::new_null_list(
                            DataType::Interval(IntervalUnit::MonthDayNano),
                            true,
                            1,
                        ));
                    }
                }
            }
            Type::NUMERIC_ARRAY => {
                let value = portal
                    .parameter::<Vec<Option<crate::numeric::NumericParam>>>(i, &pg_type)
                    .map_err(numeric_range)?;
                deserialized_params.push(numeric_list(value)?);
            }
            Type::DATE_ARRAY => {
                let value = portal
                    .parameter::<Vec<Option<params::PgDate>>>(i, &pg_type)
                    .map_err(params::coded)?;
                let days = |d: Option<params::PgDate>| ScalarValue::Date32(d.map(|d| d.0));
                deserialized_params.push(listed(value, days, DataType::Date32));
            }
            Type::TIMESTAMP_ARRAY | Type::TIMESTAMPTZ_ARRAY => {
                let value = portal
                    .parameter::<Vec<Option<params::PgTimestamp>>>(i, &pg_type)
                    .map_err(params::coded)?;
                let zone: Option<Arc<str>> = (pg_type == Type::TIMESTAMPTZ_ARRAY).then(param_zone);
                let micros = |t: Option<params::PgTimestamp>| {
                    ScalarValue::TimestampMicrosecond(t.map(|t| t.0), zone.clone())
                };
                let t = DataType::Timestamp(TimeUnit::Microsecond, zone.clone());
                deserialized_params.push(listed(value, micros, t));
            }
            Type::TIME_ARRAY => {
                let value = portal
                    .parameter::<Vec<Option<params::PgTime>>>(i, &pg_type)
                    .map_err(params::coded)?;
                let micros =
                    |t: Option<params::PgTime>| ScalarValue::Time64Microsecond(t.map(|t| t.0));
                let t = DataType::Time64(TimeUnit::Microsecond);
                deserialized_params.push(listed(value, micros, t));
            }
            // Advanced types
            Type::MONEY => {
                let value = portal.parameter::<i64>(i, &pg_type)?;
                // Store money as int64 (cents)
                deserialized_params.push(ScalarValue::Int64(value));
            }
            Type::INET => {
                let value = portal.parameter::<String>(i, &pg_type)?;
                // Store IP addresses as strings for now
                deserialized_params.push(ScalarValue::Utf8(value));
            }
            Type::MACADDR => {
                let value = portal.parameter::<String>(i, &pg_type)?;
                // Store MAC addresses as strings for now
                deserialized_params.push(ScalarValue::Utf8(value));
            }
            // PostgreSQL `oid` (unsigned 32-bit on the wire, but Postgres has no
            // unsigned integer types). DataFusion catalog oid columns are Int32,
            // so decode as i32 and coerce if the inferred type differs.
            Type::OID => {
                let value = portal.parameter::<OidParam>(i, &pg_type)?;
                match inferenced_type {
                    Some(target) if !matches!(target, DataType::Int32) => {
                        deserialized_params
                            .push(coerce_int_value(value.map(|v| v.0 as i64), target)?);
                    }
                    _ => {
                        deserialized_params.push(ScalarValue::Int32(value.map(|v| v.0)));
                    }
                }
            }
            // A type the client gave and nothing here reads, or no type at
            // all (a server types every parameter at Parse, so none reaches
            // here from one): its text as it is, a NULL in its place.
            _ => {
                deserialized_params.push(ScalarValue::Utf8(params::text(portal, i, false)?));
            }
        }
    }

    Ok(ParamValues::List(
        deserialized_params.into_iter().map(|p| p.into()).collect(),
    ))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::datatypes::DataType;
    use bytes::{Bytes, BytesMut};
    use chrono::{FixedOffset, NaiveDate, NaiveTime, TimeZone};
    use datafusion::{
        arrow::datatypes::{IntervalUnit, TimeUnit},
        common::ParamValues,
        scalar::ScalarValue,
    };
    use pg_interval::Interval;
    use pgwire::{
        api::{portal::Portal, stmt::StoredStatement},
        messages::{
            data::{FORMAT_CODE_BINARY, FORMAT_CODE_TEXT},
            extendedquery::Bind,
        },
    };
    use postgres_types::{ToSql, Type};
    use rust_decimal::Decimal;

    use crate::datatypes::df::deserialize_parameters;
    use crate::datatypes::params::{ParamInput, set_param_input};
    use datafusion::arrow::datatypes::Date32Type;
    use pgwire::error::PgWireError;

    fn encode_param<T: ToSql + Sync>(value: &T, pg_type: &Type) -> Bytes {
        let mut buf = BytesMut::new();
        value.to_sql(pg_type, &mut buf).unwrap();
        buf.freeze()
    }

    fn make_portal<T: ToSql + Sync>(value: &T, pg_type: Type) -> Portal<&'static str> {
        let data = encode_param(value, &pg_type);
        let bind = Bind::new(
            None,
            None,
            vec![FORMAT_CODE_BINARY],
            vec![Some(data)],
            vec![],
        );
        let stmt = StoredStatement::new("id".into(), "s", vec![Some(pg_type)]);
        Portal::try_new(&bind, Arc::new(stmt)).unwrap()
    }

    fn make_null_portal(pg_type: Type) -> Portal<&'static str> {
        let bind = Bind::new(None, None, vec![FORMAT_CODE_BINARY], vec![None], vec![]);
        let stmt = StoredStatement::new("id".into(), "s", vec![Some(pg_type)]);
        Portal::try_new(&bind, Arc::new(stmt)).unwrap()
    }

    fn get_scalar(result: ParamValues) -> ScalarValue {
        let ParamValues::List(list) = result else {
            panic!("expected list");
        };
        assert_eq!(list.len(), 1);
        list.into_iter().next().unwrap().value().clone()
    }

    fn get_result(portal: &Portal<&'static str>, inferred: Option<&DataType>) -> ScalarValue {
        let result = deserialize_parameters(portal, &[inferred]).unwrap();
        get_scalar(result)
    }

    fn text_portal(text: &str, pg_type: Type) -> Portal<&'static str> {
        let data = Bytes::copy_from_slice(text.as_bytes());
        let bind = Bind::new(None, None, vec![FORMAT_CODE_TEXT], vec![Some(data)], vec![]);
        let stmt = StoredStatement::new("id".into(), "s", vec![Some(pg_type)]);
        Portal::try_new(&bind, Arc::new(stmt)).unwrap()
    }

    fn list(values: &[ScalarValue], t: DataType) -> ScalarValue {
        ScalarValue::List(ScalarValue::new_list_nullable(values, &t))
    }

    /// A stand-in for the server's text input of parameters, which the fork
    /// does not have: a value by arrow's cast of its text, an array's elements
    /// split at commas (`NULL` a NULL, quotes dropped).
    fn with_stub_input() {
        fn elements(text: &str) -> pgwire::error::PgWireResult<Vec<Option<String>>> {
            let inner = text.trim_start_matches('{').trim_end_matches('}');
            let element = |e: &str| (e != "NULL").then(|| e.trim_matches('"').to_owned());
            Ok(inner
                .split(',')
                .filter(|e| !e.is_empty())
                .map(element)
                .collect())
        }
        fn value(text: &str, target: &DataType) -> pgwire::error::PgWireResult<ScalarValue> {
            let cast = |text: Option<String>, t: &DataType| {
                ScalarValue::Utf8(text)
                    .cast_to(t)
                    .map_err(|e| PgWireError::ApiError(Box::new(e)))
            };
            match target {
                DataType::List(f) => {
                    let items = elements(text)?.into_iter();
                    let scalars = items
                        .map(|e| cast(e, f.data_type()))
                        .collect::<Result<Vec<_>, _>>()?;
                    Ok(list(&scalars, f.data_type().clone()))
                }
                t => cast(Some(text.to_owned()), t),
            }
        }
        set_param_input(ParamInput { value, elements });
    }

    fn portal_of(
        values: Vec<Option<Bytes>>,
        formats: Vec<i16>,
        types: Vec<Option<Type>>,
    ) -> Portal<&'static str> {
        let bind = Bind::new(None, None, formats, values, vec![]);
        let stmt = StoredStatement::new("id".into(), "s", types);
        Portal::try_new(&bind, Arc::new(stmt)).unwrap()
    }

    fn code(portal: &Portal<&'static str>, inferred: Option<&DataType>) -> String {
        match deserialize_parameters(portal, &[inferred]) {
            Err(PgWireError::UserError(e)) => e.code,
            other => panic!("expected an error with a SQLSTATE, got {other:?}"),
        }
    }

    fn binary(raw: &[u8], pg_type: Type) -> Portal<&'static str> {
        let raw = Some(Bytes::copy_from_slice(raw));
        portal_of(vec![raw], vec![FORMAT_CODE_BINARY], vec![Some(pg_type)])
    }

    /// An array_send header and its elements' (length, bytes).
    fn array_bytes(header: [i32; 5], elements: &[&[u8]]) -> Vec<u8> {
        let mut out: Vec<u8> = header.iter().flat_map(|w| w.to_be_bytes()).collect();
        for e in elements {
            out.extend_from_slice(&(e.len() as i32).to_be_bytes());
            out.extend_from_slice(e);
        }
        out
    }

    /// Why: a binary value that would be misread must fail with its SQLSTATE,
    /// not be stored: text of invalid UTF-8 (22021), a time past
    /// 23:59:59.999999, a date or a timestamp outside what the wire prints (a
    /// BC one, past 262143) or one of PostgreSQL's infinity sentinels, and an
    /// interval holding PostgreSQL 17's infinity (22008, where postgres-types
    /// wrapped 24:00:00 to midnight, a BC date printed as another, and an
    /// infinite interval was computed as a finite one), and an array header
    /// whose lower bound a list can't keep (0A000, where `$1[1]` read another
    /// element); an empty array with any lower bound is `{}`, as array_recv
    /// returns it.
    #[test]
    fn binary_values_postgresql_refuses_fail_with_its_sqlstate() {
        assert_eq!(code(&binary(&[0x61, 0xff], Type::VARCHAR), None), "22021");

        let day_end = 86_400_000_000i64.to_be_bytes();
        assert_eq!(code(&binary(&day_end, Type::TIME), None), "22008");
        assert_eq!(
            code(&binary(&(-1i64).to_be_bytes(), Type::TIME), None),
            "22008"
        );
        // 262144-01-01, a day past the last the wire sends, as days since 2000.
        let past = (95_026_602i32 - 10_957).to_be_bytes();
        // 0000-12-31 (1 BC), a day before the first the wire prints.
        let bc = (-719_163i32 - 10_957).to_be_bytes();
        for raw in [past, bc, i32::MAX.to_be_bytes(), i32::MIN.to_be_bytes()] {
            assert_eq!(code(&binary(&raw, Type::DATE), None), "22008");
        }
        for raw in [i64::MAX.to_be_bytes(), i64::MIN.to_be_bytes()] {
            assert_eq!(code(&binary(&raw, Type::TIMESTAMP), None), "22008");
            assert_eq!(code(&binary(&raw, Type::TIMESTAMPTZ), None), "22008");
        }
        let infinite = array_bytes([1, 0, 1082, 1, 1], &[i32::MAX.to_be_bytes().as_slice()]);
        assert_eq!(code(&binary(&infinite, Type::DATE_ARRAY), None), "22008");
        for end in [
            Interval::new(i32::MAX, i32::MAX, i64::MAX),
            Interval::new(i32::MIN, i32::MIN, i64::MIN),
            // 3,000,000 hours: finite, past what nanoseconds hold.
            Interval::new(0, 0, 3_000_000 * 3_600_000_000),
        ] {
            assert_eq!(code(&make_portal(&end, Type::INTERVAL), None), "22008");
        }

        let seven = 7i64.to_be_bytes();
        let bound = array_bytes([1, 0, 20, 1, 0], &[seven.as_slice()]);
        assert_eq!(code(&binary(&bound, Type::INT8_ARRAY), None), "0A000");
        let empty = array_bytes([1, 0, 20, 0, 0], &[]);
        let portal = binary(&empty, Type::INT8_ARRAY);
        assert_eq!(get_result(&portal, None), list(&[], DataType::Int64));
        let fine = array_bytes([1, 1, 20, 1, 1], &[seven.as_slice()]);
        let int8 = [ScalarValue::Int64(Some(7))];
        let portal = binary(&fine, Type::INT8_ARRAY);
        assert_eq!(get_result(&portal, None), list(&int8, DataType::Int64));
    }

    /// Why: a parameter no type reaches (a client's unspecified one with no
    /// server type, or one of a type nothing reads) binds as its text: a NULL
    /// keeps its place, so the next parameter is not bound in it, and `{a,b}`
    /// stays one text, never split into a list.
    #[test]
    fn an_untyped_parameter_is_its_text() {
        let values = vec![None, Some(Bytes::from_static(b"{a,b}"))];
        let types = vec![None, Some(Type::UNKNOWN)];
        let portal = portal_of(values, vec![FORMAT_CODE_TEXT], types);
        let ParamValues::List(bound) = deserialize_parameters(&portal, &[None, None]).unwrap()
        else {
            panic!("expected a list");
        };
        let bound: Vec<ScalarValue> = bound.into_iter().map(|v| v.value().clone()).collect();
        let want = vec![
            ScalarValue::Utf8(None),
            ScalarValue::Utf8(Some("{a,b}".to_owned())),
        ];
        assert_eq!(bound, want);
    }

    /// Why: a text-format value is read by the server's input, given the
    /// type's natural Arrow type, and then takes the plan's type as a binary
    /// one does (an int2 compared with a bigint column binds as a bigint, an
    /// interval at the plan's unit, 22015 past it); a text keeps its bytes,
    /// `''` too, and a declared bpchar drops its trailing spaces, as bpchar's
    /// assignment and comparison read it.
    #[test]
    fn text_values_take_the_servers_input_and_the_plans_type() {
        with_stub_input();
        let portal = text_portal("7", Type::INT2);
        assert_eq!(
            get_result(&portal, Some(&DataType::Int64)),
            ScalarValue::Int64(Some(7))
        );
        let portal = text_portal("01:00:00", Type::TIME);
        assert_eq!(
            get_result(&portal, None),
            ScalarValue::Time64Nanosecond(Some(3_600_000_000_000))
        );
        // A day-time interval past its milliseconds' 24.8 days of time fails, never wraps.
        let portal = make_portal(&Interval::new(0, 0, 30 * 86_400_000_000), Type::INTERVAL);
        assert_eq!(
            code(&portal, Some(&DataType::Interval(IntervalUnit::DayTime))),
            "22015"
        );
        // An interval in a form pgwire's reader refuses, at the plan's unit.
        let portal = text_portal("1 week", Type::INTERVAL);
        let day_time = DataType::Interval(IntervalUnit::DayTime);
        assert_eq!(
            get_result(&portal, Some(&day_time)),
            ScalarValue::new_interval_dt(7, 0)
        );
        let portal = text_portal("a''b  ", Type::BPCHAR);
        assert_eq!(
            get_result(&portal, None),
            ScalarValue::Utf8(Some("a''b".to_owned()))
        );
        let portal = text_portal("a''b  ", Type::TEXT);
        assert_eq!(
            get_result(&portal, None),
            ScalarValue::Utf8(Some("a''b  ".to_owned()))
        );
    }

    /// Why: psycopg and node-pg send an array unspecified; against a char(n)
    /// column (`code = ANY ($1)`, typed a bpchar-tagged list) it is that
    /// column's bpchar[], as in PostgreSQL, so `{"a  "}` matches `a`, in text
    /// and binary, as a declared varchar[] or bpchar[] does; a declared text[]
    /// keeps its spaces (bpchar = text is text).
    #[test]
    fn unspecified_bpchar_array_drops_trailing_spaces() {
        with_stub_input();
        let tag = [(
            crate::datatypes::PG_TYPE_KEY.to_owned(),
            "bpchar".to_owned(),
        )];
        let element = datafusion::arrow::datatypes::Field::new_list_field(DataType::Utf8, true);
        let bpchar = DataType::List(Arc::new(element.with_metadata(tag)));
        let texts = |v: ScalarValue| {
            let ScalarValue::List(l) = v else {
                panic!("expected a list, got {v:?}");
            };
            let values = l
                .values()
                .as_any()
                .downcast_ref::<datafusion::arrow::array::StringArray>();
            values
                .unwrap()
                .iter()
                .map(|t| t.map(str::to_owned))
                .collect::<Vec<_>>()
        };
        let a = vec![Some("a".to_owned()), None];
        let raw = Some(Bytes::copy_from_slice(b"{\"a  \",NULL}"));
        let portal = portal_of(vec![raw.clone()], vec![FORMAT_CODE_TEXT], vec![None]);
        assert_eq!(texts(get_result(&portal, Some(&bpchar))), a);
        let data = encode_param(&vec![Some("a  "), None], &Type::TEXT_ARRAY);
        let portal = portal_of(vec![Some(data)], vec![FORMAT_CODE_BINARY], vec![None]);
        assert_eq!(texts(get_result(&portal, Some(&bpchar))), a);
        let types = |t: Type| vec![Some(t)];
        for t in [Type::VARCHAR_ARRAY, Type::BPCHAR_ARRAY] {
            let portal = portal_of(vec![raw.clone()], vec![FORMAT_CODE_TEXT], types(t.clone()));
            assert_eq!(texts(get_result(&portal, Some(&bpchar))), a);
            let data = encode_param(&vec![Some("a  "), None], &t);
            let portal = portal_of(vec![Some(data)], vec![FORMAT_CODE_BINARY], types(t));
            assert_eq!(texts(get_result(&portal, Some(&bpchar))), a);
        }
        let portal = portal_of(vec![raw], vec![FORMAT_CODE_TEXT], types(Type::TEXT_ARRAY));
        let kept = vec![Some("a  ".to_owned()), None];
        assert_eq!(texts(get_result(&portal, Some(&bpchar))), kept);
    }

    /// Why: a client binds a list for `= ANY ($1)` (pgJDBC's setArray,
    /// Npgsql's and psycopg's lists), in binary or text; NULL elements, an
    /// empty array and a NULL one arrive as such, and a numeric[] exactly, at
    /// its widest scale (no element rounded).
    #[test]
    fn bound_arrays_keep_their_elements() {
        with_stub_input();
        let int8 = [ScalarValue::Int64(Some(7)), ScalarValue::Int64(None)];
        let portal = make_portal(&vec![Some(7i64), None], Type::INT8_ARRAY);
        assert_eq!(get_result(&portal, None), list(&int8, DataType::Int64));
        let portal = text_portal("{7,NULL}", Type::INT8_ARRAY);
        assert_eq!(get_result(&portal, None), list(&int8, DataType::Int64));
        let portal = make_portal(&Vec::<i64>::new(), Type::INT8_ARRAY);
        assert_eq!(get_result(&portal, None), list(&[], DataType::Int64));
        let portal = make_null_portal(Type::INT8_ARRAY);
        let null = ScalarValue::new_null_list(DataType::Int64, true, 1);
        assert_eq!(get_result(&portal, None), null);

        let text = [
            ScalarValue::Utf8(Some("a b".to_owned())),
            ScalarValue::Utf8(None),
        ];
        let portal = make_portal(&vec![Some("a b"), None], Type::TEXT_ARRAY);
        assert_eq!(get_result(&portal, None), list(&text, DataType::Utf8));
        let portal = text_portal("{\"a b\",NULL}", Type::TEXT_ARRAY);
        assert_eq!(get_result(&portal, None), list(&text, DataType::Utf8));

        let numeric = [
            ScalarValue::Decimal128(Some(15), 38, 1),
            ScalarValue::Decimal128(Some(-200), 38, 1),
            ScalarValue::Decimal128(None, 38, 1),
        ];
        let want = list(&numeric, DataType::Decimal128(38, 1));
        let declared = DataType::new_list(DataType::Decimal128(38, 0), true);
        let portal = text_portal("{1.5,-20,NULL}", Type::NUMERIC_ARRAY);
        assert_eq!(get_result(&portal, Some(&declared)), want);
        let values = vec![Some(Decimal::new(15, 1)), Some(Decimal::new(-20, 0)), None];
        let portal = make_portal(&values, Type::NUMERIC_ARRAY);
        assert_eq!(get_result(&portal, Some(&declared)), want);

        let day = NaiveDate::from_ymd_opt(2026, 12, 17).unwrap();
        let days = [
            ScalarValue::Date32(Some(Date32Type::from_naive_date(day))),
            ScalarValue::Date32(None),
        ];
        let portal = make_portal(&vec![Some(day), None], Type::DATE_ARRAY);
        assert_eq!(get_result(&portal, None), list(&days, DataType::Date32));
        let portal = text_portal("{2026-12-17,NULL}", Type::DATE_ARRAY);
        assert_eq!(get_result(&portal, None), list(&days, DataType::Date32));

        let at = day.and_hms_micro_opt(10, 0, 0, 5).unwrap();
        let micros = ScalarValue::TimestampMicrosecond(Some(at.and_utc().timestamp_micros()), None);
        let t = DataType::Timestamp(TimeUnit::Microsecond, None);
        let portal = make_portal(&vec![Some(at)], Type::TIMESTAMP_ARRAY);
        assert_eq!(
            get_result(&portal, None),
            list(&[micros.clone()], t.clone())
        );
        let portal = text_portal("{\"2026-12-17 10:00:00.000005\"}", Type::TIMESTAMP_ARRAY);
        assert_eq!(get_result(&portal, None), list(&[micros], t));
    }

    /// Why: one Bind of an array header claiming 2^31 - 1 elements (24 bytes
    /// with its length word) fails with 22P03 before anything is sized by the count (it would reserve
    /// tens of GiB and abort the node), for every array type decoded.
    #[test]
    fn an_array_header_past_its_message_fails_with_22p03() {
        for pg_type in [
            Type::INT8_ARRAY,
            Type::INT4_ARRAY,
            Type::FLOAT8_ARRAY,
            Type::BOOL_ARRAY,
            Type::TEXT_ARRAY,
            Type::NUMERIC_ARRAY,
            Type::DATE_ARRAY,
            Type::TIMESTAMP_ARRAY,
        ] {
            let postgres_types::Kind::Array(member) = pg_type.kind() else {
                panic!("{pg_type} is an array");
            };
            let mut header = BytesMut::new();
            for word in [1i32, 0, member.oid() as i32, i32::MAX, 1] {
                header.extend_from_slice(&word.to_be_bytes());
            }
            let bind = Bind::new(
                None,
                None,
                vec![FORMAT_CODE_BINARY],
                vec![Some(header.freeze())],
                vec![],
            );
            let stmt = StoredStatement::new("id".into(), "s", vec![Some(pg_type.clone())]);
            let portal = Portal::try_new(&bind, Arc::new(stmt)).unwrap();
            let Err(PgWireError::UserError(e)) = deserialize_parameters(&portal, &[None]) else {
                panic!("{pg_type}: expected 22P03");
            };
            assert_eq!(e.code, "22P03", "{pg_type}");
        }
        let portal = make_portal(&vec![Some(7i64)], Type::INT8_ARRAY);
        let int8 = [ScalarValue::Int64(Some(7))];
        assert_eq!(get_result(&portal, None), list(&int8, DataType::Int64));
    }

    /// Why: a declared array parameter is typed as a list of its element's
    /// declared type, so `id = ANY ($1)` binds, timestamptz[], time[], bytea[]
    /// and bpchar[] too (they were untyped: a binary misread, or 22023).
    #[test]
    fn declared_arrays_are_lists() {
        use crate::datatypes::declared_param_type;
        let list = |t| Some(DataType::new_list(t, true));
        assert_eq!(
            declared_param_type(&Type::INT8_ARRAY),
            list(DataType::Int64)
        );
        assert_eq!(
            declared_param_type(&Type::VARCHAR_ARRAY),
            list(DataType::Utf8)
        );
        assert_eq!(
            declared_param_type(&Type::NUMERIC_ARRAY),
            list(DataType::Decimal128(38, 0))
        );
        let zoned = DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()));
        assert_eq!(declared_param_type(&Type::TIMESTAMPTZ_ARRAY), list(zoned));
        assert_eq!(
            declared_param_type(&Type::TIME_ARRAY),
            list(DataType::Time64(TimeUnit::Microsecond))
        );
        assert_eq!(
            declared_param_type(&Type::BYTEA_ARRAY),
            list(DataType::Binary)
        );
        assert_eq!(
            declared_param_type(&Type::BPCHAR_ARRAY),
            list(DataType::Utf8)
        );
    }

    // -- Basic types --

    #[test]
    fn test_bool() {
        let portal = make_portal(&true, Type::BOOL);
        assert_eq!(get_result(&portal, None), ScalarValue::Boolean(Some(true)));

        let portal = make_null_portal(Type::BOOL);
        assert_eq!(get_result(&portal, None), ScalarValue::Boolean(None));
    }

    #[test]
    fn test_char() {
        let portal = make_portal(&42i8, Type::CHAR);
        assert_eq!(get_result(&portal, None), ScalarValue::Int8(Some(42)));
    }

    #[test]
    fn test_text_varchar() {
        for pg_type in [Type::TEXT, Type::VARCHAR] {
            let portal = make_portal(&"hello".to_string(), pg_type.clone());
            assert_eq!(
                get_result(&portal, None),
                ScalarValue::Utf8(Some("hello".to_string()))
            );
        }
    }

    #[test]
    fn test_text_large_utf8() {
        let portal = make_portal(&"hello".to_string(), Type::TEXT);
        assert_eq!(
            get_result(&portal, Some(&DataType::LargeUtf8)),
            ScalarValue::LargeUtf8(Some("hello".to_string()))
        );
    }

    #[test]
    fn test_bytea() {
        let portal = make_portal(&vec![1u8, 2, 3], Type::BYTEA);
        assert_eq!(
            get_result(&portal, None),
            ScalarValue::Binary(Some(vec![1, 2, 3]))
        );
    }

    // -- INT2 coercion --

    #[test]
    fn test_int2_direct() {
        let portal = make_portal(&42i16, Type::INT2);
        assert_eq!(get_result(&portal, None), ScalarValue::Int16(Some(42)));
    }

    #[test]
    fn test_int2_coerce_to_int32() {
        let portal = make_portal(&100i16, Type::INT2);
        assert_eq!(
            get_result(&portal, Some(&DataType::Int32)),
            ScalarValue::Int32(Some(100))
        );
    }

    #[test]
    fn test_int2_coerce_to_int64() {
        let portal = make_portal(&100i16, Type::INT2);
        assert_eq!(
            get_result(&portal, Some(&DataType::Int64)),
            ScalarValue::Int64(Some(100))
        );
    }

    #[test]
    fn test_int2_coerce_to_float64() {
        let portal = make_portal(&100i16, Type::INT2);
        assert_eq!(
            get_result(&portal, Some(&DataType::Float64)),
            ScalarValue::Float64(Some(100.0))
        );
    }

    #[test]
    fn test_int2_coerce_to_uint32() {
        let portal = make_portal(&100i16, Type::INT2);
        assert_eq!(
            get_result(&portal, Some(&DataType::UInt32)),
            ScalarValue::UInt32(Some(100))
        );
    }

    #[test]
    fn test_int2_null_coercion() {
        let portal = make_null_portal(Type::INT2);
        assert_eq!(
            get_result(&portal, Some(&DataType::Int64)),
            ScalarValue::Int64(None)
        );
    }

    // -- INT4 coercion --

    #[test]
    fn test_int4_coerce_to_int8() {
        let portal = make_portal(&42i32, Type::INT4);
        assert_eq!(
            get_result(&portal, Some(&DataType::Int8)),
            ScalarValue::Int8(Some(42))
        );
    }

    #[test]
    fn test_int4_coerce_to_int64() {
        let portal = make_portal(&100i32, Type::INT4);
        assert_eq!(
            get_result(&portal, Some(&DataType::Int64)),
            ScalarValue::Int64(Some(100))
        );
    }

    #[test]
    fn test_int4_coerce_to_uint64() {
        let portal = make_portal(&100i32, Type::INT4);
        assert_eq!(
            get_result(&portal, Some(&DataType::UInt64)),
            ScalarValue::UInt64(Some(100))
        );
    }

    #[test]
    fn test_int4_coerce_out_of_range() {
        let portal = make_portal(&300i32, Type::INT4);
        assert!(deserialize_parameters(&portal, &[Some(&DataType::Int8)]).is_err());
    }

    #[test]
    fn test_int4_coerce_negative_to_unsigned() {
        let portal = make_portal(&(-1i32), Type::INT4);
        assert!(deserialize_parameters(&portal, &[Some(&DataType::UInt64)]).is_err());
    }

    // -- INT8 coercion --

    #[test]
    fn test_int8_direct() {
        let portal = make_portal(&42i64, Type::INT8);
        assert_eq!(get_result(&portal, None), ScalarValue::Int64(Some(42)));
    }

    #[test]
    fn test_int8_coerce_to_int16() {
        let portal = make_portal(&100i64, Type::INT8);
        assert_eq!(
            get_result(&portal, Some(&DataType::Int16)),
            ScalarValue::Int16(Some(100))
        );
    }

    #[test]
    fn test_int8_coerce_to_uint32() {
        let portal = make_portal(&100i64, Type::INT8);
        assert_eq!(
            get_result(&portal, Some(&DataType::UInt32)),
            ScalarValue::UInt32(Some(100))
        );
    }

    #[test]
    fn test_int8_coerce_out_of_range() {
        let portal = make_portal(&100000i64, Type::INT8);
        assert!(deserialize_parameters(&portal, &[Some(&DataType::Int8)]).is_err());
    }

    // -- FLOAT4 coercion --

    #[test]
    fn test_float4_direct() {
        let portal = make_portal(&3.14f32, Type::FLOAT4);
        assert_eq!(
            get_result(&portal, None),
            ScalarValue::Float32(Some(3.14f32))
        );
    }

    #[test]
    fn test_float4_coerce_to_float64() {
        let portal = make_portal(&3.14f32, Type::FLOAT4);
        assert_eq!(
            get_result(&portal, Some(&DataType::Float64)),
            ScalarValue::Float64(Some(3.14f32 as f64))
        );
    }

    #[test]
    fn test_float4_coerce_to_int32() {
        let portal = make_portal(&42.0f32, Type::FLOAT4);
        assert_eq!(
            get_result(&portal, Some(&DataType::Int32)),
            ScalarValue::Int32(Some(42))
        );
    }

    // -- FLOAT8 coercion --

    #[test]
    fn test_float8_direct() {
        let portal = make_portal(&3.14f64, Type::FLOAT8);
        assert_eq!(get_result(&portal, None), ScalarValue::Float64(Some(3.14)));
    }

    #[test]
    fn test_float8_coerce_to_float32() {
        let portal = make_portal(&3.14f64, Type::FLOAT8);
        assert_eq!(
            get_result(&portal, Some(&DataType::Float32)),
            ScalarValue::Float32(Some(3.14f64 as f32))
        );
    }

    #[test]
    fn test_float8_coerce_to_int64() {
        let portal = make_portal(&42.0f64, Type::FLOAT8);
        assert_eq!(
            get_result(&portal, Some(&DataType::Int64)),
            ScalarValue::Int64(Some(42))
        );
    }

    #[test]
    fn test_float8_coerce_fractional_to_int_error() {
        let portal = make_portal(&3.14f64, Type::FLOAT8);
        assert!(deserialize_parameters(&portal, &[Some(&DataType::Int64)]).is_err());
    }

    // -- NUMERIC coercion --

    #[test]
    fn test_numeric_direct() {
        let portal = make_portal(&Decimal::new(123, 1), Type::NUMERIC);
        let result = get_result(&portal, None);
        match result {
            ScalarValue::Decimal128(Some(v), p, s) => {
                assert_eq!(v, 123);
                assert_eq!(s, 1);
                assert!(p > 0);
            }
            other => panic!("expected Decimal128, got {other:?}"),
        }
    }

    /// A bound numeric keeps its own precision and scale whatever the plan
    /// inferred: the plan's coercion converts it, as PostgreSQL's does.
    #[test]
    fn test_numeric_keeps_its_own_type() {
        let portal = make_portal(&Decimal::new(123, 1), Type::NUMERIC);
        for inferred in [
            DataType::Decimal128(10, 3),
            DataType::Decimal128(38, 0),
            DataType::Int64,
            DataType::UInt64,
            DataType::Float64,
        ] {
            assert_eq!(
                get_result(&portal, Some(&inferred)),
                ScalarValue::Decimal128(Some(123), 3, 1)
            );
        }
        let portal = make_portal(&Decimal::new(-5, 2), Type::NUMERIC);
        assert_eq!(
            get_result(&portal, Some(&DataType::Int32)),
            ScalarValue::Decimal128(Some(-5), 2, 2)
        );
    }

    #[test]
    fn test_numeric_null() {
        let portal = make_null_portal(Type::NUMERIC);
        assert_eq!(
            get_result(&portal, Some(&DataType::Decimal128(10, 2))),
            ScalarValue::Decimal128(None, 10, 2)
        );
    }

    // -- TIMESTAMP coercion --

    #[test]
    fn test_timestamp_direct() {
        let ts = chrono::DateTime::from_timestamp(1700000000, 0)
            .unwrap()
            .naive_utc();
        let portal = make_portal(&ts, Type::TIMESTAMP);
        assert_eq!(
            get_result(&portal, None),
            ScalarValue::TimestampMicrosecond(Some(ts.and_utc().timestamp_micros()), None)
        );
    }

    #[test]
    fn test_timestamp_coerce_to_seconds() {
        let ts = chrono::DateTime::from_timestamp(1700000000, 0)
            .unwrap()
            .naive_utc();
        let portal = make_portal(&ts, Type::TIMESTAMP);
        assert_eq!(
            get_result(&portal, Some(&DataType::Timestamp(TimeUnit::Second, None))),
            ScalarValue::TimestampSecond(Some(1700000000), None)
        );
    }

    #[test]
    fn test_timestamp_coerce_to_milliseconds() {
        let ts = chrono::DateTime::from_timestamp(1700000000, 0)
            .unwrap()
            .naive_utc();
        let portal = make_portal(&ts, Type::TIMESTAMP);
        assert_eq!(
            get_result(
                &portal,
                Some(&DataType::Timestamp(TimeUnit::Millisecond, None))
            ),
            ScalarValue::TimestampMillisecond(Some(1700000000000), None)
        );
    }

    #[test]
    fn test_timestamp_coerce_to_nanoseconds() {
        let ts = chrono::DateTime::from_timestamp(1700000000, 0)
            .unwrap()
            .naive_utc();
        let portal = make_portal(&ts, Type::TIMESTAMP);
        assert_eq!(
            get_result(
                &portal,
                Some(&DataType::Timestamp(TimeUnit::Nanosecond, None))
            ),
            ScalarValue::TimestampNanosecond(
                Some(ts.and_utc().timestamp_nanos_opt().unwrap()),
                None
            )
        );
    }

    // -- TIMESTAMPTZ coercion --

    /// Why: a timestamptz the plan leaves untyped binds as a UTC instant, a
    /// timestamptz, not a timestamp (Describe and the rows said timestamp).
    #[test]
    fn test_timestamptz_direct() {
        let ts = FixedOffset::east_opt(3600).unwrap().from_utc_datetime(
            &chrono::DateTime::from_timestamp(1700000000, 0)
                .unwrap()
                .naive_utc(),
        );
        let portal = make_portal(&ts, Type::TIMESTAMPTZ);
        assert_eq!(
            get_result(&portal, None),
            ScalarValue::TimestampMicrosecond(Some(ts.timestamp_micros()), Some("UTC".into()))
        );
    }

    #[test]
    fn test_timestamptz_coerce_to_seconds() {
        let ts = FixedOffset::east_opt(3600).unwrap().from_utc_datetime(
            &chrono::DateTime::from_timestamp(1700000000, 0)
                .unwrap()
                .naive_utc(),
        );
        let portal = make_portal(&ts, Type::TIMESTAMPTZ);
        assert_eq!(
            get_result(&portal, Some(&DataType::Timestamp(TimeUnit::Second, None))),
            ScalarValue::TimestampSecond(Some(1700000000), None)
        );
    }

    #[test]
    fn test_timestamptz_coerce_to_nanoseconds() {
        let ts = FixedOffset::east_opt(3600).unwrap().from_utc_datetime(
            &chrono::DateTime::from_timestamp(1700000000, 0)
                .unwrap()
                .naive_utc(),
        );
        let portal = make_portal(&ts, Type::TIMESTAMPTZ);
        assert_eq!(
            get_result(
                &portal,
                Some(&DataType::Timestamp(TimeUnit::Nanosecond, None))
            ),
            ScalarValue::TimestampNanosecond(Some(ts.timestamp_nanos_opt().unwrap()), None)
        );
    }

    // -- DATE --

    #[test]
    fn test_date() {
        let date = NaiveDate::from_ymd_opt(2024, 1, 15).unwrap();
        let portal = make_portal(&date, Type::DATE);
        assert_eq!(
            get_result(&portal, None),
            ScalarValue::Date32(Some(
                datafusion::arrow::datatypes::Date32Type::from_naive_date(date)
            ))
        );
    }

    // -- TIME with all unit coercions --

    #[test]
    fn test_deserialise_time_params() {
        let portal = make_portal(
            &NaiveTime::from_num_seconds_from_midnight_opt(1, 0).unwrap(),
            Type::TIME,
        );

        for (arrow_type, expected) in [
            (
                DataType::Time32(TimeUnit::Second),
                ScalarValue::Time32Second(Some(1)),
            ),
            (
                DataType::Time32(TimeUnit::Millisecond),
                ScalarValue::Time32Millisecond(Some(1000)),
            ),
            (
                DataType::Time64(TimeUnit::Microsecond),
                ScalarValue::Time64Microsecond(Some(1000000)),
            ),
            (
                DataType::Time64(TimeUnit::Nanosecond),
                ScalarValue::Time64Nanosecond(Some(1000000000)),
            ),
        ] {
            assert_eq!(get_result(&portal, Some(&arrow_type)), expected);
        }
    }

    #[test]
    fn test_time_default_nanosecond() {
        let time = NaiveTime::from_num_seconds_from_midnight_opt(1, 0).unwrap();
        let portal = make_portal(&time, Type::TIME);
        // No inferred type: should default to Time64Nanosecond
        assert_eq!(
            get_result(&portal, None),
            ScalarValue::Time64Nanosecond(Some(1_000_000_000))
        );
    }

    // -- INTERVAL coercion --

    #[test]
    fn test_interval_direct() {
        let interval = Interval::new(1, 2, 3_000_000);
        let portal = make_portal(&interval, Type::INTERVAL);
        assert_eq!(
            get_result(&portal, None),
            ScalarValue::new_interval_mdn(1, 2, 3_000_000_000i64)
        );
    }

    #[test]
    fn test_interval_coerce_to_month_day_nano() {
        let interval = Interval::new(1, 2, 3_000_000);
        let portal = make_portal(&interval, Type::INTERVAL);
        assert_eq!(
            get_result(
                &portal,
                Some(&DataType::Interval(IntervalUnit::MonthDayNano))
            ),
            ScalarValue::new_interval_mdn(1, 2, 3_000_000_000i64)
        );
    }

    #[test]
    fn test_interval_coerce_to_year_month() {
        let interval = Interval::new(3, 0, 0);
        let portal = make_portal(&interval, Type::INTERVAL);
        assert_eq!(
            get_result(&portal, Some(&DataType::Interval(IntervalUnit::YearMonth))),
            ScalarValue::IntervalYearMonth(Some(3))
        );
    }

    #[test]
    fn test_interval_coerce_to_year_month_with_days_error() {
        let interval = Interval::new(3, 1, 0);
        let portal = make_portal(&interval, Type::INTERVAL);
        assert!(
            deserialize_parameters(
                &portal,
                &[Some(&DataType::Interval(IntervalUnit::YearMonth))]
            )
            .is_err()
        );
    }

    #[test]
    fn test_interval_coerce_to_day_time() {
        let interval = Interval::new(0, 5, 3_000_000);
        let portal = make_portal(&interval, Type::INTERVAL);
        assert_eq!(
            get_result(&portal, Some(&DataType::Interval(IntervalUnit::DayTime))),
            ScalarValue::new_interval_dt(5, 3000)
        );
    }

    #[test]
    fn test_interval_coerce_to_day_time_with_months_error() {
        let interval = Interval::new(1, 5, 3_000_000);
        let portal = make_portal(&interval, Type::INTERVAL);
        assert!(
            deserialize_parameters(&portal, &[Some(&DataType::Interval(IntervalUnit::DayTime))])
                .is_err()
        );
    }

    #[test]
    fn test_interval_coerce_to_day_time_sub_millis_error() {
        let interval = Interval::new(0, 5, 500);
        let portal = make_portal(&interval, Type::INTERVAL);
        assert!(
            deserialize_parameters(&portal, &[Some(&DataType::Interval(IntervalUnit::DayTime))])
                .is_err()
        );
    }

    #[test]
    fn test_interval_null() {
        let portal = make_null_portal(Type::INTERVAL);
        assert_eq!(
            get_result(&portal, None),
            ScalarValue::IntervalMonthDayNano(None)
        );
    }

    // -- UUID, JSON --
    // These types don't have FromSql<String> support in pgwire, so they
    // fall through to the `_` wildcard branch which calls
    // `portal.parameter::<String>()`. Testing them requires a postgres
    // round-trip, so we skip unit tests for these.

    // -- Advanced types (MONEY, INET, MACADDR) --
    // Same as above: pgwire's FromSql<String> doesn't accept MONEY/INET/MACADDR.

    // -- Null parameters --

    #[test]
    fn test_null_int4() {
        let portal = make_null_portal(Type::INT4);
        assert_eq!(
            get_result(&portal, Some(&DataType::Int32)),
            ScalarValue::Int32(None)
        );
    }

    #[test]
    fn test_null_timestamp() {
        let portal = make_null_portal(Type::TIMESTAMP);
        assert_eq!(
            get_result(
                &portal,
                Some(&DataType::Timestamp(TimeUnit::Millisecond, None))
            ),
            ScalarValue::TimestampMillisecond(None, None)
        );
    }

    // -- Fallback: unknown type as string --

    #[test]
    fn test_unknown_type_string() {
        let portal = make_portal(&"hello".to_string(), Type::NAME);
        assert_eq!(
            get_result(&portal, None),
            ScalarValue::Utf8(Some("hello".to_string()))
        );
    }
}
