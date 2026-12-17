//! `unknown_array(text, x)`: a string literal on the right of `x op ANY/ALL`
//! (`x = ANY ('{a,b}')`), typed as PostgreSQL types it, an array of `x`'s
//! type (its operator resolution of an unknown literal), so the SQL rewrite
//! (`RewriteArrayAnyAllOperation`) leaves the text whole.
//!
//! Its coercion casts the text to a list of `x`'s type (text for an untyped
//! NULL `x`); the engine's array input reads that cast's text as PostgreSQL's
//! `array_in` does. A decimal `x`'s elements are typed wider than `x`, at 20
//! places (x's own if more) where x's integer digits leave room in 38:
//! PostgreSQL resolves it as a `numeric[]` without a typmod, so
//! `price = ANY ('{1.234}')` is false for a numeric(10,2) price, where reading
//! the elements at `x`'s scale would round them to a match. Once its argument
//! is planned, the call is that argument: it simplifies away, and run as it is
//! it returns it unchanged.

use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field};
use datafusion::common::utils::take_function_args;
use datafusion::common::{Result, plan_err};
use datafusion::logical_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion::logical_expr::{
    ColumnarValue, Expr, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
};

pub const UNKNOWN_ARRAY: &str = "unknown_array";

#[derive(Debug, Hash, PartialEq, Eq)]
pub struct UnknownArrayUDF {
    signature: Signature,
}

impl Default for UnknownArrayUDF {
    fn default() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for UnknownArrayUDF {
    fn name(&self) -> &str {
        UNKNOWN_ARRAY
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    /// The text as a list of `x`'s type, `x` as it is. A list, the coerced
    /// text, is kept: an expression's type is checked again against the
    /// signature after coercion (`fields_with_udf`), with its arguments' types.
    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let [text, x] = take_function_args(UNKNOWN_ARRAY, arg_types)?;
        match text {
            DataType::Utf8 | DataType::Utf8View | DataType::LargeUtf8 => {}
            DataType::List(_) => return Ok(vec![text.clone(), x.clone()]),
            _ => return plan_err!("{UNKNOWN_ARRAY} takes an array's text, not {text}"),
        }
        let element = match x {
            DataType::Null => DataType::Utf8,
            DataType::Decimal32(p, s)
            | DataType::Decimal64(p, s)
            | DataType::Decimal128(p, s)
            | DataType::Decimal256(p, s) => wide(i16::from(*p), *s),
            t => t.clone(),
        };
        let list = DataType::List(Arc::new(Field::new_list_field(element, true)));
        Ok(vec![list, x.clone()])
    }

    /// Named by its text, as the literal the user wrote.
    fn schema_name(&self, args: &[Expr]) -> Result<String> {
        let [text, _] = take_function_args(UNKNOWN_ARRAY, args)?;
        Ok(text.schema_name().to_string())
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        let [array, _] = take_function_args(UNKNOWN_ARRAY, arg_types)?;
        Ok(array.clone())
    }

    fn simplify(&self, args: Vec<Expr>, _info: &SimplifyContext) -> Result<ExprSimplifyResult> {
        let [array, _] = take_function_args(UNKNOWN_ARRAY, args)?;
        Ok(ExprSimplifyResult::Simplified(array))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [array, _] = take_function_args(UNKNOWN_ARRAY, args.args)?;
        Ok(array)
    }
}

/// The element type of a decimal(p, s) x's array text: 20 places, the
/// engine's for a numeric without a typmod, but no more than leave x's integer
/// digits room in 38, so comparing x with the elements never casts x
/// narrower; never fewer than x's own places, never past 38.
fn wide(p: i16, s: i8) -> DataType {
    let whole = p - i16::from(s);
    let places = (38 - whole).min(20).max(i16::from(s)).clamp(0, 38);
    DataType::Decimal128(38, i8::try_from(places).unwrap_or(20))
}

/// Create the `unknown_array` UDF.
pub fn create_unknown_array_udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(UnknownArrayUDF::default())
}
