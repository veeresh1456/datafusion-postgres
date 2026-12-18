//! PostgreSQL's `x = ANY (array)`, which the SQL rewrite
//! (`RewriteArrayAnyAllOperation`) writes as `array_eq_any(array, x)`.
//!
//! Its result is PostgreSQL's three-valued one (`ExecEvalScalarArrayOp`): a
//! NULL array gives NULL; an empty array false, whatever `x`; a match true;
//! otherwise NULL if `x` or an element is NULL, else false. DataFusion's
//! `array_has` gives false where an unmatched NULL element should give NULL.
//!
//! Once the array is a literal (an `ARRAY[..]` or a bound parameter), it
//! simplifies to `x IN (e1, e2, ..)`, whose result is the same, NULL elements
//! included, so the scan prunes on it and the IN list's own evaluation runs.
//! Its arguments are cast to the union of `x`'s and the elements' types (the
//! one `Signature::array_and_element` finds, which itself casts no decimal to
//! another), so the IN list compares in that type too, as PostgreSQL resolves
//! `bpchar = ANY (text[])` as text = text.

use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, AsArray, BooleanArray, OffsetSizeTrait};
use datafusion::arrow::buffer::{BooleanBuffer, NullBuffer};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::metadata::FieldMetadata;
use datafusion::common::utils::take_function_args;
use datafusion::common::{Result, ScalarValue, exec_err, plan_err};
use datafusion::functions_nested::array_has::array_has_udf;
use datafusion::functions_nested::make_array::make_array_udf;
use datafusion::logical_expr::expr::ScalarFunction;
use datafusion::logical_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion::logical_expr::type_coercion::binary::type_union_resolution;
use datafusion::logical_expr::{
    ColumnarValue, Expr, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
    in_list,
};

pub const ARRAY_EQ_ANY: &str = "array_eq_any";

#[derive(Debug, Hash, PartialEq, Eq)]
pub struct ArrayEqAnyUDF {
    signature: Signature,
}

impl Default for ArrayEqAnyUDF {
    fn default() -> Self {
        Self::new()
    }
}

impl ArrayEqAnyUDF {
    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }

    pub fn into_scalar_udf(self) -> ScalarUDF {
        ScalarUDF::new_from_impl(self)
    }
}

impl ScalarUDFImpl for ArrayEqAnyUDF {
    fn name(&self) -> &str {
        ARRAY_EQ_ANY
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Boolean)
    }

    /// The array's elements and `x` as their common type, as DataFusion's
    /// array-and-element signature resolves it, but cast to it on both sides:
    /// that signature casts no decimal to another, so `numeric(5,2)` against
    /// a list of bare numerics, numeric(38,10), failed to plan.
    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let [array, x] = take_function_args(ARRAY_EQ_ANY, arg_types)?;
        let element = match array {
            DataType::Null => return Ok(vec![DataType::Null, x.clone()]),
            DataType::List(f) | DataType::LargeList(f) | DataType::FixedSizeList(f, _) => f,
            t => return plan_err!("{ARRAY_EQ_ANY} takes an array, not {t}"),
        };
        let Some(common) = type_union_resolution(&[element.data_type().clone(), x.clone()]) else {
            return plan_err!("{ARRAY_EQ_ANY} can't compare {x} with the elements of {array}");
        };
        let field = Arc::new(element.as_ref().clone().with_data_type(common.clone()));
        let array = match array {
            DataType::LargeList(_) => DataType::LargeList(field),
            _ => DataType::List(field),
        };
        Ok(vec![array, common])
    }

    fn simplify(&self, args: Vec<Expr>, _info: &SimplifyContext) -> Result<ExprSimplifyResult> {
        let [array, x] = take_function_args(ARRAY_EQ_ANY, args)?;
        if matches!(&array, Expr::Literal(scalar, _) if scalar.is_null()) {
            let null = Expr::Literal(ScalarValue::Boolean(None), None);
            return Ok(ExprSimplifyResult::Simplified(null));
        }
        Ok(match elements(&array)? {
            Some(list) => ExprSimplifyResult::Simplified(in_list(x, list, false)),
            None => ExprSimplifyResult::Original(vec![array, x]),
        })
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [array, x] = take_function_args(ARRAY_EQ_ANY, &args.args)?;
        let (array, x) = (array.clone(), x.clone());
        let scalar = matches!(
            (&array, &x),
            (ColumnarValue::Scalar(_), ColumnarValue::Scalar(_))
        );
        let rows = if scalar { 1 } else { args.number_rows };
        // Each argument as it came, so a scalar x keeps array_has's vectorized
        // scalar path.
        let has = array_has_udf()
            .invoke_with_args(ScalarFunctionArgs {
                args: vec![array.clone(), x.clone()],
                ..args
            })?
            .to_array(rows)?;
        let Some(has) = has.as_boolean_opt() else {
            return exec_err!("array_has returned {}, not a boolean", has.data_type());
        };
        let result = eq_any(&array, &x, has, rows)?;
        Ok(if scalar {
            ColumnarValue::Scalar(ScalarValue::try_from_array(&result, 0)?)
        } else {
            ColumnarValue::Array(result)
        })
    }
}

/// The elements of an array known at planning: a literal (a bound parameter's
/// value included) or a `make_array` (`ARRAY[..]`); None for any other.
fn elements(array: &Expr) -> Result<Option<Vec<Expr>>> {
    Ok(match array {
        Expr::Literal(scalar @ (ScalarValue::List(_) | ScalarValue::LargeList(_)), _) => {
            let rows = ScalarValue::convert_array_to_scalar_vec(&scalar.to_array()?)?;
            let row = rows.into_iter().next().flatten();
            // Each element keeps its list field's metadata: an engine's tag on
            // the element type (a `text` that must compare as text) is all a
            // literal carries of it once the list is gone.
            let metadata = match scalar.data_type() {
                DataType::List(f) | DataType::LargeList(f) if !f.metadata().is_empty() => {
                    Some(FieldMetadata::from(f.metadata()))
                }
                _ => None,
            };
            row.map(|values| {
                values
                    .into_iter()
                    .map(|v| Expr::Literal(v, metadata.clone()))
                    .collect()
            })
        }
        Expr::ScalarFunction(ScalarFunction { func, args }) if func == &make_array_udf() => {
            Some(args.clone())
        }
        _ => None,
    })
}

/// PostgreSQL's result from `array_has`'s: true where it matched; else false
/// for an empty array, NULL for a NULL array, a NULL `x` or a NULL element.
fn eq_any(
    array: &ColumnarValue,
    x: &ColumnarValue,
    has: &BooleanArray,
    rows: usize,
) -> Result<ArrayRef> {
    let matched = match has.nulls() {
        Some(n) => has.values() & n.inner(),
        None => has.values().clone(),
    };
    let (present, empty, null_element) = match array {
        ColumnarValue::Array(a) => shape(a)?,
        // One row, which every row shares.
        ColumnarValue::Scalar(s) => {
            let (present, empty, null_element) = shape(&s.to_array_of_size(1)?)?;
            let spread = |b: BooleanBuffer| {
                if b.value(0) {
                    BooleanBuffer::new_set(rows)
                } else {
                    BooleanBuffer::new_unset(rows)
                }
            };
            (spread(present), spread(empty), spread(null_element))
        }
    };
    let x_present = match x {
        ColumnarValue::Array(a) => match a.logical_nulls() {
            Some(n) => n.into_inner(),
            None => BooleanBuffer::new_set(rows),
        },
        ColumnarValue::Scalar(s) if s.is_null() => BooleanBuffer::new_unset(rows),
        ColumnarValue::Scalar(_) => BooleanBuffer::new_set(rows),
    };
    let decided = &(&matched | &empty) | &(&x_present & &!&null_element);
    let valid = &present & &decided;
    Ok(Arc::new(BooleanArray::new(
        matched,
        Some(NullBuffer::new(valid)),
    )))
}

/// For each row of an array argument: whether it is present, whether it is
/// empty, and whether it holds a NULL element.
fn shape(array: &ArrayRef) -> Result<(BooleanBuffer, BooleanBuffer, BooleanBuffer)> {
    let rows = array.len();
    let present = match array.logical_nulls() {
        Some(n) => n.into_inner(),
        None => BooleanBuffer::new_set(rows),
    };
    let (empty, null_element) = match array.data_type() {
        DataType::Null => (BooleanBuffer::new_set(rows), BooleanBuffer::new_unset(rows)),
        DataType::List(_) => list_shape(array.as_list::<i32>()),
        DataType::LargeList(_) => list_shape(array.as_list::<i64>()),
        t => return exec_err!("{ARRAY_EQ_ANY} takes an array, not {t}"),
    };
    Ok((present, empty, null_element))
}

fn list_shape<O: OffsetSizeTrait>(
    lists: &datafusion::arrow::array::GenericListArray<O>,
) -> (BooleanBuffer, BooleanBuffer) {
    let offsets = lists.value_offsets();
    let range = |i: usize| (offsets[i].as_usize(), offsets[i + 1].as_usize());
    let empty = BooleanBuffer::collect_bool(lists.len(), |i| range(i).0 == range(i).1);
    let null_element = match lists.values().logical_nulls() {
        // The set bits of the row's range, counted in place.
        Some(nulls) => {
            let (bits, offset) = (nulls.inner().inner(), nulls.offset());
            BooleanBuffer::collect_bool(lists.len(), |i| {
                let (start, end) = range(i);
                bits.count_set_bits_offset(offset + start, end - start) < end - start
            })
        }
        None => BooleanBuffer::new_unset(lists.len()),
    };
    (empty, null_element)
}

/// Create the `array_eq_any` UDF.
pub fn create_array_eq_any_udf() -> ScalarUDF {
    ArrayEqAnyUDF::new().into_scalar_udf()
}

#[cfg(test)]
mod tests {
    use super::*;

    use datafusion::arrow::array::{Int64Array, Int64Builder, ListBuilder};
    use datafusion::arrow::datatypes::Field;
    use datafusion::common::config::ConfigOptions;
    use datafusion::logical_expr::lit;

    fn lists(rows: &[Option<Vec<Option<i64>>>]) -> ArrayRef {
        let mut builder = ListBuilder::new(Int64Builder::new());
        for row in rows {
            match row {
                Some(elems) => {
                    for v in elems {
                        builder.values().append_option(*v);
                    }
                    builder.append(true);
                }
                None => builder.append(false),
            }
        }
        Arc::new(builder.finish())
    }

    fn invoke(array: ArrayRef, x: ColumnarValue) -> Vec<Option<bool>> {
        let rows = array.len();
        let arg_fields = vec![
            Arc::new(Field::new("a", array.data_type().clone(), true)),
            Arc::new(Field::new("x", DataType::Int64, true)),
        ];
        let result = ArrayEqAnyUDF::new()
            .invoke_with_args(ScalarFunctionArgs {
                args: vec![ColumnarValue::Array(array), x],
                arg_fields,
                number_rows: rows,
                return_field: Arc::new(Field::new("r", DataType::Boolean, true)),
                config_options: Arc::new(ConfigOptions::default()),
            })
            .unwrap()
            .to_array(rows)
            .unwrap();
        result.as_boolean().iter().collect()
    }

    /// Why: `x = ANY (array)` over a column gives PostgreSQL's NULLs, which a
    /// WHERE and NOT read: a NULL row is dropped, where false would be kept
    /// under NOT. A sliced batch reads its own rows, and a constant x gives
    /// the same results as a column of it.
    #[test]
    fn eq_any_gives_postgresql_nulls() {
        let rows = vec![
            Some(vec![Some(3), None]),    // a row the slice drops
            Some(vec![Some(1), None]),    // 1 = ANY ({1, NULL}): match
            Some(vec![Some(1), None]),    // 3: no match, a NULL element
            Some(vec![Some(1), Some(2)]), // 3: no match
            Some(vec![Some(1)]),          // NULL x
            Some(vec![]),                 // NULL x, empty array
            Some(vec![]),                 // 3, empty array
            None,                         // NULL array
        ];
        let array = lists(&rows).slice(1, rows.len() - 1);
        let x = vec![Some(1), Some(3), Some(3), None, None, Some(3), Some(3)];
        let x = ColumnarValue::Array(Arc::new(Int64Array::from(x)));
        let want = vec![
            Some(true),
            None,
            Some(false),
            None,
            Some(false),
            Some(false),
            None,
        ];
        assert_eq!(invoke(Arc::clone(&array), x), want);

        let three = ColumnarValue::Scalar(ScalarValue::Int64(Some(3)));
        let want = vec![
            None,
            None,
            Some(false),
            Some(false),
            Some(false),
            Some(false),
            None,
        ];
        assert_eq!(invoke(Arc::clone(&array), three), want);

        let null = ColumnarValue::Scalar(ScalarValue::Int64(None));
        let want = vec![None, None, None, None, Some(false), Some(false), None];
        assert_eq!(invoke(array, null), want);
    }

    /// Why: once the array is a literal, `x = ANY` is an IN list, NULL
    /// elements kept (its result is the same), so the scan prunes on it.
    #[test]
    fn a_literal_array_simplifies_to_an_in_list() {
        let info = SimplifyContext::default();
        let udf = ArrayEqAnyUDF::new();
        let literal = ScalarValue::List(ScalarValue::new_list_nullable(
            &[ScalarValue::Int64(Some(1)), ScalarValue::Int64(None)],
            &DataType::Int64,
        ));
        let simplified = udf
            .simplify(vec![Expr::Literal(literal, None), lit(3i64)], &info)
            .unwrap();
        let want = in_list(
            lit(3i64),
            vec![lit(1i64), lit(ScalarValue::Int64(None))],
            false,
        );
        assert!(matches!(simplified, ExprSimplifyResult::Simplified(e) if e == want));

        let array = Expr::ScalarFunction(ScalarFunction::new_udf(
            make_array_udf(),
            vec![lit(1i64), lit(2i64)],
        ));
        let simplified = udf.simplify(vec![array, lit(3i64)], &info).unwrap();
        let want = in_list(lit(3i64), vec![lit(1i64), lit(2i64)], false);
        assert!(matches!(simplified, ExprSimplifyResult::Simplified(e) if e == want));

        let null = Expr::Literal(ScalarValue::Null, None);
        let simplified = udf.simplify(vec![null, lit(3i64)], &info).unwrap();
        let want = Expr::Literal(ScalarValue::Boolean(None), None);
        assert!(matches!(simplified, ExprSimplifyResult::Simplified(e) if e == want));
    }
}
