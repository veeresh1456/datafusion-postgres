use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field, FieldRef};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::error::Result;
use datafusion::logical_expr::LogicalPlan;
use datafusion::logical_expr::expr::Placeholder;
use datafusion::prelude::Expr;
use pgwire::api::Type;

/// The plan with each parameter it leaves untyped typed as the client declared
/// it at Parse (`arrow_pg::datatypes::declared_param_type`), as PostgreSQL
/// fixes a declared parameter's type before it analyzes the statement: `SELECT
/// $1 = $2` declared jsonb compares jsonb, not text. A declared type of 0 or
/// `unknown` is unspecified, as in PostgreSQL. A parameter the plan typed from
/// its context (a column it is compared with or assigned to) keeps that type;
/// its value, decoded by the declared type, is converted to it at Bind.
pub fn with_declared_types(plan: LogicalPlan, types: &[Option<Type>]) -> Result<LogicalPlan> {
    let declared: HashMap<String, FieldRef> = types
        .iter()
        .enumerate()
        .filter_map(|(i, t)| {
            let t = arrow_pg::datatypes::declared_param_type(t.as_ref()?)?;
            Some((format!("${}", i + 1), Arc::new(Field::new("", t, true))))
        })
        .collect();
    if declared.is_empty() {
        return Ok(plan);
    }
    plan.transform_up_with_subqueries(|plan| {
        let typed = plan.map_expressions(|e| {
            e.transform_up(|e| {
                Ok(match e {
                    Expr::Placeholder(p) if p.field.is_none() => match declared.get(&p.id) {
                        Some(field) => Transformed::yes(Expr::Placeholder(
                            Placeholder::new_with_field(p.id, Some(Arc::clone(field))),
                        )),
                        None => Transformed::no(Expr::Placeholder(p)),
                    },
                    e => Transformed::no(e),
                })
            })
        })?;
        match typed.transformed {
            true => typed.map_data(|plan| plan.recompute_schema()),
            false => Ok(typed),
        }
    })
    .map(|t| t.data)
}

fn extract_placeholder_cast_types(plan: &LogicalPlan) -> Result<HashMap<String, Option<DataType>>> {
    let mut placeholder_types = HashMap::new();
    let mut casted_placeholders = HashSet::new();

    plan.apply(|node| {
        for expr in node.expressions() {
            let _ = expr.apply(|e| {
                if let Expr::Cast(cast) = e
                    && let Expr::Placeholder(ph) = &*cast.expr
                {
                    placeholder_types.insert(ph.id.clone(), Some(cast.field.data_type().clone()));
                    casted_placeholders.insert(ph.id.clone());
                }

                if let Expr::Placeholder(ph) = e
                    && !casted_placeholders.contains(&ph.id)
                    && !placeholder_types.contains_key(&ph.id)
                {
                    placeholder_types.insert(ph.id.clone(), None);
                }

                Ok(TreeNodeRecursion::Continue)
            });
        }
        Ok(TreeNodeRecursion::Continue)
    })?;

    Ok(placeholder_types)
}

pub fn get_inferred_parameter_types(
    plan: &LogicalPlan,
) -> Result<HashMap<String, Option<DataType>>> {
    let param_types = plan.get_parameter_types()?;

    let has_none = param_types.values().any(|v| v.is_none());

    if !has_none {
        Ok(param_types)
    } else {
        let cast_types = extract_placeholder_cast_types(plan)?;

        let mut merged = param_types;

        for (id, opt_type) in cast_types {
            merged
                .entry(id)
                .and_modify(|existing| {
                    if existing.is_none() {
                        *existing = opt_type.clone();
                    }
                })
                .or_insert(opt_type);
        }

        Ok(merged)
    }
}

/// For each prepared-statement parameter whose type was resolved from a
/// semantically-typed catalog column, return the Postgres wire type the client
/// must use to bind it.
///
/// DataFusion records the compared/assigned column's field -- including its
/// metadata -- on the placeholder. Two cases need an override over the physical
/// Arrow type mapping:
///
/// * `pg.oid_alias` columns (`pg_type.oid = $1`): report `OID`, not the `INT4`
///   the Int32 storage would imply, so drivers can bind their `u32` OID;
/// * `pg.vector` columns (`INSERT ... VALUES ($1, $2)` into a `vector(n)
///   column): report the pgvector `vector` type (OID 16385) instead of the
///   physical `float4[]`, so drivers can binary-encode the vector.
///
/// See the `pg.oid_alias` / `pg.vector` cross-crate contracts in arrow-pg.
pub fn parameter_override_types(plan: &LogicalPlan) -> HashMap<String, Type> {
    let mut overrides = HashMap::new();

    let _ = plan.apply(|node| {
        for expr in node.expressions() {
            let _ = expr.apply(|e| {
                if let Some((id, field)) = placeholder_field(e) {
                    // oid-alias kinds. Only `oid` (stored as Int32) gets an
                    // override -- the `reg*` aliases are stored/displayed as
                    // their name strings and keep the plain TEXT mapping so
                    // clients can bind them with ordinary string values.
                    if field.data_type() == &DataType::Int32
                        && let Some(kind) =
                            field.metadata().get(arrow_pg::datatypes::PG_OID_ALIAS_KEY)
                        && let Some(ty) = arrow_pg::datatypes::pg_type_for_alias_kind(kind.as_str())
                    {
                        overrides.insert(id.to_string(), ty);
                    }
                    // jsonb: a Variant, or text its planner reads as jsonb input
                    if arrow_pg::jsonb::is_jsonb_field(field) {
                        overrides.insert(id.to_string(), Type::JSONB);
                    }
                    // pgvector `vector`
                    #[cfg(feature = "pgvector")]
                    if arrow_pg::datatypes::is_pg_vector_field(field) {
                        overrides.insert(id.to_string(), arrow_pg::datatypes::pg_vector_type());
                    }
                }
                Ok(TreeNodeRecursion::Continue)
            });
        }
        Ok(TreeNodeRecursion::Continue)
    });

    overrides
}

/// Unwrap a `$N` placeholder (possibly wrapped in a single cast) and return its
/// id (e.g. `"$1"`) together with the inferred field, if DataFusion resolved
/// one from the compared/assigned column.
fn placeholder_field(expr: &Expr) -> Option<(&str, &datafusion::arrow::datatypes::Field)> {
    let placeholder = match expr {
        Expr::Placeholder(ph) => ph,
        Expr::Cast(cast) => match cast.expr.as_ref() {
            Expr::Placeholder(ph) => ph,
            _ => return None,
        },
        _ => return None,
    };
    Some((placeholder.id.as_str(), placeholder.field.as_deref()?))
}

/// Sort a parameter-type map (`$1`, `$2`, ...) into positional order, returning
/// each entry's placeholder id alongside its inferred type.
pub fn ordered_parameter_entries(
    params: &HashMap<String, Option<DataType>>,
) -> Vec<(String, Option<DataType>)> {
    let mut entries = params.iter().collect::<Vec<_>>();
    entries.sort_by_key(|(key, _)| {
        key.trim_start_matches('$')
            .parse::<u32>()
            .unwrap_or(u32::MAX)
    });
    entries
        .into_iter()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

#[cfg(test)]
mod tests {
    use datafusion::logical_expr::{LogicalPlanBuilder, placeholder};

    use super::*;

    /// A parameter the client declared and the plan left untyped takes the
    /// declared type (jsonb an unshredded Variant, int8 Int64); an unspecified
    /// one (`None`, `unknown`) and one the plan typed keep theirs.
    #[test]
    fn declared_types_type_untyped_parameters() {
        let typed = Expr::Placeholder(Placeholder::new_with_field(
            "$4".into(),
            Some(Arc::new(Field::new("", DataType::Utf8, true))),
        ));
        let plan = LogicalPlanBuilder::empty(true)
            .project(vec![
                placeholder("$1").eq(placeholder("$2")),
                placeholder("$3"),
                typed,
                placeholder("$5"),
            ])
            .unwrap()
            .build()
            .unwrap();
        let types = [
            Some(Type::JSONB),
            Some(Type::JSONB),
            None,
            Some(Type::INT8),
            Some(Type::UNKNOWN),
        ];
        let plan = with_declared_types(plan, &types).unwrap();
        let params = plan.get_parameter_types().unwrap();
        let jsonb = arrow_pg::datatypes::declared_param_type(&Type::JSONB);
        assert!(jsonb.as_ref().is_some_and(arrow_pg::jsonb::is_variant_type));
        assert_eq!(params["$1"], jsonb);
        assert_eq!(params["$2"], jsonb);
        assert_eq!(params["$3"], None);
        assert_eq!(params["$4"], Some(DataType::Utf8));
        assert_eq!(params["$5"], None);

        let int8 = with_declared_types(
            LogicalPlanBuilder::empty(true)
                .project(vec![placeholder("$1")])
                .unwrap()
                .build()
                .unwrap(),
            &[Some(Type::INT8)],
        )
        .unwrap();
        assert_eq!(
            int8.get_parameter_types().unwrap()["$1"],
            Some(DataType::Int64)
        );
    }
}
