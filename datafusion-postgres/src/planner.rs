use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field, FieldRef};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::error::Result;
use datafusion::logical_expr::expr::Placeholder;
use datafusion::logical_expr::{LogicalPlan, LogicalPlanBuilder, Values};
use datafusion::prelude::Expr;
use pgwire::api::Type;

/// The plan with each parameter no use of it typed taking the type the client
/// declared at Parse (`arrow_pg::datatypes::declared_param_type`), as
/// PostgreSQL fixes a declared parameter's type before it analyzes the
/// statement: `SELECT $1 = $2` declared jsonb compares jsonb, not text.
/// DataFusion types a parameter from another operand (`$1 + 1`, `$1 = 'x'`, a
/// column it is compared with or assigned to); one typed so in any use keeps
/// that type in every use, and its value, decoded by the declared type, is
/// converted to it at Bind. `Null`, which DataFusion gives two compared
/// parameters, is no type. A declared 0 or `unknown` is unspecified, as in
/// PostgreSQL. Every node above a typed parameter takes the new type, as
/// DataFusion's binding of values does (`LogicalPlan::replace_params_with_values`),
/// so Describe names it.
pub fn with_declared_types(plan: LogicalPlan, types: &[Option<Type>]) -> Result<LogicalPlan> {
    // Uses typed apart (a conflict) are left as they were; Describe reports it.
    let Ok(fields) = plan.get_parameter_fields() else {
        return Ok(plan);
    };
    let untyped = |id: &str| {
        fields
            .get(id)
            .is_none_or(|f| f.as_ref().is_none_or(|f| f.data_type().is_null()))
    };
    let declared: HashMap<String, FieldRef> = types
        .iter()
        .enumerate()
        .map(|(i, t)| (format!("${}", i + 1), t))
        .filter(|(id, _)| untyped(id))
        .filter_map(|(id, t)| {
            let t = arrow_pg::datatypes::declared_param_type(t.as_ref()?)?;
            Some((id, Arc::new(Field::new("", t, true))))
        })
        .collect();
    if declared.is_empty() {
        return Ok(plan);
    }
    plan.transform_up_with_subqueries(|plan| {
        plan.map_expressions(|e| {
            e.transform_up(|e| {
                Ok(match e {
                    Expr::Placeholder(p) => match declared.get(&p.id) {
                        Some(field) => Transformed::yes(Expr::Placeholder(
                            Placeholder::new_with_field(p.id, Some(Arc::clone(field))),
                        )),
                        None => Transformed::no(Expr::Placeholder(p)),
                    },
                    e => Transformed::no(e),
                })
            })
        })?
        .map_data(schema_updated)
    })
    .map(|t| t.data)
}

/// `plan` with its schema recomputed from its expressions, a VALUES' too, as
/// DataFusion's `update_schema_data_type` does when it binds values.
fn schema_updated(plan: LogicalPlan) -> Result<LogicalPlan> {
    match plan {
        LogicalPlan::Values(Values { values, .. }) => LogicalPlanBuilder::values(values)?.build(),
        plan => plan.recompute_schema(),
    }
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
    use datafusion::prelude::SessionContext;

    use super::*;

    async fn planned(sql: &str, types: &[Option<Type>]) -> LogicalPlan {
        let ctx = SessionContext::new();
        ctx.sql("CREATE TABLE t (id BIGINT)").await.unwrap();
        let plan = ctx.state().create_logical_plan(sql).await.unwrap();
        with_declared_types(plan, types).unwrap()
    }

    /// Planned from SQL, as Parse plans it. Two compared parameters, which
    /// DataFusion types `Null`, take their declared type (jsonb an unshredded
    /// Variant); an unspecified one (`None`, `unknown`) keeps none; and the
    /// result column above them, in a subquery too, takes the new type.
    #[tokio::test]
    async fn declared_types_type_untyped_parameters() {
        let jsonb = arrow_pg::datatypes::declared_param_type(&Type::JSONB);
        assert!(jsonb.as_ref().is_some_and(arrow_pg::jsonb::is_variant_type));
        let types = [
            Some(Type::JSONB),
            Some(Type::JSONB),
            None,
            Some(Type::UNKNOWN),
        ];
        let plan = planned("SELECT $1 = $2, $3, $4", &types).await;
        let params = plan.get_parameter_types().unwrap();
        assert_eq!(params["$1"], jsonb);
        assert_eq!(params["$2"], jsonb);
        assert!(params["$3"].as_ref().is_none_or(DataType::is_null));
        assert!(params["$4"].as_ref().is_none_or(DataType::is_null));

        let plan = planned("SELECT x FROM (SELECT $1 AS x) s", &[Some(Type::INT8)]).await;
        assert_eq!(plan.schema().field(0).data_type(), &DataType::Int64);
        let plan = planned("SELECT * FROM (VALUES ($1)) v(x)", &[Some(Type::INT8)]).await;
        assert_eq!(plan.schema().field(0).data_type(), &DataType::Int64);
    }

    /// A parameter a use typed keeps that type in every use, whatever is
    /// declared, so its uses never conflict: `$1 IS NULL OR id = $1` declared
    /// int2 stays bigint, as before.
    #[tokio::test]
    async fn a_typed_use_keeps_its_type() {
        let sql = "SELECT id FROM t WHERE ($1 IS NULL OR id = $1)";
        let plan = planned(sql, &[Some(Type::INT2)]).await;
        let params = plan.get_parameter_types().unwrap();
        assert_eq!(params["$1"], Some(DataType::Int64));

        let plan = planned("SELECT $1 + 1", &[Some(Type::FLOAT8)]).await;
        assert_eq!(
            plan.get_parameter_types().unwrap()["$1"],
            Some(DataType::Int64)
        );
    }
}
