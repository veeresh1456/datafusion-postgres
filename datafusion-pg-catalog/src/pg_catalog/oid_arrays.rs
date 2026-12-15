//! `array_agg` of a catalog oid column is Postgres's `oid[]` (OID 1028), as
//! `array_agg(anyelement)` gives the array of its argument's type. DataFusion's
//! `array_agg` returns a list whose item has none of its argument's metadata
//! (`pg.oid_alias`), so arrow-pg reported it as `int4[]`. asyncpg's type
//! introspection reads `array_agg(ia.atttypid ORDER BY ia.attnum)` and has a
//! built-in codec for `oid[]` alone: given `int4[]` it introspected `int4[]`
//! with that same query, without end (RecursionError). This analyzer rule
//! casts such an aggregate's output, in a projection over the Aggregate, to a
//! list whose item carries `pg.oid_alias = oid`, which arrow-pg reports and
//! encodes as `oid[]`. It runs before type coercion, which then gives a CASE's
//! or UNION's other branches the same list type (arrow's zip and interleave
//! refuse lists whose items differ) and recomputes the schemas above.
//! Describe reports a prepared statement's types from its plan at Parse, before
//! any analyzer rule, so `described_schema` gives it the same oid[].

use std::collections::HashMap;
use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field};
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, DFSchemaRef, Result};
use datafusion::logical_expr::expr::{AggregateFunction, Cast};
use datafusion::logical_expr::{Aggregate, Expr, ExprSchemable, LogicalPlan, LogicalPlanBuilder};
use datafusion::optimizer::AnalyzerRule;

use crate::pg_catalog::oid_field::{OID_ALIAS_KEY, kind};

/// The analyzer rule (module docs).
#[derive(Debug, Default)]
pub struct OidArrays;

/// The schema positions of `agg`'s outputs that are `array_agg` of an oid or
/// oid-alias column, an `Int32` list.
fn oid_arrays(agg: &Aggregate) -> Vec<usize> {
    let first = agg
        .schema
        .fields()
        .len()
        .saturating_sub(agg.aggr_expr.len());
    let input = agg.input.schema();
    agg.aggr_expr
        .iter()
        .enumerate()
        .filter_map(|(i, e)| {
            let e = match e {
                Expr::Alias(a) => a.expr.as_ref(),
                e => e,
            };
            let Expr::AggregateFunction(AggregateFunction { func, params }) = e else {
                return None;
            };
            let [arg] = params.args.as_slice() else {
                return None;
            };
            let (_, field) = arg.to_field(input).ok()?;
            let oid = field.metadata().contains_key(OID_ALIAS_KEY)
                && field.data_type() == &DataType::Int32;
            (func.name() == "array_agg" && oid).then_some(first + i)
        })
        .collect()
}

/// A list of oids, its item tagged so.
pub(crate) fn oid_list() -> DataType {
    let tag = HashMap::from([(OID_ALIAS_KEY.to_string(), kind::OID.to_string())]);
    let item = Field::new_list_field(DataType::Int32, true).with_metadata(tag);
    DataType::List(Arc::new(item))
}

fn tagged(plan: LogicalPlan) -> Result<Transformed<LogicalPlan>> {
    let LogicalPlan::Aggregate(agg) = &plan else {
        return Ok(Transformed::no(plan));
    };
    let positions = oid_arrays(agg);
    if positions.is_empty() {
        return Ok(Transformed::no(plan));
    }
    let schema = Arc::clone(plan.schema());
    let exprs: Vec<Expr> = schema
        .iter()
        .enumerate()
        .map(|(i, (qualifier, field))| {
            let column = Expr::Column(Column::from((qualifier, field)));
            match positions.contains(&i) {
                true => Expr::Cast(Cast::new(Box::new(column), oid_list()))
                    .alias_qualified(qualifier.cloned(), field.name()),
                false => column,
            }
        })
        .collect();
    let projected = LogicalPlanBuilder::from(plan).project(exprs)?.build()?;
    Ok(Transformed::yes(projected))
}

/// The schema Describe reports for `plan`, a statement planned at Parse and not
/// yet analyzed: its own, with each `array_agg` of a catalog oid an oid[] as
/// the analyzer makes it at Execute. asyncpg reads the result types from
/// Describe and introspects any it has no codec for.
pub fn described_schema(plan: &LogicalPlan) -> Result<DFSchemaRef> {
    let mut found = false;
    plan.apply_with_subqueries(|p| {
        found = matches!(p, LogicalPlan::Aggregate(agg) if !oid_arrays(agg).is_empty());
        Ok(match found {
            true => TreeNodeRecursion::Stop,
            false => TreeNodeRecursion::Continue,
        })
    })?;
    if !found {
        return Ok(Arc::clone(plan.schema()));
    }
    let tagged = plan.clone().transform_up_with_subqueries(tagged)?.data;
    let described = tagged
        .transform_up_with_subqueries(|p| p.recompute_schema().map(Transformed::yes))?
        .data;
    Ok(Arc::clone(described.schema()))
}

impl AnalyzerRule for OidArrays {
    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> Result<LogicalPlan> {
        plan.transform_up_with_subqueries(tagged).map(|t| t.data)
    }

    fn name(&self) -> &str {
        "oid_arrays"
    }
}

#[cfg(test)]
mod tests {
    use datafusion::prelude::{SessionConfig, SessionContext};

    use crate::pg_catalog::context::EmptyContextProvider;
    use crate::pg_catalog::setup_pg_catalog;

    use super::*;

    // asyncpg's introspection aggregates pg_attribute.atttypid under a CASE
    // whose ELSE is NULL: the column is Postgres's oid[], and the plan runs
    // (the CASE's branches and the schemas above agree on the list type).
    #[tokio::test]
    async fn array_agg_of_an_oid_is_an_oid_list() -> Result<()> {
        let config = SessionConfig::new().with_default_catalog_and_schema("datafusion", "public");
        let ctx = SessionContext::new_with_config(config);
        setup_pg_catalog(&ctx, "datafusion", EmptyContextProvider).expect("pg_catalog");
        let sql = "SELECT DISTINCT (CASE WHEN t.typtype = 'c' THEN \
                   (SELECT array_agg(ia.atttypid ORDER BY ia.attnum) FROM pg_catalog.pg_attribute ia \
                   WHERE ia.attrelid = t.typrelid) ELSE NULL END) AS types \
                   FROM pg_catalog.pg_type t WHERE t.oid IN (23, 1007)";
        let df = ctx.sql(sql).await?;
        let plan = df.clone().into_optimized_plan()?;
        let pg_type = arrow_pg::datatypes::field_into_pg_type(plan.schema().field(0))
            .expect("a Postgres type");
        assert_eq!(pg_type, postgres_types::Type::OID_ARRAY);
        let batches = df.collect().await?;
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(rows, 1);
        Ok(())
    }
}
