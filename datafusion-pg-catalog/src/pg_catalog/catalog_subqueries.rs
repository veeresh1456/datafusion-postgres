//! A correlated scalar subquery without an aggregate, such as psql's `\d`
//! column default and collation (`(SELECT pg_get_expr(d.adbin, ..) FROM
//! pg_catalog.pg_attrdef d WHERE d.adrelid = a.attrelid .. AND a.atthasdef)`),
//! which DataFusion refuses ("must be aggregated to return at most one row")
//! and could not decorrelate even if aggregated (its conditions are not all
//! plain equalities).
//!
//! One that reads only `pg_catalog` tables, at any depth, is replaced with
//! NULL: this catalog has no column defaults (pg_attrdef is empty) and no
//! collation other than a type's own, so NULL is the value Postgres gives
//! psql's two subqueries. Any other is refused as not supported, typed, never
//! answered. Once column defaults or collations exist, this must give way to
//! real decorrelation.

use std::sync::Arc;

use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{DataFusionError, Result, ScalarValue};
use datafusion::logical_expr::expr_rewriter::NamePreserver;
use datafusion::logical_expr::{Expr, LogicalPlan, Subquery};
use datafusion::optimizer::AnalyzerRule;

/// The analyzer rule (module docs).
#[derive(Debug, Default)]
pub struct NullCatalogSubqueries;

/// Whether DataFusion refuses the correlated scalar subquery `plan` for not
/// being aggregated: the condition of DataFusion's `check_subquery_expr`.
fn refused(plan: &LogicalPlan) -> bool {
    let mut inner = plan;
    loop {
        inner = match inner {
            LogicalPlan::Projection(p) => &p.input,
            LogicalPlan::SubqueryAlias(a) => &a.input,
            _ => break,
        };
    }
    let aggregated = match inner {
        LogicalPlan::Aggregate(_) => true,
        LogicalPlan::Filter(f) => matches!(f.input.as_ref(), LogicalPlan::Aggregate(_)),
        _ => false,
    };
    !aggregated && !plan.max_rows().is_some_and(|rows| rows <= 1)
}

/// Whether every relation `plan` reads, its subqueries' too, is a table
/// named in `pg_catalog`.
fn catalog_only(plan: &LogicalPlan) -> bool {
    let mut only = true;
    let _ = plan.apply_with_subqueries(|node| {
        let catalog = match node {
            LogicalPlan::TableScan(scan) => scan.table_name.schema() == Some("pg_catalog"),
            other => !other.inputs().is_empty(),
        };
        only &= catalog;
        Ok(match only {
            true => TreeNodeRecursion::Continue,
            false => TreeNodeRecursion::Stop,
        })
    });
    only
}

fn rewrite(e: Expr) -> Result<Transformed<Expr>> {
    let Expr::ScalarSubquery(Subquery {
        subquery,
        outer_ref_columns,
        spans,
    }) = e
    else {
        return Ok(Transformed::no(e));
    };
    if outer_ref_columns.is_empty() || !refused(&subquery) {
        let kept = Subquery {
            subquery,
            outer_ref_columns,
            spans,
        };
        return Ok(Transformed::no(Expr::ScalarSubquery(kept)));
    }
    if !catalog_only(&subquery) {
        return Err(DataFusionError::NotImplemented(
            "a correlated scalar subquery without an aggregate".to_owned(),
        ));
    }
    let field = subquery.schema().field(0);
    let null = ScalarValue::try_from(field.data_type())?;
    Ok(Transformed::yes(Expr::Literal(null, None)))
}

impl AnalyzerRule for NullCatalogSubqueries {
    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> Result<LogicalPlan> {
        plan.transform_up_with_subqueries(|plan| {
            let names = NamePreserver::new(&plan);
            let rewritten = plan.map_expressions(|expr| {
                let name = names.save(&expr);
                let t = expr.transform_up(rewrite)?;
                Ok(t.update_data(|e| name.restore(e)))
            })?;
            match rewritten.transformed {
                true => rewritten.map_data(|plan| plan.recompute_schema()),
                false => Ok(rewritten),
            }
        })
        .map(|t| t.data)
    }

    fn name(&self) -> &str {
        "null_catalog_subqueries"
    }
}

/// The rule for `SessionContext::add_analyzer_rule`.
pub fn rule() -> Arc<dyn AnalyzerRule + Send + Sync> {
    Arc::new(NullCatalogSubqueries)
}

#[cfg(test)]
mod tests {
    use datafusion::prelude::{SessionConfig, SessionContext};

    use crate::pg_catalog::context::EmptyContextProvider;
    use crate::pg_catalog::setup_pg_catalog;

    use super::*;

    fn context() -> SessionContext {
        let config = SessionConfig::new().with_default_catalog_and_schema("datafusion", "public");
        let ctx = SessionContext::new_with_config(config);
        setup_pg_catalog(&ctx, "datafusion", EmptyContextProvider).expect("pg_catalog");
        ctx
    }

    // psql's `\d` default shape, which reads only pg_catalog, answers NULL, as
    // Postgres does for a column with no default.
    #[tokio::test]
    async fn catalog_only_subquery_is_null() -> Result<()> {
        let sql = "SELECT o.a, (SELECT pg_catalog.pg_get_expr(d.adbin, d.adrelid, true) \
                   FROM pg_catalog.pg_attrdef d WHERE d.adrelid = o.a AND o.a > 0) AS def \
                   FROM (VALUES (1)) AS o(a)";
        let batches = context().sql(sql).await?.collect().await?;
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(rows, 1);
        assert!(
            batches
                .iter()
                .all(|b| b.column(1).null_count() == b.num_rows())
        );
        Ok(())
    }

    // Any other relation is refused as not supported, never answered NULL.
    #[tokio::test]
    async fn subquery_over_other_relations_is_refused() -> Result<()> {
        let ctx = context();
        ctx.sql("CREATE TABLE t AS VALUES (1, 'one'), (1, 'uno')")
            .await?
            .collect()
            .await?;
        let sql =
            "SELECT (SELECT t.column2 FROM t WHERE t.column1 = o.a) FROM (VALUES (1)) AS o(a)";
        let err = match ctx.sql(sql).await {
            Ok(df) => df.collect().await.expect_err("refused"),
            Err(e) => e,
        };
        assert!(
            matches!(err.find_root(), DataFusionError::NotImplemented(_)),
            "expected NotImplemented, got {err}"
        );
        Ok(())
    }
}
