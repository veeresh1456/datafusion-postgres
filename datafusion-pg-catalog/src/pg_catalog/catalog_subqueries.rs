//! A correlated scalar subquery without an aggregate, such as psql's `\d`
//! column default and collation (`(SELECT pg_get_expr(d.adbin, ..) FROM
//! pg_catalog.pg_attrdef d WHERE d.adrelid = a.attrelid .. AND a.atthasdef)`),
//! which DataFusion refuses ("must be aggregated to return at most one row")
//! and could not decorrelate even if aggregated (its conditions are not all
//! plain equalities).
//!
//! One of psql's two shapes (`null_valued`), reading nothing outside
//! `pg_catalog` at any depth, is replaced with NULL: this catalog has no column
//! defaults (pg_attrdef is empty) and no column collation other than its
//! type's own, so NULL is the value Postgres gives them. Any other, a pg_class
//! or plain pg_collation lookup too, is refused as not supported, typed, never
//! answered.
//! Once column defaults or collations exist, this must give way to real
//! decorrelation.

use std::sync::Arc;

use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{DataFusionError, Result, ScalarValue};
use datafusion::logical_expr::expr_rewriter::NamePreserver;
use datafusion::logical_expr::utils::split_conjunction;
use datafusion::logical_expr::{Expr, LogicalPlan, Operator, Subquery};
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

/// Whether NULL is `plan`'s value, as it is for psql's two subqueries: it
/// reads only `pg_catalog.pg_attrdef` (empty: no column has a default), or
/// only `pg_catalog.pg_collation` and `pg_catalog.pg_type` with the condition
/// `<outer>.attcollation <> typcollation` (no column has a collation but its
/// type's own; pg_collation itself holds Postgres's collations, so a plain
/// lookup by oid has a value and is refused).
fn null_valued(plan: &LogicalPlan) -> bool {
    let mut tables = Vec::new();
    let mut only = true;
    let mut own_collation = false;
    let _ = plan.apply_with_subqueries(|node| {
        match node {
            LogicalPlan::TableScan(scan) if scan.table_name.schema() == Some("pg_catalog") => {
                tables.push(scan.table_name.table().to_owned());
            }
            LogicalPlan::TableScan(_) => only = false,
            other => only &= !other.inputs().is_empty(),
        }
        own_collation |= node.expressions().iter().any(not_own_collation);
        Ok(match only {
            true => TreeNodeRecursion::Continue,
            false => TreeNodeRecursion::Stop,
        })
    });
    let all = |names: &[&str]| tables.iter().all(|t| names.contains(&t.as_str()));
    let reads = |name: &str| tables.iter().any(|t| t == name);
    only && ((reads("pg_attrdef") && all(&["pg_attrdef"]))
        || (reads("pg_collation") && all(&["pg_collation", "pg_type"]) && own_collation))
}

/// Whether `expr` holds the conjunct `<outer>.attcollation <> <inner>.typcollation`.
fn not_own_collation(expr: &Expr) -> bool {
    let bare = |e: &Expr| match e {
        Expr::Cast(c) => c.expr.as_ref().clone(),
        Expr::TryCast(c) => c.expr.as_ref().clone(),
        other => other.clone(),
    };
    split_conjunction(expr).into_iter().any(|e| match e {
        Expr::BinaryExpr(b) if b.op == Operator::NotEq => {
            let (l, r) = (bare(b.left.as_ref()), bare(b.right.as_ref()));
            let named = |outer: &Expr, inner: &Expr| {
                matches!(outer, Expr::OuterReferenceColumn(_, c) if c.name == "attcollation")
                    && matches!(inner, Expr::Column(c) if c.name == "typcollation")
            };
            named(&l, &r) || named(&r, &l)
        }
        _ => false,
    })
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
    if !null_valued(&subquery) {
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

    /// The second column's values are all NULL, in one row.
    async fn null_in_one_row(ctx: &SessionContext, sql: &str) -> Result<()> {
        let batches = ctx.sql(sql).await?.collect().await?;
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(rows, 1);
        assert!(
            batches
                .iter()
                .all(|b| b.column(1).null_count() == b.num_rows())
        );
        Ok(())
    }

    /// The statement is refused as not supported.
    async fn refused(ctx: &SessionContext, sql: &str) {
        let err = match ctx.sql(sql).await {
            Ok(df) => df.collect().await.expect_err("refused"),
            Err(e) => e,
        };
        assert!(
            matches!(err.find_root(), DataFusionError::NotImplemented(_)),
            "expected NotImplemented, got {err}"
        );
    }

    // psql's `\d` default and collation shapes answer NULL, as Postgres does
    // for a column with no default and its type's own collation.
    #[tokio::test]
    async fn psql_shapes_are_null() -> Result<()> {
        let ctx = context();
        let default = "SELECT o.a, (SELECT pg_catalog.pg_get_expr(d.adbin, d.adrelid, true) \
                       FROM pg_catalog.pg_attrdef d WHERE d.adrelid = o.a AND o.a > 0) \
                       FROM (VALUES (1)) AS o(a)";
        null_in_one_row(&ctx, default).await?;
        let collation = "SELECT a.atttypid, (SELECT c.collname \
                         FROM pg_catalog.pg_collation c, pg_catalog.pg_type t \
                         WHERE c.oid = a.attcollation AND t.oid = a.atttypid \
                         AND a.attcollation <> t.typcollation) \
                         FROM (VALUES (100, 25)) AS a(attcollation, atttypid)";
        null_in_one_row(&ctx, collation).await
    }

    // A catalog lookup that has a value (pg_class's name, a collation's name
    // by oid) is refused as not supported, never answered NULL.
    #[tokio::test]
    async fn catalog_lookup_with_a_value_is_refused() {
        let ctx = context();
        let relname = "SELECT (SELECT c.relname FROM pg_catalog.pg_class c WHERE c.oid = o.a) \
                       FROM (VALUES (1)) AS o(a)";
        refused(&ctx, relname).await;
        let collname = "SELECT (SELECT c.collname FROM pg_catalog.pg_collation c \
                        WHERE c.oid = a.attcollation) FROM (VALUES (100)) AS a(attcollation)";
        refused(&ctx, collname).await;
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
        refused(&ctx, sql).await;
        Ok(())
    }
}
