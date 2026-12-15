//! A correlated scalar subquery without an aggregate, such as psql's `\d`
//! column default and collation (`(SELECT pg_get_expr(d.adbin, ..) FROM
//! pg_catalog.pg_attrdef d WHERE d.adrelid = a.attrelid .. AND a.atthasdef)`),
//! which DataFusion refuses ("must be aggregated to return at most one row")
//! and could not decorrelate even if aggregated (its conditions are not all
//! plain equalities).
//!
//! Exactly psql's two shapes, correlated with `pg_catalog.pg_attribute`, are
//! replaced with NULL: this catalog has no column defaults (pg_attrdef is
//! empty) and no column collation other than its type's own, so NULL is the
//! value Postgres gives them. Any other, a pg_class or plain pg_collation
//! lookup too, is refused as not supported, typed, never answered. Once column
//! defaults or collations exist, this must give way to real decorrelation.

use std::sync::Arc;

use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{DataFusionError, JoinType, Result, ScalarValue, TableReference};
use datafusion::logical_expr::expr_rewriter::NamePreserver;
use datafusion::logical_expr::utils::split_conjunction;
use datafusion::logical_expr::{Expr, LogicalPlan, Operator, Subquery};
use datafusion::optimizer::AnalyzerRule;

/// The analyzer rule (module docs).
#[derive(Debug, Default)]
pub struct NullCatalogSubqueries;

/// Whether DataFusion refuses the correlated scalar subquery `plan` for not
/// being aggregated: the condition of DataFusion's `check_subquery_expr`, a
/// GROUP BY with no aggregate counting as none.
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
        LogicalPlan::Aggregate(a) => !a.aggr_expr.is_empty(),
        LogicalPlan::Filter(f) => {
            matches!(f.input.as_ref(), LogicalPlan::Aggregate(a) if !a.aggr_expr.is_empty())
        }
        _ => false,
    };
    !aggregated && !plan.max_rows().is_some_and(|rows| rows <= 1)
}

/// A pg_catalog table read as a relation: the name the query gives it (its
/// alias, or the scan's own name) and the table's.
fn catalog_scan(plan: &LogicalPlan) -> Option<(&TableReference, &str)> {
    let (name, scan) = match plan {
        LogicalPlan::SubqueryAlias(a) => match a.input.as_ref() {
            LogicalPlan::TableScan(scan) => (&a.alias, scan),
            _ => return None,
        },
        LogicalPlan::TableScan(scan) => (&scan.table_name, scan),
        _ => return None,
    };
    match scan.table_name.schema() {
        Some("pg_catalog") => Some((name, scan.table_name.table())),
        _ => None,
    }
}

/// The names `node`'s inputs give `pg_catalog.pg_attribute`, at the node's own
/// level: not inside a derived table, whose names it can't see.
fn attribute_names(node: &LogicalPlan) -> Vec<TableReference> {
    let mut names = Vec::new();
    for input in node.inputs() {
        let _ = input.apply(|p| {
            if let Some((name, table)) = catalog_scan(p) {
                if table == "pg_attribute" {
                    names.push(name.clone());
                }
                return Ok(TreeNodeRecursion::Jump);
            }
            Ok(match p {
                LogicalPlan::SubqueryAlias(_) => TreeNodeRecursion::Jump,
                _ => TreeNodeRecursion::Continue,
            })
        });
    }
    names
}

/// psql's default shape: it reads only pg_attrdef, which is empty, through
/// nodes that give no row from no rows (no aggregate), so it has no row.
fn reads_no_default(plan: &LogicalPlan) -> bool {
    let mut empty = true;
    let _ = plan.apply(|p| {
        if let Some((_, table)) = catalog_scan(p) {
            empty &= table == "pg_attrdef";
            return Ok(TreeNodeRecursion::Jump);
        }
        empty &= matches!(
            p,
            LogicalPlan::Projection(_)
                | LogicalPlan::Filter(_)
                | LogicalPlan::Join(_)
                | LogicalPlan::Union(_)
                | LogicalPlan::Sort(_)
                | LogicalPlan::Limit(_)
                | LogicalPlan::Distinct(_)
                | LogicalPlan::Window(_)
        );
        Ok(match empty {
            true => TreeNodeRecursion::Continue,
            false => TreeNodeRecursion::Stop,
        })
    });
    empty
}

/// psql's collation shape: `SELECT .. FROM pg_collation c, pg_type t WHERE
/// c.oid = o.attcollation AND t.oid = o.atttypid AND o.attcollation <>
/// t.typcollation`, `o` one of `outer`. No row passes: a column's collation is
/// its type's own, or 0, which no collation has.
fn reads_no_collation(plan: &LogicalPlan, outer: &[TableReference]) -> bool {
    let mut inner = plan;
    while let LogicalPlan::Projection(p) = inner {
        inner = &p.input;
    }
    let LogicalPlan::Filter(f) = inner else {
        return false;
    };
    let LogicalPlan::Join(j) = f.input.as_ref() else {
        return false;
    };
    let (Some(l), Some(r)) = (catalog_scan(&j.left), catalog_scan(&j.right)) else {
        return false;
    };
    let (c, t) = match (l.1, r.1) {
        ("pg_collation", "pg_type") => (l.0, r.0),
        ("pg_type", "pg_collation") => (r.0, l.0),
        _ => return false,
    };
    let conjuncts = split_conjunction(&f.predicate);
    let has = |op, inner: (&TableReference, &str), outer: (&TableReference, &str)| {
        conjuncts.iter().any(|e| compares(e, op, inner, outer))
    };
    j.join_type == JoinType::Inner
        && outer.iter().any(|o| {
            has(Operator::Eq, (c, "oid"), (o, "attcollation"))
                && has(Operator::Eq, (t, "oid"), (o, "atttypid"))
                && has(Operator::NotEq, (t, "typcollation"), (o, "attcollation"))
        })
}

/// Whether `e` is `inner <op> outer`, either way round, a cast on either side.
fn compares(
    e: &Expr,
    op: Operator,
    (inner, inner_col): (&TableReference, &str),
    (outer, outer_col): (&TableReference, &str),
) -> bool {
    let Expr::BinaryExpr(b) = e else {
        return false;
    };
    let is_inner = |e: &Expr| {
        matches!(uncast(e), Expr::Column(c)
            if c.name == inner_col && c.relation.as_ref() == Some(inner))
    };
    let is_outer = |e: &Expr| {
        matches!(uncast(e), Expr::OuterReferenceColumn(_, c)
            if c.name == outer_col && c.relation.as_ref() == Some(outer))
    };
    let (left, right) = (b.left.as_ref(), b.right.as_ref());
    b.op == op && ((is_inner(left) && is_outer(right)) || (is_outer(left) && is_inner(right)))
}

/// `e` without one cast around it.
fn uncast(e: &Expr) -> &Expr {
    match e {
        Expr::Cast(c) => c.expr.as_ref(),
        Expr::TryCast(c) => c.expr.as_ref(),
        other => other,
    }
}

/// Whether every outer column `subquery` uses is one of `outer`'s.
fn of_attributes(subquery: &Subquery, outer: &[TableReference]) -> bool {
    subquery.outer_ref_columns.iter().all(|e| {
        matches!(e, Expr::OuterReferenceColumn(_, c)
            if c.relation.as_ref().is_some_and(|r| outer.contains(r)))
    })
}

fn rewrite(e: Expr, outer: &[TableReference]) -> Result<Transformed<Expr>> {
    let Expr::ScalarSubquery(subquery) = e else {
        return Ok(Transformed::no(e));
    };
    if subquery.outer_ref_columns.is_empty() || !refused(&subquery.subquery) {
        return Ok(Transformed::no(Expr::ScalarSubquery(subquery)));
    }
    let plan = subquery.subquery.as_ref();
    let null_valued = !outer.is_empty()
        && of_attributes(&subquery, outer)
        && (reads_no_default(plan) || reads_no_collation(plan, outer));
    let field = subquery.subquery.schema().fields().first();
    let (true, Some(field)) = (null_valued, field) else {
        return Err(DataFusionError::NotImplemented(
            "a correlated scalar subquery without an aggregate".to_owned(),
        ));
    };
    let null = ScalarValue::try_from(field.data_type())?;
    Ok(Transformed::yes(Expr::Literal(null, None)))
}

/// Whether one of `plan`'s own expressions holds a correlated scalar subquery.
fn correlated(plan: &LogicalPlan) -> bool {
    let mut found = false;
    let _ = plan.apply_expressions(|e| {
        found = e.exists(|e| {
            Ok(matches!(e, Expr::ScalarSubquery(s) if !s.outer_ref_columns.is_empty()))
        })?;
        Ok(match found {
            true => TreeNodeRecursion::Stop,
            false => TreeNodeRecursion::Continue,
        })
    });
    found
}

impl AnalyzerRule for NullCatalogSubqueries {
    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> Result<LogicalPlan> {
        plan.transform_up_with_subqueries(|plan| {
            if !correlated(&plan) {
                return Ok(Transformed::no(plan));
            }
            let outer = attribute_names(&plan);
            let names = NamePreserver::new(&plan);
            let rewritten = plan.map_expressions(|expr| {
                let name = names.save(&expr);
                let t = expr.transform_up(|e| rewrite(e, &outer))?;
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

    /// A context with one user table, `t`, whose `column2` is one row of
    /// pg_attribute.
    async fn with_table() -> Result<SessionContext> {
        let ctx = context();
        ctx.sql("CREATE TABLE t AS VALUES (1, 'one'), (1, 'uno')")
            .await?
            .collect()
            .await?;
        Ok(ctx)
    }

    /// `subquery` as psql's column query holds it: in the select list over
    /// `pg_catalog.pg_attribute a`, for t's `column2`.
    fn over_attribute(subquery: &str) -> String {
        format!(
            "SELECT a.attname, ({subquery}) FROM pg_catalog.pg_attribute a \
             WHERE a.attname = 'column2'"
        )
    }

    // psql's `\d` default and collation shapes answer NULL, as Postgres does
    // for a column with no default and its type's own collation.
    #[tokio::test]
    async fn psql_shapes_are_null() -> Result<()> {
        let ctx = with_table().await?;
        // The bare name: the crate's own context has no `pg_catalog.` function names, which the server's
        // statement rewrite strips (tests/psql.rs runs psql's text through it).
        let default = "SELECT pg_get_expr(d.adbin, d.adrelid, true) \
                       FROM pg_catalog.pg_attrdef d \
                       WHERE d.adrelid = a.attrelid AND d.adnum = a.attnum AND a.atthasdef";
        null_in_one_row(&ctx, &over_attribute(default)).await?;
        let collation = "SELECT c.collname FROM pg_catalog.pg_collation c, pg_catalog.pg_type t \
                         WHERE c.oid = a.attcollation AND t.oid = a.atttypid \
                         AND a.attcollation <> t.typcollation";
        null_in_one_row(&ctx, &over_attribute(collation)).await
    }

    // A catalog lookup that has a value (pg_class's name, a collation's name
    // by oid) is refused as not supported, never answered NULL.
    #[tokio::test]
    async fn catalog_lookup_with_a_value_is_refused() -> Result<()> {
        let ctx = with_table().await?;
        let relname = "SELECT c.relname FROM pg_catalog.pg_class c WHERE c.oid = a.attrelid";
        refused(&ctx, &over_attribute(relname)).await;
        let collname =
            "SELECT c.collname FROM pg_catalog.pg_collation c WHERE c.oid = a.attcollation";
        refused(&ctx, &over_attribute(collname)).await;
        Ok(())
    }

    // Shapes near psql's that Postgres answers with a value or 21000 are
    // refused, never answered NULL.
    #[tokio::test]
    async fn near_psql_shapes_are_refused() -> Result<()> {
        let ctx = with_table().await?;
        // The collation shape over an outer VALUES: int4's typcollation is 0, so
        // Postgres gives 'default'.
        let values = "SELECT (SELECT c.collname \
                      FROM pg_catalog.pg_collation c, pg_catalog.pg_type t \
                      WHERE c.oid = a.attcollation AND t.oid = a.atttypid \
                      AND a.attcollation <> t.typcollation) \
                      FROM (VALUES (100, 23)) AS a(attcollation, atttypid)";
        refused(&ctx, values).await;
        // Without `t.oid = a.atttypid`: every other type joins (21000).
        let no_type = "SELECT c.collname FROM pg_catalog.pg_collation c, pg_catalog.pg_type t \
                       WHERE c.oid = a.attcollation AND a.attcollation <> t.typcollation";
        refused(&ctx, &over_attribute(no_type)).await;
        // The `<>` inside a nested EXISTS, not the subquery's own condition.
        let nested = "SELECT c.collname FROM pg_catalog.pg_collation c \
                      WHERE c.oid = a.attcollation AND EXISTS (SELECT 1 FROM pg_catalog.pg_type t \
                      WHERE a.attcollation <> t.typcollation)";
        refused(&ctx, &over_attribute(nested)).await;
        // Two counts of the empty pg_attrdef: two rows (21000).
        let union = "SELECT count(*) FROM pg_catalog.pg_attrdef d WHERE d.adrelid = a.attrelid \
                     UNION ALL \
                     SELECT count(*) FROM pg_catalog.pg_attrdef d WHERE d.adnum = a.attnum";
        refused(&ctx, &over_attribute(union)).await;
        // A count under a LEFT JOIN: one row, 0.
        let left = "SELECT x.n FROM (SELECT count(*) AS n FROM pg_catalog.pg_attrdef) x \
                    LEFT JOIN pg_catalog.pg_attrdef d ON d.adrelid = a.attrelid";
        refused(&ctx, &over_attribute(left)).await;
        Ok(())
    }

    // Any other relation is refused as not supported, never answered NULL;
    // also a GROUP BY with no aggregate, which DataFusion does not take as
    // aggregated.
    #[tokio::test]
    async fn subquery_over_other_relations_is_refused() -> Result<()> {
        let ctx = with_table().await?;
        let sql =
            "SELECT (SELECT t.column2 FROM t WHERE t.column1 = o.a) FROM (VALUES (1)) AS o(a)";
        refused(&ctx, sql).await;
        let grouped = "SELECT (SELECT t.column1 FROM t WHERE t.column1 = o.a GROUP BY t.column1) \
                       FROM (VALUES (1)) AS o(a)";
        refused(&ctx, grouped).await;
        Ok(())
    }
}
