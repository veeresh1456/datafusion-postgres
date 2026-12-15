//! Postgres's correlated scalar subquery without an aggregate, such as psql's
//! `\d` column default `(SELECT pg_get_expr(d.adbin, ..) FROM pg_attrdef d
//! WHERE d.adrelid = a.attrelid ..)`. DataFusion decorrelates a correlated
//! scalar subquery only when it is aggregated, and refuses one that is not
//! ("must be aggregated to return at most one row"). This analyzer rule wraps
//! such a subquery's one value in `single_value`, an aggregate that gives NULL
//! for no rows, the value for one row, and fails for more, as Postgres does
//! ("more than one row returned by a subquery used as an expression"); the
//! subquery is then aggregated, and DataFusion decorrelates it. DuckDB plans
//! these subqueries the same way (a FIRST aggregate with an error on more than
//! one row).

use std::fmt;
use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, AsArray};
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, UInt64Type};
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{Column, DataFusionError, Result, ScalarValue};
use datafusion::logical_expr::expr_rewriter::NamePreserver;
use datafusion::logical_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion::logical_expr::utils::format_state_name;
use datafusion::logical_expr::{
    Accumulator, AggregateUDF, AggregateUDFImpl, Expr, LogicalPlan, LogicalPlanBuilder, Signature,
    Subquery, Volatility,
};
use datafusion::optimizer::AnalyzerRule;

/// The aggregate's name.
pub const SINGLE_VALUE: &str = "single_value";

/// A correlated scalar subquery returned more than one row (Postgres's
/// cardinality_violation, 21000): its own type, so a front end can tell it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubqueryRows;

impl fmt::Display for SubqueryRows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "more than one row returned by a subquery used as an expression"
        )
    }
}

impl std::error::Error for SubqueryRows {}

fn too_many() -> DataFusionError {
    DataFusionError::External(Box::new(SubqueryRows))
}

/// The `single_value` aggregate.
pub fn single_value_udaf() -> AggregateUDF {
    AggregateUDF::new_from_impl(SingleValue {
        signature: Signature::any(1, Volatility::Immutable),
    })
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct SingleValue {
    signature: Signature,
}

impl AggregateUDFImpl for SingleValue {
    fn name(&self) -> &str {
        SINGLE_VALUE
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        arg_types
            .first()
            .cloned()
            .ok_or_else(|| DataFusionError::Plan(format!("{SINGLE_VALUE} takes one argument")))
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        Ok(vec![
            Arc::new(Field::new(
                format_state_name(args.name, "value"),
                args.return_type().clone(),
                true,
            )),
            Arc::new(Field::new(
                format_state_name(args.name, "rows"),
                DataType::UInt64,
                false,
            )),
        ])
    }

    fn accumulator(&self, args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        Ok(Box::new(Single {
            value: ScalarValue::try_from(args.return_type())?,
            rows: 0,
        }))
    }
}

/// The value seen, and how many rows were.
#[derive(Debug)]
struct Single {
    value: ScalarValue,
    rows: u64,
}

impl Single {
    fn add(&mut self, rows: u64, value: impl FnOnce() -> Result<ScalarValue>) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        self.rows = self.rows.saturating_add(rows);
        if self.rows > 1 {
            return Err(too_many());
        }
        self.value = value()?;
        Ok(())
    }
}

impl Accumulator for Single {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let Some(values) = values.first() else {
            return Ok(());
        };
        let rows = u64::try_from(values.len()).unwrap_or(u64::MAX);
        self.add(rows, || ScalarValue::try_from_array(values, 0))
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        let [values, rows] = states else {
            return Ok(());
        };
        let rows = rows.as_primitive::<UInt64Type>();
        for i in 0..rows.len() {
            self.add(rows.value(i), || ScalarValue::try_from_array(values, i))?;
        }
        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        match self.rows > 1 {
            true => Err(too_many()),
            false => Ok(self.value.clone()),
        }
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        Ok(vec![
            self.value.clone(),
            ScalarValue::UInt64(Some(self.rows)),
        ])
    }

    fn size(&self) -> usize {
        size_of_val(self) + self.value.size() - size_of_val(&self.value)
    }
}

/// The analyzer rule that aggregates a correlated scalar subquery's value
/// with `single_value` when it is not aggregated already.
#[derive(Debug)]
pub struct SingleValueSubqueries {
    single: Arc<AggregateUDF>,
}

impl SingleValueSubqueries {
    pub fn new(single: Arc<AggregateUDF>) -> Self {
        Self { single }
    }

    fn rewrite(&self, e: Expr) -> Result<Transformed<Expr>> {
        let Expr::ScalarSubquery(subquery) = e else {
            return Ok(Transformed::no(e));
        };
        let plan = subquery.subquery.as_ref();
        if subquery.outer_ref_columns.is_empty() || aggregated(plan) {
            return Ok(Transformed::no(Expr::ScalarSubquery(subquery)));
        }
        let single = self.single_valued(plan.clone())?;
        Ok(Transformed::yes(Expr::ScalarSubquery(Subquery {
            subquery: Arc::new(single),
            ..subquery
        })))
    }

    /// `plan`'s one column aggregated by `single_value`: a projection's
    /// expression over the projection's input, else the plan's column.
    fn single_valued(&self, plan: LogicalPlan) -> Result<LogicalPlan> {
        let (input, value) = match plan {
            LogicalPlan::Projection(p) if p.expr.len() == 1 => {
                let value = p.expr[0].clone();
                (Arc::unwrap_or_clone(p.input), value)
            }
            other => {
                let column = Expr::Column(Column::from(other.schema().qualified_field(0)));
                (other, column)
            }
        };
        let name = value.schema_name().to_string();
        let aggregate = self.single.call(vec![value.unalias()]).alias(name);
        LogicalPlanBuilder::from(input)
            .aggregate(Vec::<Expr>::new(), vec![aggregate])?
            .build()
    }
}

/// Whether the subquery is left as it is: one DataFusion takes as aggregated
/// (an aggregate under its projections and aliases, or a HAVING over one), or
/// one with a LIMIT, which DataFusion plans itself.
fn aggregated(plan: &LogicalPlan) -> bool {
    match plan {
        LogicalPlan::Projection(p) => aggregated(&p.input),
        LogicalPlan::SubqueryAlias(a) => aggregated(&a.input),
        LogicalPlan::Aggregate(_) | LogicalPlan::Limit(_) => true,
        LogicalPlan::Filter(f) => matches!(f.input.as_ref(), LogicalPlan::Aggregate(_)),
        _ => false,
    }
}

impl AnalyzerRule for SingleValueSubqueries {
    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> Result<LogicalPlan> {
        plan.transform_up_with_subqueries(|plan| {
            let names = NamePreserver::new(&plan);
            let rewritten = plan.map_expressions(|expr| {
                let name = names.save(&expr);
                let t = expr.transform_up(|e| self.rewrite(e))?;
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
        "single_value_subqueries"
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::compute::cast;
    use datafusion::prelude::SessionContext;

    use super::*;

    fn context() -> SessionContext {
        let ctx = SessionContext::new();
        let single = Arc::new(single_value_udaf());
        ctx.register_udaf(single.as_ref().clone());
        ctx.add_analyzer_rule(Arc::new(SingleValueSubqueries::new(single)));
        ctx
    }

    // A correlated subquery without an aggregate answers as Postgres does:
    // NULL for no row, the value for one.
    #[tokio::test]
    async fn correlated_subquery_without_aggregate_gives_its_one_value() -> Result<()> {
        let sql = "SELECT (SELECT v.y FROM (VALUES (2, 'two')) AS v(x, y) WHERE v.x = o.a) AS y \
                   FROM (VALUES (1), (2)) AS o(a) ORDER BY o.a";
        let batches = context().sql(sql).await?.collect().await?;
        let mut values: Vec<Option<String>> = Vec::new();
        for batch in &batches {
            let column = cast(batch.column(0), &DataType::Utf8)?;
            let column = column.as_string::<i32>();
            values.extend(column.iter().map(|v| v.map(str::to_owned)));
        }
        assert_eq!(values, vec![None, Some("two".to_owned())]);
        Ok(())
    }

    // More than one row is refused, as Postgres refuses it (21000), never
    // answered with one of them.
    #[tokio::test]
    async fn correlated_subquery_of_two_rows_is_refused() -> Result<()> {
        let sql = "SELECT (SELECT v.y FROM (VALUES (1, 'a'), (1, 'b')) AS v(x, y) WHERE v.x = o.a) \
                   FROM (VALUES (1)) AS o(a)";
        let err = context().sql(sql).await?.collect().await.unwrap_err();
        let mut source: Option<&(dyn std::error::Error + 'static)> = Some(&err);
        let mut found = false;
        while let Some(e) = source {
            found |= e.downcast_ref::<SubqueryRows>().is_some();
            source = e.source();
        }
        assert!(found, "expected SubqueryRows, got {err}");
        Ok(())
    }
}
