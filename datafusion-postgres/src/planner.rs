use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field, FieldRef};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{DFSchema, plan_datafusion_err};
use datafusion::error::Result;
use datafusion::logical_expr::expr::{Cast, Placeholder};
use datafusion::logical_expr::type_coercion::binary::type_union_resolution;
use datafusion::logical_expr::{
    DmlStatement, ExprSchemable, Limit, LogicalPlan, LogicalPlanBuilder, Projection, Union, Values,
    WriteOp,
};
use datafusion::optimizer::analyzer::type_coercion::coerce_union_schema;
use datafusion::prelude::Expr;
use datafusion::sql::sqlparser;
use pgwire::api::Type;

/// `statement` as a PREPARE of its leading parameters the client declared a
/// date, time, timestamp or timestamptz, and those before them declared as
/// a type the planner types alike (bool, int2/4/8, float4/8, bytea, the
/// datetimes), so DataFusion's planner takes those types before it types any
/// use from another operand, as PostgreSQL fixes a declared type before it
/// analyzes the statement: DataFusion types `$1` in `$1 - interval '1 day'` as
/// the interval otherwise, and `... = timestamptz` then fails to plan. Plan it
/// with `statement_to_plan` and take its input ([`unprepared`]). A statement
/// with no such parameter is returned as it is.
pub fn prepared(
    statement: sqlparser::ast::Statement,
    types: &[Option<Type>],
) -> sqlparser::ast::Statement {
    use sqlparser::ast::{DataType as Sql, TimezoneInfo};
    let sql = |t: &Type| {
        Some(match *t {
            Type::BOOL => Sql::Boolean,
            Type::INT2 => Sql::SmallInt(None),
            Type::INT4 => Sql::Integer(None),
            Type::INT8 => Sql::BigInt(None),
            Type::FLOAT4 => Sql::Real,
            Type::FLOAT8 => Sql::DoublePrecision,
            Type::BYTEA => Sql::Bytea,
            Type::DATE => Sql::Date,
            Type::TIME => Sql::Time(None, TimezoneInfo::None),
            Type::TIMESTAMP => Sql::Timestamp(None, TimezoneInfo::None),
            Type::TIMESTAMPTZ => Sql::Timestamp(None, TimezoneInfo::WithTimeZone),
            _ => return None,
        })
    };
    let leading: Vec<Sql> = types
        .iter()
        .map_while(|t| t.as_ref().and_then(sql))
        .collect();
    let datetime = |t: &Sql| matches!(t, Sql::Date | Sql::Time(..) | Sql::Timestamp(..));
    let Some(last) = leading.iter().rposition(datetime) else {
        return statement;
    };
    sqlparser::ast::Statement::Prepare {
        name: sqlparser::ast::Ident::new("wynd_parse"),
        data_types: leading.into_iter().take(last + 1).collect(),
        statement: Box::new(statement),
    }
}

/// The plan of a [`prepared`] statement: its PREPARE's input.
pub fn unprepared(plan: LogicalPlan) -> LogicalPlan {
    match plan {
        LogicalPlan::Statement(datafusion::logical_expr::Statement::Prepare(p)) => {
            Arc::unwrap_or_clone(p.input)
        }
        plan => plan,
    }
}

/// The plan with its parameters typed as the client declared them at Parse
/// (`arrow_pg::datatypes::declared_param_type`), as PostgreSQL fixes a declared
/// parameter's type before it analyzes the statement: `SELECT $1 / 2` declared
/// float8 is float8, `id = $1` declared numeric compares numerics, and an
/// INSERT's value declared numeric is cast to its column. Every use takes the
/// declared type, whatever DataFusion inferred from another operand, except for
/// text, varchar and bpchar, their arrays text[] and varchar[], and jsonb: those
/// take it only where no use of the parameter is typed (`Null`, which
/// DataFusion gives two compared parameters, being no type). Text declared for a number's or a date's use (pgJDBC's
/// setString declares varchar) is so read as that type's input, where
/// PostgreSQL refuses it (42883, 42804) unless the type is unspecified: a
/// difference kept for drivers that declare every value text. DataFusion can't
/// compare jsonb with text. A declared 0 or `unknown` is unspecified, as in
/// PostgreSQL. Every node above a typed parameter takes the new type, as
/// DataFusion's binding of values does (`LogicalPlan::replace_params_with_values`),
/// a UNION's too, so Describe names it.
pub fn with_declared_types(plan: LogicalPlan, types: &[Option<Type>]) -> Result<LogicalPlan> {
    // Uses typed apart (a conflict) count as typed; Describe reports the conflict.
    let fields = plan.get_parameter_fields().ok();
    let untyped = |id: &str| {
        fields.as_ref().is_some_and(|fields| {
            fields
                .get(id)
                .is_none_or(|f| f.as_ref().is_none_or(|f| f.data_type().is_null()))
        })
    };
    let declared: HashMap<String, FieldRef> = types
        .iter()
        .enumerate()
        .filter_map(|(i, t)| {
            let t = t.as_ref()?;
            let id = format!("${}", i + 1);
            let kept = matches!(
                *t,
                Type::TEXT
                    | Type::VARCHAR
                    | Type::BPCHAR
                    | Type::JSONB
                    | Type::TEXT_ARRAY
                    | Type::VARCHAR_ARRAY
            );
            if kept && !untyped(&id) {
                return None;
            }
            let field = arrow_pg::datatypes::declared_param_field(t)?;
            Some((id, Arc::new(field)))
        })
        .collect();
    if declared.is_empty() {
        return Ok(plan);
    }
    let typed = |plan: LogicalPlan, keep: bool| {
        plan.transform_up_with_subqueries(|p| node_typed(p, &declared, keep))
            .map(|t| t.data)
    };
    // An INSERT's VALUES (under its Projection) keeps each column's type, so every
    // row is cast to its column as an assignment, as PostgreSQL's
    // transformInsertStmt coerces each row; a common type of the rows could drop
    // a row's digits (a float8 row next to a numeric one, an int8 one next to a
    // float8).
    let LogicalPlan::Dml(dml) = plan else {
        return typed(plan, false);
    };
    if !matches!(dml.op, WriteOp::Insert(_)) {
        return typed(LogicalPlan::Dml(dml), false);
    }
    let DmlStatement {
        table_name,
        target,
        op,
        input,
        output_schema,
    } = dml;
    // The input moved out of the statement, so it is unwrapped, not cloned.
    let input = match Arc::unwrap_or_clone(input) {
        LogicalPlan::Projection(p) if matches!(p.input.as_ref(), LogicalPlan::Values(_)) => {
            let values = typed(Arc::unwrap_or_clone(p.input), true)?;
            let projection = Projection::try_new(p.expr, Arc::new(values))?;
            node_typed(LogicalPlan::Projection(projection), &declared, false)?.data
        }
        values @ LogicalPlan::Values(_) => typed(values, true)?,
        input => typed(input, false)?,
    };
    Ok(LogicalPlan::Dml(DmlStatement {
        table_name,
        target,
        op,
        input: Arc::new(input),
        output_schema,
    }))
}

/// `plan` with each parameter of `declared` typed so, and its schema
/// recomputed (`schema_updated`).
fn node_typed(
    plan: LogicalPlan,
    declared: &HashMap<String, FieldRef>,
    keep: bool,
) -> Result<Transformed<LogicalPlan>> {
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
    .map_data(|plan| schema_updated(plan, keep))
}

/// `plan` with its schema recomputed from its expressions, as DataFusion's
/// `update_schema_data_type` does when it binds values: a VALUES' column takes
/// its rows' common type (with `keep`, an INSERT's, its own type, the column's)
/// and keeps its field's metadata (an INSERT's column's, which a placeholder
/// row carries and a literal row doesn't), each row cast to it, a UNION its
/// inputs' common types (as the analyzer coerces it), and a LIMIT or OFFSET
/// parameter declared a numeric or a float is cast to bigint, as PostgreSQL
/// assigns it (rounding).
fn schema_updated(plan: LogicalPlan, keep: bool) -> Result<LogicalPlan> {
    match plan {
        LogicalPlan::Values(Values { values, schema }) if keep => {
            LogicalPlanBuilder::values_with_schema(values, &schema)?.build()
        }
        LogicalPlan::Values(Values { values, schema }) => {
            let empty = DFSchema::empty();
            let mut fields = Vec::with_capacity(schema.fields().len());
            for (j, field) in schema.fields().iter().enumerate() {
                let types = values
                    .iter()
                    .filter_map(|row| row.get(j).map(|e| e.get_type(&empty)))
                    .filter(|t| !t.as_ref().is_ok_and(DataType::is_null))
                    .collect::<Result<Vec<_>>>()?;
                let t = match types.is_empty() {
                    true => field.data_type().clone(),
                    false => type_union_resolution(&types).ok_or_else(|| {
                        plan_datafusion_err!("Inconsistent data type across values list column {j}")
                    })?,
                };
                fields.push(field.as_ref().clone().with_data_type(t));
            }
            let schema =
                DFSchema::from_unqualified_fields(fields.into(), schema.metadata().clone())?;
            LogicalPlanBuilder::values_with_schema(values, &Arc::new(schema))?.build()
        }
        LogicalPlan::Union(Union { inputs, .. }) => {
            let schema = Arc::new(coerce_union_schema(&inputs)?);
            Ok(LogicalPlan::Union(Union { inputs, schema }))
        }
        LogicalPlan::Limit(Limit { skip, fetch, input }) => {
            let row_count = |e: Option<Box<Expr>>| {
                e.map(|e| {
                    let cast = matches!(e.as_ref(), Expr::Placeholder(Placeholder { field: Some(f), .. })
                        if !f.data_type().is_integer() && !f.data_type().is_null());
                    match cast {
                        true => Box::new(Expr::Cast(Cast::new(e, DataType::Int64))),
                        false => e,
                    }
                })
            };
            Ok(LogicalPlan::Limit(Limit {
                skip: row_count(skip),
                fetch: row_count(fetch),
                input,
            }))
        }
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
///   physical `float4[]`, so drivers can binary-encode the vector;
/// * `pg.type` varchar and bpchar (a declared one, a varchar(n) or char(n)
///   column's) and their arrays: report varchar, bpchar, `_varchar` or
///   `_bpchar`, not text.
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
                    // varchar, bpchar and their arrays (`pg.type`), typmod aside
                    if let Some(ty) = arrow_pg::datatypes::string_type(field) {
                        overrides.insert(id.to_string(), ty);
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
fn placeholder_field(expr: &Expr) -> Option<(&str, &Field)> {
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
    use datafusion::scalar::ScalarValue;

    use super::*;

    async fn planned(sql: &str, types: &[Option<Type>]) -> LogicalPlan {
        let ctx = SessionContext::new();
        ctx.sql("CREATE TABLE t (id BIGINT)").await.unwrap();
        ctx.sql("CREATE TABLE d (fine DECIMAL(38, 20))")
            .await
            .unwrap();
        // A column whose field carries metadata, as a server's varchar(n) does.
        let name = Field::new("name", DataType::Utf8, true).with_metadata(HashMap::from([(
            "pg.type".to_owned(),
            "varchar(20)".to_owned(),
        )]));
        let id = Field::new("id", DataType::Int64, true);
        let schema = Arc::new(datafusion::arrow::datatypes::Schema::new(vec![id, name]));
        let table = datafusion::datasource::MemTable::try_new(schema, vec![vec![]]).unwrap();
        ctx.register_table("m", Arc::new(table)).unwrap();
        let plan = ctx.state().create_logical_plan(sql).await.unwrap();
        with_declared_types(plan, types).unwrap()
    }

    /// A multi-row VALUES mixing a parameter typed from a column that carries
    /// metadata and a literal keeps planning, the column's metadata kept; a
    /// UNION of declared parameters is described with their type.
    #[tokio::test]
    async fn values_and_unions_take_declared_types() {
        let sql = "INSERT INTO m (id, name) VALUES ($1, $2), (9, 'x')";
        let plan = planned(sql, &[Some(Type::INT8), Some(Type::TEXT)]).await;
        let LogicalPlan::Dml(dml) = &plan else {
            panic!("an INSERT plans as a Dml");
        };
        let values = dml.input.inputs()[0];
        assert_eq!(
            values
                .schema()
                .field(1)
                .metadata()
                .get("pg.type")
                .map(String::as_str),
            Some("varchar(20)")
        );

        // An INSERT's rows of different declared types are each cast to the
        // column, not to a common type of the rows.
        let types = [Some(Type::FLOAT8), Some(Type::NUMERIC)];
        let plan = planned("INSERT INTO d VALUES ($1), ($2)", &types).await;
        let LogicalPlan::Dml(dml) = &plan else {
            panic!("an INSERT plans as a Dml");
        };
        let values = dml.input.inputs()[0];
        assert_eq!(
            values.schema().field(0).data_type(),
            &DataType::Decimal128(38, 20)
        );

        let types = [Some(Type::FLOAT8), Some(Type::FLOAT8)];
        let plan = planned("SELECT $1 UNION ALL SELECT $2", &types).await;
        assert_eq!(plan.schema().field(0).data_type(), &DataType::Float64);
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

    /// A declared scalar type is every use's type, whatever DataFusion
    /// inferred from another operand, as in PostgreSQL: `$1 IS NULL OR id = $1`
    /// declared int2 is int2 in both uses (widened against the bigint column
    /// when it runs), and `$1 / 2` declared float8 is float8, so Describe names
    /// a float8 result. Text declared for a typed use keeps the use's type.
    #[tokio::test]
    async fn a_declared_scalar_type_types_every_use() {
        let sql = "SELECT id FROM t WHERE ($1 IS NULL OR id = $1)";
        let plan = planned(sql, &[Some(Type::INT2)]).await;
        let params = plan.get_parameter_types().unwrap();
        assert_eq!(params["$1"], Some(DataType::Int16));

        let plan = planned("SELECT $1 / 2", &[Some(Type::FLOAT8)]).await;
        assert_eq!(
            plan.get_parameter_types().unwrap()["$1"],
            Some(DataType::Float64)
        );
        assert_eq!(plan.schema().field(0).data_type(), &DataType::Float64);

        let plan = planned("SELECT id FROM t WHERE id = $1", &[Some(Type::NUMERIC)]).await;
        let params = plan.get_parameter_types().unwrap();
        assert_eq!(params["$1"], Some(DataType::Decimal128(38, 0)));

        let plan = planned("SELECT id FROM t WHERE id = $1", &[Some(Type::VARCHAR)]).await;
        assert_eq!(
            plan.get_parameter_types().unwrap()["$1"],
            Some(DataType::Int64)
        );
    }

    /// A parameter declared varchar, bpchar or an array of them is described
    /// so (it was text), and a column of its value too: a bpchar[] or
    /// varchar[] result's binary element oid is its own, as PostgreSQL's.
    #[tokio::test]
    async fn declared_varchar_and_bpchar_are_described_so() {
        let types = [
            Some(Type::VARCHAR),
            Some(Type::BPCHAR),
            Some(Type::VARCHAR_ARRAY),
            Some(Type::BPCHAR_ARRAY),
        ];
        let plan = planned("SELECT $1, $2, $3, $4", &types).await;
        let overrides = parameter_override_types(&plan);
        let want = [
            Type::VARCHAR,
            Type::BPCHAR,
            Type::VARCHAR_ARRAY,
            Type::BPCHAR_ARRAY,
        ];
        for (i, t) in want.iter().enumerate() {
            assert_eq!(overrides.get(&format!("${}", i + 1)), Some(t));
            let column = Arc::new(plan.schema().field(i).clone());
            assert_eq!(
                &arrow_pg::datatypes::field_into_pg_type(&column).unwrap(),
                t
            );
        }
    }

    /// Why: a declared timestamp less an interval is a timestamp, as
    /// PostgreSQL types a declared parameter before it analyzes the statement;
    /// DataFusion typed `$1` as the interval, and the comparison failed to plan.
    #[tokio::test]
    async fn a_declared_timestamp_less_an_interval_plans() {
        let ctx = SessionContext::new();
        let parser = datafusion_pg_catalog::sql::PostgresCompatibilityParser::new();
        let sql = "SELECT ($1 - INTERVAL '1 day') = TIMESTAMP '2023-12-31 12:00:00'";
        let types = [Some(Type::TIMESTAMP)];
        let statement = prepared(parser.parse(sql).unwrap().remove(0), &types);
        let statement = datafusion::sql::parser::Statement::Statement(Box::new(statement));
        let plan = unprepared(ctx.state().statement_to_plan(statement).await.unwrap());
        let plan = with_declared_types(plan, &types).unwrap();
        let typed = plan.get_parameter_types().unwrap().remove("$1").flatten();
        let declared = arrow_pg::datatypes::declared_param_type(&Type::TIMESTAMP);
        assert_eq!(typed, declared);
    }

    /// `id = ANY ($1)` with an int8[] or a text[] declared (pgJDBC's setArray,
    /// Npgsql's and psycopg's lists) is typed as a list, so Describe names the
    /// array, and once bound it is planned as an IN list, NULL element kept,
    /// which the scan prunes on.
    #[tokio::test]
    async fn a_declared_array_binds_and_plans_as_an_in_list() {
        let ctx = SessionContext::new();
        ctx.sql("CREATE TABLE t (id BIGINT, name TEXT)")
            .await
            .unwrap();
        ctx.register_udf(
            datafusion_pg_catalog::pg_catalog::array_eq_any_udf::create_array_eq_any_udf(),
        );
        let parser = datafusion_pg_catalog::sql::PostgresCompatibilityParser::new();
        let int8 = [ScalarValue::Int64(Some(7)), ScalarValue::Int64(None)];
        let text = [
            ScalarValue::Utf8(Some("a".to_owned())),
            ScalarValue::Utf8(None),
        ];
        let cases = [
            (
                "SELECT id FROM t WHERE id = ANY($1)",
                Type::INT8_ARRAY,
                DataType::Int64,
                int8,
            ),
            (
                "SELECT id FROM t WHERE name = ANY($1)",
                Type::TEXT_ARRAY,
                DataType::Utf8,
                text,
            ),
        ];
        for (sql, declared, element, values) in cases {
            let statement = parser.parse(sql).unwrap().remove(0);
            let statement = datafusion::sql::parser::Statement::Statement(Box::new(statement));
            let plan = ctx.state().statement_to_plan(statement).await.unwrap();
            let plan = with_declared_types(plan, &[Some(declared.clone())]).unwrap();
            let typed = plan.get_parameter_types().unwrap().remove("$1").flatten();
            // The declared list whole: its element's type, name, nullability and a text[]'s `text` tag.
            let item = Field::new_list_field(element.clone(), true);
            let item = match declared == Type::TEXT_ARRAY {
                true => {
                    item.with_metadata(HashMap::from([("pg.type".to_owned(), "text".to_owned())]))
                }
                false => item,
            };
            assert_eq!(typed, Some(DataType::List(Arc::new(item))), "{sql}");

            let bound = ScalarValue::List(ScalarValue::new_list_nullable(&values, &element));
            let plan = plan.with_param_values(vec![bound]).unwrap();
            let optimized = ctx.state().optimize(&plan).unwrap();
            // Once bound, the call simplifies away into a predicate a scan prunes on: an IN list, or, in a
            // filter where a NULL element can only make a row's result NULL rather than true, `id = 7`.
            let mut call = false;
            optimized
                .apply(|p| {
                    p.apply_expressions(|e| {
                        e.apply(|e| {
                            if matches!(e, Expr::ScalarFunction(f) if f.name() == "array_eq_any") {
                                call = true;
                            }
                            Ok(TreeNodeRecursion::Continue)
                        })
                    })
                })
                .unwrap();
            assert!(!call, "{sql}: {optimized}");
        }
    }
}
