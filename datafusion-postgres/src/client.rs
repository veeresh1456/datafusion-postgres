use datafusion::common::format::ExplainStatementOptions;
use datafusion::prelude::{DataFrame, SessionContext};
use datafusion::sql::parser::{ExplainStatement, Statement};
use pgwire::api::ClientInfo;
use pgwire::error::{PgWireError, PgWireResult};

// Metadata keys for session-level settings
const METADATA_STATEMENT_TIMEOUT: &str = "statement_timeout_ms";
const METADATA_TIMEZONE: &str = "timezone";

/// Run `query` against `session_context`, honoring the client's
/// `statement_timeout` (mapping expiry to the `57014` query-canceled error).
///
/// Used by query hooks that execute a rewritten statement themselves (e.g. the
/// pgvector `INSERT` hook).
#[cfg(feature = "pgvector")]
pub(crate) async fn execute_statement<C>(
    client: &C,
    session_context: &SessionContext,
    query: &str,
) -> PgWireResult<DataFrame>
where
    C: ClientInfo + ?Sized,
{
    timed(client, session_context.sql(query)).await
}

/// Plan and run the parsed `statement` from its syntax tree, as the extended
/// protocol's Parse does, honoring `statement_timeout`. Printed and parsed
/// again, a statement can lose what the rewrite rules gave it (a lambda prints
/// as `x -> e`, which the PostgreSQL dialect reads as the JSON arrow) and the
/// bounds of its parse (`datafusion_pg_catalog::sql::parse_statements`).
pub(crate) async fn execute_parsed<C>(
    client: &C,
    session_context: &SessionContext,
    statement: datafusion::sql::sqlparser::ast::Statement,
) -> PgWireResult<DataFrame>
where
    C: ClientInfo + ?Sized,
{
    timed(client, async {
        let statement = with_explain_options(statement)?;
        let plan = session_context.state().statement_to_plan(statement).await?;
        session_context.execute_logical_plan(plan).await
    })
    .await
}

/// `statement` as DataFusion plans it. It plans a parsed EXPLAIN without its
/// parenthesized options (`EXPLAIN (ANALYZE, VERBOSE) q`), which only its own
/// parser reads: here they are read as it does.
fn with_explain_options(
    statement: datafusion::sql::sqlparser::ast::Statement,
) -> datafusion::error::Result<Statement> {
    match statement {
        datafusion::sql::sqlparser::ast::Statement::Explain {
            options: Some(options),
            statement,
            ..
        } if !options.is_empty() => Ok(Statement::Explain(ExplainStatement {
            options: ExplainStatementOptions::from_utility_options(&options)?,
            statement: Box::new(Statement::Statement(statement)),
        })),
        statement => Ok(Statement::Statement(Box::new(statement))),
    }
}

async fn timed<C, F>(client: &C, run: F) -> PgWireResult<DataFrame>
where
    C: ClientInfo + ?Sized,
    F: std::future::Future<Output = datafusion::error::Result<DataFrame>>,
{
    let result = match get_statement_timeout(client) {
        Some(duration) => tokio::time::timeout(duration, run).await.map_err(|_| {
            PgWireError::UserError(Box::new(pgwire::error::ErrorInfo::new(
                "ERROR".to_string(),
                "57014".to_string(), // query_canceled error code
                "canceling statement due to statement timeout".to_string(),
            )))
        })?,
        None => run.await,
    };

    result.map_err(|e| PgWireError::ApiError(Box::new(e)))
}

/// Get statement timeout from client metadata
pub fn get_statement_timeout<C>(client: &C) -> Option<std::time::Duration>
where
    C: ClientInfo + ?Sized,
{
    client
        .metadata()
        .get(METADATA_STATEMENT_TIMEOUT)
        .and_then(|s| s.parse::<u64>().ok())
        .map(std::time::Duration::from_millis)
}

/// Set statement timeout in client metadata
pub fn set_statement_timeout<C>(client: &mut C, timeout: Option<std::time::Duration>)
where
    C: ClientInfo + ?Sized,
{
    let metadata = client.metadata_mut();
    if let Some(duration) = timeout {
        metadata.insert(
            METADATA_STATEMENT_TIMEOUT.to_string(),
            duration.as_millis().to_string(),
        );
    } else {
        metadata.remove(METADATA_STATEMENT_TIMEOUT);
    }
}

/// Get statement timeout from client metadata
pub fn get_timezone<C>(client: &C) -> Option<&str>
where
    C: ClientInfo + ?Sized,
{
    client.metadata().get(METADATA_TIMEZONE).map(|s| s.as_str())
}

/// Set statement timeout in client metadata
pub fn set_timezone<C>(client: &mut C, timezone: Option<&str>)
where
    C: ClientInfo + ?Sized,
{
    let metadata = client.metadata_mut();
    if let Some(timezone) = timezone {
        metadata.insert(METADATA_TIMEZONE.to_string(), timezone.to_string());
    } else {
        metadata.remove(METADATA_TIMEZONE);
    }
}
