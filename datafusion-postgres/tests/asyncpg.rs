use std::collections::HashMap;

use pgwire::api::Type;
use pgwire::api::query::ExtendedQueryHandler;
use pgwire::api::stmt::QueryParser;

use datafusion_postgres::testing::*;

/// asyncpg 0.32.0's type introspection (`introspection.INTRO_LOOKUP_TYPES`,
/// the query it sends a server of version 14 or later), as its query logger
/// printed it.
const INTROSPECTION: &str = include_str!("asyncpg_introspection.sql");

// asyncpg prepares its introspection query and reads its parameter and result
// types from Describe; it has built-in codecs for oid[] and text[] but not for
// int4[], which it would introspect with this same query without end
// (RecursionError). PostgreSQL 17 describes $1 and attrtypoids as oid[] and
// attrnames as text[].
#[tokio::test]
async fn introspection_is_described_with_oid_arrays() {
    let service = setup_handlers();
    let client = MockClient::new();
    let parser = service.query_parser();
    let statement = parser
        .parse_sql(&client, INTROSPECTION, &[])
        .await
        .expect("asyncpg's introspection parses")
        .expect("a statement");
    let params = parser
        .get_parameter_types(&statement)
        .expect("its parameters");
    assert_eq!(params, vec![Type::OID_ARRAY]);
    let fields = parser
        .get_result_schema(&statement, None)
        .expect("its result");
    let types: HashMap<&str, &Type> = fields.iter().map(|f| (f.name(), f.datatype())).collect();
    assert_eq!(types.get("attrtypoids"), Some(&&Type::OID_ARRAY));
    assert_eq!(types.get("attrnames"), Some(&&Type::TEXT_ARRAY));
}
