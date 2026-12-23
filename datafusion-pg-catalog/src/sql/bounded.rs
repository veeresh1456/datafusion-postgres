//! The one parse of SQL text, for this crate and for a server built on it: no
//! text makes the parse, or a later walk of its tree, overflow the stack, which
//! would abort the process.
//!
//! sqlparser limits its own recursion, but it builds a chain of operators in a
//! loop, with a level for each term, nests joins and `NESTED` columns uncounted,
//! and its trees are cloned, printed and dropped recursively. So
//! - a chain of more than [`LEFT_DEEP`] ANDs or ORs is balanced, its terms in
//!   order (PostgreSQL's grammar flattens it), and so is a run of more than
//!   [`MAX_LEVELS`] `UNION ALL`;
//! - other nesting past [`MAX_LEVELS`], a nested join counting for
//!   [`NESTED_JOIN_LEVELS`], is refused with `RecursionLimitExceeded` (54001);
//! - a text that may be deep is parsed on a stack sized for it, where a tree that
//!   is refused, or half built when the parse fails, is dropped too.

use std::mem;
use std::ops::ControlFlow;

use datafusion::sql::sqlparser::ast::{
    BinaryOperator, Expr, Query, SetExpr, SetOperator, SetQuantifier, Statement, TableFactor,
    Value, Values, VisitMut, VisitorMut,
};
use datafusion::sql::sqlparser::dialect::PostgreSqlDialect;
use datafusion::sql::sqlparser::keywords::Keyword;
use datafusion::sql::sqlparser::parser::{Parser, ParserError};
use datafusion::sql::sqlparser::tokenizer::{Token, TokenWithSpan};

/// The most levels a statement may have from its root to a leaf, and the most set
/// operations, which are counted apart. Peers: ClickHouse's `max_ast_depth` and
/// DuckDB's `max_expression_depth`, both 1,000.
pub const MAX_LEVELS: usize = 1000;

/// A nested join's levels: parsing one takes about 7 KB of stack and planning it
/// 15 KB, far more than another level. So at most 200 JOINs wait for their ON or
/// USING at once (`a JOIN b JOIN c ON .. ON ..`); `a JOIN b ON .. JOIN c ON ..`
/// nests none.
const NESTED_JOIN_LEVELS: usize = 5;

/// The most JOINs in a statement, nested or not: each gets stack for the parse.
const MAX_JOINS: usize = 10_000;

/// The most `COLUMNS (` in a statement: JSON_TABLE's own and one for each NESTED
/// in it, which the parse nests uncounted and no visitor shows.
const MAX_COLUMNS: usize = 100;

/// The longest chain of ANDs or ORs left as sqlparser builds it, a level for each
/// term: an OR evaluates a term on the rows the terms before it leave, so another
/// shape can evaluate, and fail, on other rows. The value is that of DataFusion's
/// `conjunction` in our fork.
const LEFT_DEEP: usize = 100;

/// Stack for each token that may add a level: dropping a level takes about 64
/// bytes in a release build.
const STACK_PER_LEVEL: usize = 128;

/// Stack for each JOIN: the parse of one inside another takes about 7 KB.
const STACK_PER_JOIN: usize = 8 * 1024;

/// Stack for the rest of the parse: sqlparser's own recursion and NESTED.
const STACK_BASE: usize = 4 * 1024 * 1024;

/// The statements of `sql`, in PostgreSQL's dialect.
pub fn parse_statements(sql: &str) -> Result<Vec<Statement>, ParserError> {
    parse_with(sql, |p| p.parse_statements())
}

/// What `parse` reads from `sql`: a part of a statement, such as one expression.
pub fn parse_with<T: VisitMut>(
    sql: &str,
    parse: impl FnOnce(&mut Parser<'_>) -> Result<T, ParserError>,
) -> Result<T, ParserError> {
    let tokens = Parser::new(&PostgreSqlDialect {})
        .try_with_sql(sql)?
        .into_tokens();
    parse_tokens(tokens, parse)
}

/// What `parse` reads from `tokens`.
pub(super) fn parse_tokens<T: VisitMut>(
    tokens: Vec<TokenWithSpan>,
    parse: impl FnOnce(&mut Parser<'_>) -> Result<T, ParserError>,
) -> Result<T, ParserError> {
    let (levels, joins) = scan(&tokens)?;
    let mut parser = Parser::new(&PostgreSqlDialect {}).with_tokens_with_locations(tokens);
    // Most statements, and an INSERT of any number of literals: nothing to balance
    // or to refuse, as each JOIN is one of these tokens too.
    if levels < LEFT_DEEP {
        return parse(&mut parser);
    }
    // The current stack if it has the room.
    let stack = STACK_BASE + levels * STACK_PER_LEVEL + joins * STACK_PER_JOIN;
    stacker::maybe_grow(stack, stack, || {
        let mut tree = parse(&mut parser)?;
        match tree.visit(&mut Limits::default()) {
            ControlFlow::Continue(()) => Ok(tree),
            ControlFlow::Break(()) => Err(ParserError::RecursionLimitExceeded),
        }
    })
}

/// What a text's tokens show before the parse: how many may add a level to the
/// tree (operators and keywords), and the most JOINs in one of its statements. An
/// error if there are too many of these, or of what no visitor of the tree shows:
/// `COLUMNS (`, and a run of array dimensions (`[]`, `[3]`), levels of a type.
fn scan(tokens: &[TokenWithSpan]) -> Result<(usize, usize), ParserError> {
    let (mut levels, mut most_joins) = (0, 0);
    let (mut joins, mut columns, mut dimensions) = (0, 0, 0);
    let mut last = Keyword::NoKeyword;
    for token in tokens.iter().map(|t| &t.token) {
        let mut keyword = Keyword::NoKeyword;
        match token {
            Token::Whitespace(_) => continue,
            Token::LBracket | Token::RBracket | Token::Number(..) => {}
            _ => dimensions = 0,
        }
        match token {
            Token::Word(w) => keyword = w.keyword,
            Token::RBracket => dimensions += 1,
            Token::LParen => columns += usize::from(last == Keyword::COLUMNS),
            Token::SemiColon => (joins, columns) = (0, 0),
            Token::Number(..)
            | Token::SingleQuotedString(_)
            | Token::EscapedStringLiteral(_)
            | Token::DollarQuotedString(_)
            | Token::Placeholder(_)
            | Token::Comma
            | Token::Period
            | Token::RParen
            | Token::LBracket => {}
            _ => levels += 1,
        }
        match keyword {
            Keyword::NoKeyword | Keyword::NULL | Keyword::TRUE | Keyword::FALSE => {}
            _ => levels += 1,
        }
        joins += usize::from(keyword == Keyword::JOIN);
        most_joins = most_joins.max(joins);
        last = keyword;
        if joins > MAX_JOINS || columns > MAX_COLUMNS || dimensions > MAX_LEVELS {
            return Err(ParserError::RecursionLimitExceeded);
        }
    }
    Ok((levels, most_joins))
}

/// Balances a tree's chains and stops at the first node past [`MAX_LEVELS`], in
/// one walk: a chain is balanced before the walk goes into it.
#[derive(Default)]
struct Limits {
    /// The way from the root to the node being visited.
    path: Vec<Level>,
}

#[derive(Clone, Default)]
struct Level {
    levels: usize,
    /// The set operations of the queries on the way, each query's longest chain.
    sets: usize,
    /// The node's operator if it is an AND or an OR: an operand of the same one is
    /// a part of its chain, already balanced.
    join: Option<BinaryOperator>,
}

impl Limits {
    fn at(&self) -> Level {
        self.path.last().cloned().unwrap_or_default()
    }

    fn enter(
        &mut self,
        levels: usize,
        sets: usize,
        join: Option<BinaryOperator>,
    ) -> ControlFlow<()> {
        let at = self.at();
        let level = Level {
            levels: at.levels + levels,
            sets: at.sets + sets,
            join,
        };
        let deep = level.levels.max(level.sets) > MAX_LEVELS;
        self.path.push(level);
        match deep {
            true => ControlFlow::Break(()),
            false => ControlFlow::Continue(()),
        }
    }

    fn leave(&mut self) -> ControlFlow<()> {
        self.path.pop();
        ControlFlow::Continue(())
    }
}

impl VisitorMut for Limits {
    type Break = ();

    fn pre_visit_expr(&mut self, expr: &mut Expr) -> ControlFlow<()> {
        let join = match expr {
            Expr::BinaryOp {
                op: op @ (BinaryOperator::And | BinaryOperator::Or),
                ..
            } => Some(op.clone()),
            _ => None,
        };
        if let Some(op) = &join
            && self.at().join != join
        {
            balance_terms(expr, op);
        }
        self.enter(1, 0, join)
    }

    fn post_visit_expr(&mut self, _: &mut Expr) -> ControlFlow<()> {
        self.leave()
    }

    fn pre_visit_table_factor(&mut self, table: &mut TableFactor) -> ControlFlow<()> {
        let levels = match table {
            TableFactor::NestedJoin { .. } => NESTED_JOIN_LEVELS,
            _ => 1,
        };
        self.enter(levels, 0, None)
    }

    fn post_visit_table_factor(&mut self, _: &mut TableFactor) -> ControlFlow<()> {
        self.leave()
    }

    fn pre_visit_query(&mut self, query: &mut Query) -> ControlFlow<()> {
        self.enter(1, set_operations(&mut query.body), None)
    }

    fn post_visit_query(&mut self, _: &mut Query) -> ControlFlow<()> {
        self.leave()
    }
}

/// The longest chain of set operations in a query's body, its long runs of
/// `UNION ALL` balanced; it may stop counting past [`MAX_LEVELS`].
fn set_operations(body: &mut SetExpr) -> usize {
    let mut deepest = 0;
    let mut rest = vec![(body, 0)];
    while let Some((set, above)) = rest.pop() {
        deepest = deepest.max(above);
        if deepest > MAX_LEVELS {
            break;
        }
        if run_length(set) > MAX_LEVELS {
            balance_unions(set);
        }
        if let SetExpr::SetOperation { left, right, .. } = set {
            rest.push((&mut **left, above + 1));
            rest.push((&mut **right, above + 1));
        }
    }
    deepest
}

fn balance_terms(expr: &mut Expr, join: &BinaryOperator) {
    let chain = mem::replace(expr, Expr::value(Value::Null));
    let split = |e: Expr| match e {
        Expr::BinaryOp { left, op, right } if op == *join => Ok((*left, *right)),
        term => Err(term),
    };
    let joined = |left: Expr, right: Expr| Expr::BinaryOp {
        left: Box::new(left),
        op: join.clone(),
        right: Box::new(right),
    };
    if let Some(balanced) = balanced(chain, split, joined) {
        *expr = balanced;
    }
}

fn is_union_all(set: &SetExpr) -> bool {
    matches!(
        set,
        SetExpr::SetOperation {
            op: SetOperator::Union,
            set_quantifier: SetQuantifier::All,
            ..
        }
    )
}

/// The parts of the run of `UNION ALL` that `set` ends, parsed with a level for
/// each.
fn run_length(mut set: &SetExpr) -> usize {
    let mut parts = 1;
    while is_union_all(set)
        && let SetExpr::SetOperation { left, .. } = set
    {
        parts += 1;
        set = left;
    }
    parts
}

fn balance_unions(set: &mut SetExpr) {
    let nothing = SetExpr::Values(Values {
        explicit_row: false,
        value_keyword: false,
        rows: vec![],
    });
    let run = mem::replace(set, nothing);
    let split = |s: SetExpr| match s {
        SetExpr::SetOperation {
            left,
            op: SetOperator::Union,
            set_quantifier: SetQuantifier::All,
            right,
        } => Ok((*left, *right)),
        part => Err(part),
    };
    let joined = |left: SetExpr, right: SetExpr| SetExpr::SetOperation {
        left: Box::new(left),
        op: SetOperator::Union,
        set_quantifier: SetQuantifier::All,
        right: Box::new(right),
    };
    if let Some(balanced) = balanced(run, split, joined) {
        *set = balanced;
    }
}

/// The operands of `chain`, in order, joined left-deep if there are at most
/// [`LEFT_DEEP`], else in left-deep groups of that many, the groups in pairs, then
/// the pairs, until one is left: the shape DataFusion's `conjunction` and
/// `disjunction` give (our fork), of a whole chain and of any part of it, so its
/// optimizer finds nothing to change. `split` gives a node's two sides, or an
/// operand back.
fn balanced<T>(
    chain: T,
    split: impl Fn(T) -> Result<(T, T), T>,
    join: impl Fn(T, T) -> T,
) -> Option<T> {
    let mut rest = vec![chain];
    let mut terms = Vec::new();
    while let Some(next) = rest.pop() {
        match split(next) {
            Ok((left, right)) => rest.extend([right, left]),
            Err(term) => terms.push(term),
        }
    }
    let mut width = LEFT_DEEP;
    while terms.len() > 1 {
        let mut rest = terms.into_iter();
        terms = Vec::new();
        while let Some(first) = rest.next() {
            terms.push(rest.by_ref().take(width - 1).fold(first, &join));
        }
        width = 2;
    }
    terms.pop()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `first` and `terms - 1` times `more`.
    fn chain(first: &str, more: &str, terms: usize) -> String {
        format!("{first}{}", more.repeat(terms - 1))
    }

    fn refused(sql: &str) -> bool {
        parse_statements(sql) == Err(ParserError::RecursionLimitExceeded)
    }

    /// The text of `sql`'s one statement, printed from the tree this parse gives.
    fn printed(sql: &str) -> String {
        parse_statements(sql).unwrap().remove(0).to_string()
    }

    #[test]
    fn a_long_and_or_chain_is_balanced_in_order_and_a_shorter_one_kept() {
        let sql = |terms: usize| {
            let terms: Vec<String> = (0..terms).map(|i| format!("a = {i} AND b = {i}")).collect();
            format!("SELECT * FROM t WHERE {}", terms.join(" OR "))
        };
        // A level for each term would be refused.
        assert_eq!(printed(&sql(20_000)), sql(20_000));

        let sql = sql(LEFT_DEEP);
        let parsed = Parser::parse_sql(&PostgreSqlDialect {}, &sql);
        assert_eq!(parse_statements(&sql), parsed);
    }

    #[test]
    fn a_long_run_of_union_all_is_balanced_in_order_and_a_shorter_one_kept() {
        let run = |parts: usize| {
            let parts: Vec<String> = (0..parts).map(|i| format!("SELECT {i}")).collect();
            parts.join(" UNION ALL ")
        };
        let sql = format!("SELECT 0 UNION {} ORDER BY 1", run(20_000));
        assert_eq!(printed(&sql), sql);

        let sql = run(MAX_LEVELS);
        let parsed = Parser::parse_sql(&PostgreSqlDialect {}, &sql);
        assert_eq!(parse_statements(&sql), parsed);

        // A run takes no levels from its parts, in any place.
        let part = chain("SELECT 1", " + 1", 900);
        let run_of = chain(&part, " UNION ALL SELECT 1", 900);
        assert!(!refused(&format!("{run_of} UNION ALL {part}")));
        // Runs inside runs.
        let nested = format!("SELECT * FROM ({}) AS t", run(600));
        assert!(refused(&format!("{nested} UNION ALL {}", run(600))));
    }

    #[test]
    fn other_chains_past_the_limit_are_refused() {
        // Each link has several tokens that count for the stack: a debug build drops
        // a level in more of it than `STACK_PER_LEVEL`, a release build's.
        for (first, more) in [
            ("SELECT 1", " + 1 * 1 * 1 * 1 * 1 * 1"),
            ("SELECT 'a'", " || (1 * 1 * 1 * 1 * 1 * 1)"),
            ("SELECT 1", "::timestamp with time zone"),
            ("SELECT 1::int", "[]"),
            ("SELECT 1", " UNION SELECT 1 * 1 * 1 * 1 * 1"),
            ("SELECT 1", " INTERSECT ALL SELECT 1 * 1 * 1 * 1"),
        ] {
            assert!(!refused(&chain(first, more, 990)), "990 of {more}");
            // Just past it, and too deep to drop on a thread's stack.
            for terms in [MAX_LEVELS + 2, 50_000] {
                assert!(refused(&chain(first, more, terms)), "{terms} of {more}");
            }
        }
    }

    #[test]
    fn a_long_chain_that_ends_in_a_syntax_error_is_that_error() {
        // The parser drops the tree it has built.
        let sql = format!(
            "{} +",
            chain("SELECT 1", " + 1 * 1 * 1 * 1 * 1 * 1", 50_000)
        );
        assert!(matches!(
            parse_statements(&sql),
            Err(ParserError::ParserError(_))
        ));
    }

    #[test]
    fn joins_waiting_for_their_condition_are_refused_past_the_limit() {
        let joins = |join: &str, n: usize, on: &str| {
            format!("SELECT * FROM t{}{}", join.repeat(n), on.repeat(n))
        };
        // Parsed inside each other, with a condition or without. The JOINs in the
        // subquery only add stack: a debug build parses one in more of it than
        // `STACK_PER_JOIN`, a release build's.
        let table = format!(" JOIN (SELECT 1 FROM t{}) AS x", " CROSS JOIN t".repeat(7));
        for on in ["", " ON true"] {
            assert!(!refused(&joins(&table, 200, on)), "200, then {on}");
            for n in [201, 1_000] {
                assert!(refused(&joins(&table, n, on)), "{n}, then {on}");
            }
        }
        // Each has its condition before the next, whatever its words.
        assert!(!refused(&joins(" JOIN t date ON true", 201, "")));

        let flat = joins(" CROSS JOIN t", 6_000, "");
        assert!(!refused(&format!("{flat}; {flat}")));
        assert!(refused(&joins(" CROSS JOIN t", MAX_JOINS + 1, "")));
    }

    #[test]
    fn nested_columns_are_refused_past_the_limit() {
        let nested = |n: usize| {
            let open = "NESTED '$' COLUMNS (".repeat(n);
            let close = ")".repeat(n);
            format!(
                "SELECT * FROM JSON_TABLE('[]', '$' COLUMNS ({open}a INT PATH '$'{close})) AS t"
            )
        };
        assert!(!refused(&nested(50)));
        assert!(refused(&nested(9_000)));
    }
}
