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
//! - other nesting past [`MAX_LEVELS`], and more than [`MAX_OPEN_JOINS`] JOINs
//!   waiting for their ON, are refused with `RecursionLimitExceeded` (54001);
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

/// The most JOINs at once that wait for their ON or USING (`a JOIN b JOIN c ON ..
/// ON ..`; `a JOIN b ON .. JOIN c ON ..` never has more than one). Parsing one
/// takes about 7 KB of stack and planning it 15 KB, far more than another level.
const MAX_OPEN_JOINS: usize = 200;

/// The longest chain of ANDs or ORs left as sqlparser builds it, a level for each
/// term: an OR evaluates a term on the rows the terms before it leave, so another
/// shape can evaluate, and fail, on other rows. The value is that of DataFusion's
/// `conjunction` in our fork.
const LEFT_DEEP: usize = 100;

/// Stack for each token that may add a level: dropping a level takes about 64
/// bytes in a release build.
const STACK_PER_LEVEL: usize = 128;

/// Stack for the parse itself, with as many joins and `NESTED` as are allowed.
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
    let levels = Scan::levels(&tokens)?;
    let mut parser = Parser::new(&PostgreSqlDialect {}).with_tokens_with_locations(tokens);
    // Most statements, and an INSERT of any number of literals: nothing to balance
    // or to refuse.
    if levels < LEFT_DEEP {
        return parse(&mut parser);
    }
    // The current stack if it has the room.
    let stack = STACK_BASE + levels * STACK_PER_LEVEL;
    stacker::maybe_grow(stack, stack, || {
        let mut tree = parse(&mut parser)?;
        match tree.visit(&mut Limits::default()) {
            ControlFlow::Continue(()) => Ok(tree),
            ControlFlow::Break(()) => Err(ParserError::RecursionLimitExceeded),
        }
    })
}

/// What a text's tokens show before the parse. Where a word may be a name or a
/// keyword, it is read as the one that gives more open joins.
#[derive(Default)]
struct Scan {
    /// The tokens that may add a level to the tree: operators and keywords.
    levels: usize,
    /// The run of array dimensions (`[]`, `[3]`), levels of a type, and the
    /// `COLUMNS (` of JSON_TABLE, one for each NESTED: no visitor shows either.
    dimensions: usize,
    columns: usize,
    /// The JOINs waiting for their ON or USING, here and where each open
    /// parenthesis began: its end ends the joins in it.
    joins: usize,
    groups: Vec<usize>,
    /// What the last token was.
    last: Last,
    /// An OPERATOR's parenthesis is open: its end is no operand's.
    operator: bool,
}

#[derive(Clone, Copy, Default, PartialEq)]
enum Last {
    /// The end of a name or an operand: an ON or a CROSS after it is the keyword.
    Operand,
    /// JOIN, AS or a period: the word after it is a name, even an ON.
    BeforeName,
    /// CROSS or NATURAL: its JOIN waits for nothing.
    NoCondition,
    Columns,
    #[default]
    Other,
}

impl Scan {
    /// The number of tokens that may add a level, or an error if a shape that the
    /// tree's walk can't refuse is too deep.
    fn levels(tokens: &[TokenWithSpan]) -> Result<usize, ParserError> {
        let mut scan = Scan::default();
        for token in tokens.iter().map(|t| &t.token) {
            if matches!(token, Token::Whitespace(_)) {
                continue;
            }
            scan.last = scan.token(token);
            if scan.joins > MAX_OPEN_JOINS || scan.dimensions.max(scan.columns) > MAX_LEVELS {
                return Err(ParserError::RecursionLimitExceeded);
            }
        }
        Ok(scan.levels)
    }

    fn token(&mut self, token: &Token) -> Last {
        if !matches!(token, Token::LBracket | Token::RBracket | Token::Number(..)) {
            self.dimensions = 0;
        }
        match token {
            Token::Word(w) if self.last == Last::BeforeName && w.keyword != Keyword::LATERAL => {
                Last::Operand
            }
            Token::Word(w) => self.keyword(w.keyword),
            Token::Number(..)
            | Token::SingleQuotedString(_)
            | Token::EscapedStringLiteral(_)
            | Token::DollarQuotedString(_)
            | Token::Placeholder(_) => Last::Operand,
            Token::LParen => {
                self.columns += usize::from(self.last == Last::Columns);
                self.groups.push(self.joins);
                Last::Other
            }
            Token::RParen => {
                self.joins = self.groups.pop().unwrap_or(self.joins);
                match mem::take(&mut self.operator) {
                    true => Last::Other,
                    false => Last::Operand,
                }
            }
            Token::RBracket => {
                self.dimensions += 1;
                Last::Operand
            }
            Token::Period => Last::BeforeName,
            Token::Comma | Token::LBracket | Token::SemiColon => Last::Other,
            _ => {
                self.levels += 1;
                Last::Other
            }
        }
    }

    fn keyword(&mut self, keyword: Keyword) -> Last {
        let last = self.last;
        let last = match keyword {
            Keyword::NoKeyword | Keyword::NULL | Keyword::TRUE | Keyword::FALSE | Keyword::END => {
                return Last::Operand;
            }
            Keyword::CROSS | Keyword::NATURAL if last == Last::Operand => Last::NoCondition,
            Keyword::INNER | Keyword::LEFT | Keyword::RIGHT | Keyword::FULL | Keyword::OUTER
                if last == Last::NoCondition =>
            {
                last
            }
            Keyword::JOIN | Keyword::STRAIGHT_JOIN => {
                self.joins += usize::from(last != Last::NoCondition);
                Last::BeforeName
            }
            Keyword::ON | Keyword::USING if last == Last::Operand => {
                let outside = self.groups.last().copied().unwrap_or_default();
                self.joins = outside.max(self.joins.saturating_sub(1));
                Last::Other
            }
            Keyword::AS | Keyword::LATERAL => Last::BeforeName,
            Keyword::COLUMNS => Last::Columns,
            Keyword::OPERATOR => {
                self.operator = true;
                Last::Other
            }
            _ => Last::Other,
        };
        self.levels += 1;
        last
    }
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

    fn enter(&mut self, sets: usize, join: Option<BinaryOperator>) -> ControlFlow<()> {
        let at = self.at();
        let level = Level {
            levels: at.levels + 1,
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
        self.enter(0, join)
    }

    fn post_visit_expr(&mut self, _: &mut Expr) -> ControlFlow<()> {
        self.leave()
    }

    fn pre_visit_table_factor(&mut self, _: &mut TableFactor) -> ControlFlow<()> {
        self.enter(0, None)
    }

    fn post_visit_table_factor(&mut self, _: &mut TableFactor) -> ControlFlow<()> {
        self.leave()
    }

    fn pre_visit_query(&mut self, query: &mut Query) -> ControlFlow<()> {
        self.enter(set_operations(&mut query.body), None)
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
        // Each JOIN has its condition, or needs none, before the next.
        for join in [
            " JOIN t ON true",
            " LEFT OUTER JOIN t AS x ON x.a = 1",
            " FULL JOIN LATERAL (SELECT 1 FROM t JOIN t ON true) AS x USING (a)",
            " JOIN s.join USING (a)",
            " CROSS JOIN t",
            " NATURAL LEFT JOIN t",
        ] {
            assert!(!refused(&joins(join, 300, "")), "300 of {join}");
        }
        assert!(!refused(&joins(" JOIN t", 100, " ON true")));
        // The others are parsed inside each other. An ON that is a name, or another
        // construct's, is no JOIN's condition, nor is a CROSS that is a name.
        for (join, on) in [
            (" JOIN t", ""),
            (" JOIN t", " ON true"),
            (" LEFT JOIN t", " USING (a)"),
            (" JOIN on", ""),
            (" JOIN t AS on", ""),
            (" JOIN s.using", ""),
            (" JOIN \"on\"", ""),
            (" JOIN cross", ""),
            (" JOIN t AS natural", ""),
            (" JOIN (SELECT DISTINCT ON (a) a FROM t) AS x", ""),
            (" JOIN t JOIN t ON on", ""),
            (" JOIN t JOIN t ON a OPERATOR(pg_catalog.=) on", ""),
        ] {
            assert!(refused(&joins(join, 3_000, on)), "3,000 of {join}{on}");
        }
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
