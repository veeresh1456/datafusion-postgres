//! The one parse of SQL text, for this crate and for a server built on it:
//! whatever the text holds, neither the parse nor a later walk of its tree
//! overflows the stack, which would abort the process.
//!
//! sqlparser limits its own recursion, but it builds a chain of operators in a
//! loop, with a level for each term, and its trees are cloned, printed and
//! dropped recursively. So a long text is parsed on a stack sized for it, and
//! in its tree
//! - an AND or OR chain is balanced (`log2(n)` deep, its terms in order; the
//!   grammar of PostgreSQL flattens it), and so is a run of more than
//!   [`MAX_LEVELS`] `UNION ALL`;
//! - any other nesting past [`MAX_LEVELS`] is refused with
//!   `RecursionLimitExceeded` (54001), as ClickHouse's `max_ast_depth` and
//!   DuckDB's `max_expression_depth` do, both 1,000.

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

/// The most levels a statement may have from its root to a leaf. `UNION ALL`s on
/// that way are counted apart, up to as many, so that a long run of them, which
/// is no error at any length, takes no levels from its parts.
pub const MAX_LEVELS: usize = 1000;

/// A level of a chain takes at least two bytes of text (`+1`, `[]`).
const LEVEL_BYTES: usize = 2;

/// Stack for each byte of text: dropping a tree takes about 64 bytes a level in
/// a release build, and a tree has at most a level for each [`LEVEL_BYTES`].
const STACK_PER_BYTE: usize = 64;

/// Stack for the parse itself, besides the chains.
const STACK_BASE: usize = 256 * 1024;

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
    parse_tokens(sql.len(), tokens, parse)
}

/// What `parse` reads from `tokens`, which a text of `bytes` gave.
pub(super) fn parse_tokens<T: VisitMut>(
    bytes: usize,
    tokens: Vec<TokenWithSpan>,
    parse: impl FnOnce(&mut Parser<'_>) -> Result<T, ParserError>,
) -> Result<T, ParserError> {
    let (joins, dimensions) = chains(&tokens);
    if dimensions > MAX_LEVELS {
        return Err(ParserError::RecursionLimitExceeded);
    }
    let mut parser = Parser::new(&PostgreSqlDialect {}).with_tokens_with_locations(tokens);
    // Most statements: too short to be too deep, and a chain of three terms is
    // balanced as it is parsed.
    if joins <= 2 && bytes <= LEVEL_BYTES * MAX_LEVELS {
        return parse(&mut parser);
    }
    // The current stack if it has the room. A tree that is refused, or half
    // built when the parse fails, is dropped in here too.
    let stack = bytes
        .saturating_mul(STACK_PER_BYTE)
        .saturating_add(STACK_BASE);
    stacker::maybe_grow(stack, stack, || {
        let mut tree = parse(&mut parser)?;
        match tree.visit(&mut Limits::default()) {
            ControlFlow::Continue(()) => Ok(tree),
            ControlFlow::Break(()) => Err(ParserError::RecursionLimitExceeded),
        }
    })
}

/// The number of ANDs and ORs in a text, and its longest run of array
/// dimensions (`[]`, `[3]`), each a level of a type that no visitor shows.
fn chains(tokens: &[TokenWithSpan]) -> (usize, usize) {
    let (mut joins, mut run, mut longest) = (0, 0, 0);
    for token in tokens {
        match &token.token {
            Token::RBracket => {
                run += 1;
                longest = longest.max(run);
            }
            Token::LBracket | Token::Number(..) | Token::Whitespace(_) => {}
            Token::Word(w) => {
                run = 0;
                joins += usize::from(matches!(w.keyword, Keyword::AND | Keyword::OR));
            }
            _ => run = 0,
        }
    }
    (joins, longest)
}

/// Balances a tree's chains and stops at the first node past [`MAX_LEVELS`], in
/// one walk: a chain is balanced before the walk goes into it.
#[derive(Default)]
struct Limits {
    /// The way from the root to the node being visited.
    path: Vec<Level>,
    /// The bodies of the queries on it that are set operations, visited part by
    /// part and taken out meanwhile.
    bodies: Vec<Option<Box<SetExpr>>>,
}

#[derive(Clone, Default)]
struct Level {
    levels: usize,
    unions: usize,
    /// The node's operator if it is an AND or an OR: an operand of the same one is
    /// a part of its chain, already balanced.
    join: Option<BinaryOperator>,
}

impl Limits {
    fn at(&self) -> Level {
        self.path.last().cloned().unwrap_or_default()
    }

    fn enter(&mut self, level: Level) -> ControlFlow<()> {
        let deep = level.levels.max(level.unions) > MAX_LEVELS;
        self.path.push(level);
        match deep {
            true => ControlFlow::Break(()),
            false => ControlFlow::Continue(()),
        }
    }

    fn below(&mut self, join: Option<BinaryOperator>) -> ControlFlow<()> {
        let at = self.at();
        self.enter(Level {
            levels: at.levels + 1,
            unions: at.unions,
            join,
        })
    }

    fn leave(&mut self) -> ControlFlow<()> {
        self.path.pop();
        ControlFlow::Continue(())
    }

    /// Visits the parts of a query's body, each at its own depth.
    fn parts(&mut self, body: &mut SetExpr) -> ControlFlow<()> {
        let mut todo = vec![(body, self.at(), false)];
        while let Some((set, mut at, in_run)) = todo.pop() {
            let all = is_union_all(set);
            if all && !in_run && run_length(set) > MAX_LEVELS {
                balance_unions(set);
            }
            match set {
                SetExpr::SetOperation { left, right, .. } => {
                    match all {
                        true => at.unions += 1,
                        false => at.levels += 1,
                    }
                    todo.push((&mut **right, at.clone(), all));
                    todo.push((&mut **left, at, all));
                }
                part => {
                    self.enter(at)?;
                    part.visit(self)?;
                    self.leave()?;
                }
            }
        }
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
        self.below(join)
    }

    fn post_visit_expr(&mut self, _: &mut Expr) -> ControlFlow<()> {
        self.leave()
    }

    fn pre_visit_table_factor(&mut self, _: &mut TableFactor) -> ControlFlow<()> {
        self.below(None)
    }

    fn post_visit_table_factor(&mut self, _: &mut TableFactor) -> ControlFlow<()> {
        self.leave()
    }

    fn pre_visit_query(&mut self, query: &mut Query) -> ControlFlow<()> {
        self.below(None)?;
        let set = matches!(*query.body, SetExpr::SetOperation { .. });
        let body = set.then(|| mem::replace(&mut query.body, Box::new(no_rows())));
        self.bodies.push(body);
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, query: &mut Query) -> ControlFlow<()> {
        if let Some(Some(mut body)) = self.bodies.pop() {
            self.parts(&mut body)?;
            query.body = body;
        }
        self.leave()
    }
}

/// Stands for a body taken out of its query.
fn no_rows() -> SetExpr {
    SetExpr::Values(Values {
        explicit_row: false,
        value_keyword: false,
        rows: vec![],
    })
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
    let run = mem::replace(set, no_rows());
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

/// The operands of `chain`, in order, joined in pairs, then the pairs, until one
/// is left: the shape DataFusion's `conjunction` and `disjunction` give (our
/// fork), so its optimizer finds nothing to change in it. `split` gives a node's
/// two sides, or an operand back.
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
    while terms.len() > 1 {
        let mut joined = Vec::with_capacity(terms.len().div_ceil(2));
        let mut rest = terms.into_iter();
        while let Some(left) = rest.next() {
            joined.push(match rest.next() {
                Some(right) => join(left, right),
                None => left,
            });
        }
        terms = joined;
    }
    terms.pop()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `first` and `terms - 1` times `more`, padded: a debug build drops a level in
    /// more stack than the release build `STACK_PER_BYTE` is for.
    fn chain(first: &str, more: &str, terms: usize) -> String {
        format!("{first}{}", format!("{more:>24}").repeat(terms - 1))
    }

    fn refused(sql: &str) -> bool {
        parse_statements(sql) == Err(ParserError::RecursionLimitExceeded)
    }

    /// The text of `sql`'s one statement, printed from the tree this parse gives.
    fn printed(sql: &str) -> String {
        parse_statements(sql).unwrap().remove(0).to_string()
    }

    #[test]
    fn long_and_or_chains_are_balanced_in_order() {
        let terms: Vec<String> = (0..20_000)
            .map(|i| format!("a = {i} AND b = {i}"))
            .collect();
        let sql = format!("SELECT * FROM t WHERE {}", terms.join(" OR "));
        // A level for each term would be refused.
        assert_eq!(printed(&sql), sql);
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

        // The first part of a run is its deepest: its own levels are counted apart.
        let part = chain("SELECT 1", " + 1", 600);
        assert!(!refused(&chain(&part, " UNION ALL SELECT 1", 900)));
        // Runs inside runs.
        let nested = format!("SELECT * FROM ({}) AS t", run(600));
        assert!(refused(&format!("{nested} UNION ALL {}", run(600))));
    }

    #[test]
    fn other_chains_past_the_limit_are_refused() {
        for (first, more) in [
            ("SELECT 1", " + 1"),
            ("SELECT 'a'", " || 'a'"),
            ("SELECT 1", "::int"),
            ("SELECT 1::int", "[]"),
            ("SELECT 1", " UNION SELECT 1"),
            ("SELECT 1", " INTERSECT ALL SELECT 1"),
        ] {
            assert!(!refused(&chain(first, more, 900)), "900 of {more}");
            // Just past it, and too deep to drop on a thread's stack.
            for terms in [MAX_LEVELS + 2, 50_000] {
                assert!(refused(&chain(first, more, terms)), "{terms} of {more}");
            }
        }
    }

    #[test]
    fn a_long_chain_that_ends_in_a_syntax_error_is_that_error() {
        // The parser drops the tree it has built.
        let sql = format!("{} +", chain("SELECT 1", " + 1", 50_000));
        assert!(matches!(
            parse_statements(&sql),
            Err(ParserError::ParserError(_))
        ));
    }
}
