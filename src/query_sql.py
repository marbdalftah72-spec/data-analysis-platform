"""A pure-stdlib SQL-like query engine over list-of-dicts tables.

This module implements, from scratch (no ``sqlite3``, no third-party code):

* a tokenizer (keywords, identifiers, quoted identifiers, numbers, strings,
  operators, ``--`` line comments and ``/* ... */`` block comments),
* a recursive-descent parser producing a typed AST, and
* a tree-walking executor that runs queries against in-memory tables, where
  each table is a ``list[dict]`` (one dict per row, column name -> value).

Supported SQL surface
---------------------
``SELECT [DISTINCT] ... FROM ... [JOIN ... ON ...] [WHERE ...]
[GROUP BY ...] [HAVING ...] [ORDER BY ...] [LIMIT n] [OFFSET n]``

* Joins: ``[INNER] JOIN``, ``LEFT [OUTER] JOIN``, ``RIGHT [OUTER] JOIN``,
  ``FULL [OUTER] JOIN``, ``CROSS JOIN`` and comma (cross) joins.  Self-joins
  work when each occurrence gets its own alias.
* Expressions: arithmetic (``+ - * / %``), string concatenation (``||``),
  comparison (``= <> != < <= > >=``), ``AND`` / ``OR`` / ``NOT`` with proper
  three-valued NULL logic, ``[NOT] IN`` (list or subquery),
  ``[NOT] BETWEEN``, ``[NOT] LIKE`` / ``ILIKE``, ``IS [NOT] NULL``,
  ``IS [NOT] TRUE/FALSE``, ``CASE WHEN ... THEN ... ELSE ... END`` (both the
  searched and the simple form), ``CAST(x AS INT|FLOAT|TEXT|BOOL)``,
  ``EXISTS (SELECT ...)`` and scalar subqueries ``(SELECT ...)``.
  Subqueries may be correlated: an inner query can reference columns of an
  enclosing query's tables.
* Aggregates: ``COUNT`` (including ``COUNT(*)`` and ``COUNT(DISTINCT x)``),
  ``SUM``, ``AVG``, ``MIN``, ``MAX``, ``STRING_AGG`` / ``GROUP_CONCAT``,
  ``MEDIAN``, ``STDDEV`` / ``STDDEV_POP``, ``VARIANCE`` / ``VARIANCE_POP``,
  ``BOOL_AND`` / ``EVERY``, ``BOOL_OR``.  ``DISTINCT`` is accepted inside
  any aggregate.
* Scalar functions: ``UPPER LOWER INITCAP TRIM LTRIM RTRIM LENGTH
  CHAR_LENGTH ABS CEIL CEILING FLOOR ROUND SQRT POWER MOD SIGN TRUNC
  COALESCE NULLIF IIF CONCAT SUBSTRING SUBSTR REPLACE LEFT RIGHT REPEAT
  REVERSE GREATEST LEAST YEAR MONTH DAY EXTRACT TYPEOF``.
* Set operations: ``UNION [ALL]``, ``INTERSECT``, ``EXCEPT`` with a trailing
  ``ORDER BY`` / ``LIMIT`` / ``OFFSET`` over the combined result.
* Derived tables: ``FROM (SELECT ...) AS alias``.
* Simple DML/DDL over the same tables: ``INSERT INTO ... VALUES ...``,
  ``INSERT INTO ... SELECT ...``, ``UPDATE ... SET ... [WHERE ...]``,
  ``DELETE FROM ... [WHERE ...]``, ``CREATE TABLE``, ``DROP TABLE``.
  DML/DDL statements return the number of affected rows (``int``);
  ``SELECT`` statements return ``list[dict]``.

Semantics worth knowing
-----------------------
* Table and column names are matched case-insensitively; output keys keep
  the spelling used in the query (or the table's own spelling for ``*``).
* A missing key in a row dict reads as ``NULL`` (rows may be sparse).
* ``NULL`` propagates through arithmetic/comparison and follows SQL
  three-valued logic in ``AND``/``OR``/``NOT``/``IN``/``BETWEEN``.
  Division (or modulo) by zero yields ``NULL`` rather than raising.
* Comparisons between incompatible types (e.g. ``age = '30'``) raise
  :class:`ExecutionError`; use ``CAST`` to convert explicitly.  ``WHERE`` /
  ``HAVING`` / ``ON`` conditions must be boolean or ``NULL``.
* Grouping is strict, as in standard SQL: in a grouped/aggregate query,
  every column referenced outside an aggregate must appear in ``GROUP BY``
  (or the whole expression must be a grouping expression).
* ``ORDER BY`` defaults to ``NULLS LAST`` for ``ASC`` and ``NULLS FIRST``
  for ``DESC`` (PostgreSQL convention); both can be overridden explicitly.
  An ``ORDER BY`` term may be an output alias or a 1-based ordinal.
* Duplicate output column names are disambiguated with ``_2``, ``_3`` ...
  suffixes because rows are dicts.
* Joins are nested-loop joins: correct for any ``ON`` predicate, O(n*m).
  This is a query layer for analysis-sized tables, not a database server.

Quick start
-----------
>>> tables = {"users": [{"id": 1, "name": "Ada", "age": 36},
...                     {"id": 2, "name": "Bo", "age": 17}]}
>>> execute_query("SELECT name FROM users WHERE age >= 18", tables)
[{'name': 'Ada'}]
>>> engine = QueryEngine(tables)
>>> engine.execute("SELECT COUNT(*) AS n FROM users")
[{'n': 2}]
"""

from __future__ import annotations

import copy
import datetime
import math
import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from functools import cmp_to_key
from typing import Any, Iterable, Optional, Sequence

__all__ = [
    "SQLError",
    "TokenizeError",
    "ParseError",
    "ExecutionError",
    "Token",
    "tokenize",
    "parse",
    "format_expression",
    "Table",
    "Database",
    "QueryEngine",
    "SQLQueryEngine",
    "execute_query",
    "run_query",
    "AGGREGATE_FUNCTIONS",
    "SCALAR_FUNCTIONS",
]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class SQLError(Exception):
    """Base class for every error raised by this module."""


class TokenizeError(SQLError):
    """The SQL text could not be split into tokens."""

    def __init__(self, message: str, line: int = 1, column: int = 1) -> None:
        self.line = line
        self.column = column
        super().__init__(f"{message} (line {line}, column {column})")


class ParseError(SQLError):
    """The token stream does not form a valid statement."""

    def __init__(self, message: str, line: int = 1, column: int = 1) -> None:
        self.line = line
        self.column = column
        super().__init__(f"{message} (line {line}, column {column})")


class ExecutionError(SQLError):
    """A syntactically valid statement failed while running."""


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

KEYWORDS = frozenset(
    """
    SELECT DISTINCT ALL FROM WHERE GROUP BY HAVING ORDER ASC DESC NULLS
    FIRST LAST LIMIT OFFSET AS ON JOIN INNER LEFT RIGHT FULL OUTER CROSS
    AND OR NOT IN BETWEEN LIKE ILIKE IS NULL TRUE FALSE CASE WHEN THEN ELSE
    END CAST EXISTS UNION INTERSECT EXCEPT INSERT INTO VALUES UPDATE SET
    DELETE CREATE TABLE DROP IF EXISTS INT INTEGER FLOAT REAL DOUBLE TEXT
    VARCHAR BOOLEAN BOOL DATE TIMESTAMP EXTRACT YEAR MONTH DAY
    """.split()
)

# Multi-character operators must be tried before their single-char prefixes.
_MULTI_OPS = ("<=", ">=", "<>", "!=", "||")
_SINGLE_OPS = frozenset("=<>+-*/%")
_PUNCT = frozenset("(),.;?")


@dataclass(frozen=True)
class Token:
    """One lexical token. ``kind`` is KEYWORD/IDENT/NUMBER/STRING/OP/PUNCT/EOF."""

    kind: str
    value: Any
    line: int
    column: int

    def describe(self) -> str:
        if self.kind == "EOF":
            return "end of input"
        if self.kind == "STRING":
            return f"string {self.value!r}"
        return repr(self.value)


_NUMBER_RE = re.compile(r"(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_IDENT_START = re.compile(r"[A-Za-z_]")
_IDENT_PART = re.compile(r"[A-Za-z0-9_$]")


def tokenize(sql: str) -> list[Token]:
    """Split *sql* into tokens, ending with a single EOF token.

    Keywords are upper-cased; identifiers keep their original spelling.
    String literals use single quotes (``''`` escapes a quote).  Identifiers
    may be quoted with double quotes, backticks or square brackets.
    """
    if not isinstance(sql, str):
        raise TokenizeError(f"SQL must be a string, got {type(sql).__name__}")
    tokens: list[Token] = []
    i, line, col, n = 0, 1, 1, len(sql)

    def advance(count: int = 1) -> None:
        nonlocal i, line, col
        for _ in range(count):
            if i < n and sql[i] == "\n":
                line, col = line + 1, 1
            else:
                col += 1
            i += 1

    while i < n:
        ch = sql[i]
        start_line, start_col = line, col
        if ch.isspace():
            advance()
            continue
        # Comments: -- to end of line, /* ... */ block (non-nesting).
        if sql.startswith("--", i):
            while i < n and sql[i] != "\n":
                advance()
            continue
        if sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            if end == -1:
                raise TokenizeError("unterminated /* comment", start_line, start_col)
            advance(end + 2 - i)
            continue
        # String literal.
        if ch == "'":
            advance()
            buf: list[str] = []
            while True:
                if i >= n:
                    raise TokenizeError("unterminated string literal",
                                        start_line, start_col)
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        buf.append("'")
                        advance(2)
                        continue
                    advance()
                    break
                buf.append(sql[i])
                advance()
            tokens.append(Token("STRING", "".join(buf), start_line, start_col))
            continue
        # Quoted identifier: "name", `name` or [name].
        if ch in ('"', "`", "["):
            closer = "]" if ch == "[" else ch
            advance()
            buf = []
            while True:
                if i >= n:
                    raise TokenizeError("unterminated quoted identifier",
                                        start_line, start_col)
                if sql[i] == closer:
                    if closer != "]" and i + 1 < n and sql[i + 1] == closer:
                        buf.append(closer)
                        advance(2)
                        continue
                    advance()
                    break
                buf.append(sql[i])
                advance()
            if not buf:
                raise TokenizeError("empty quoted identifier",
                                    start_line, start_col)
            tokens.append(Token("IDENT", "".join(buf), start_line, start_col))
            continue
        # Number literal (a leading '.' only counts if a digit follows).
        if ch.isdigit() or (ch == "." and i + 1 < n and sql[i + 1].isdigit()):
            match = _NUMBER_RE.match(sql, i)
            assert match is not None
            text = match.group(0)
            advance(len(text))
            value: Any = float(text) if any(c in text for c in ".eE") else int(text)
            tokens.append(Token("NUMBER", value, start_line, start_col))
            continue
        # Identifier or keyword.
        if _IDENT_START.match(ch):
            j = i
            while j < n and _IDENT_PART.match(sql[j]):
                j += 1
            word = sql[i:j]
            advance(j - i)
            upper = word.upper()
            if upper in KEYWORDS:
                tokens.append(Token("KEYWORD", upper, start_line, start_col))
            else:
                tokens.append(Token("IDENT", word, start_line, start_col))
            continue
        # Operators and punctuation.
        matched = next((op for op in _MULTI_OPS if sql.startswith(op, i)), None)
        if matched is not None:
            advance(len(matched))
            tokens.append(Token("OP", matched, start_line, start_col))
            continue
        if ch in _SINGLE_OPS:
            advance()
            tokens.append(Token("OP", ch, start_line, start_col))
            continue
        if ch in _PUNCT:
            advance()
            tokens.append(Token("PUNCT", ch, start_line, start_col))
            continue
        raise TokenizeError(f"unexpected character {ch!r}", start_line, start_col)

    tokens.append(Token("EOF", None, line, col))
    return tokens


# ---------------------------------------------------------------------------
# AST nodes
# ---------------------------------------------------------------------------


@dataclass
class Literal:
    value: Any


@dataclass
class Parameter:
    index: int  # 0-based position of a '?' placeholder


@dataclass
class ColumnRef:
    name: str
    table: Optional[str] = None  # qualifier (table alias), if written


@dataclass
class Star:
    table: Optional[str] = None  # None for bare *, else alias.*


@dataclass
class BinaryOp:
    op: str
    left: Any
    right: Any


@dataclass
class UnaryOp:
    op: str  # '-', '+' or 'NOT'
    operand: Any


@dataclass
class FuncCall:
    name: str  # upper-cased
    args: list = field(default_factory=list)
    distinct: bool = False
    star: bool = False  # COUNT(*)


@dataclass
class CaseExpr:
    # (condition, result) pairs; for the simple form conditions are already
    # rewritten to `operand = value` comparisons by the parser.
    whens: list
    else_expr: Any = None


@dataclass
class CastExpr:
    expr: Any
    type_name: str


@dataclass
class InExpr:
    expr: Any
    items: Optional[list] = None      # literal/expression list form
    subquery: Any = None              # SELECT form
    negated: bool = False


@dataclass
class BetweenExpr:
    expr: Any
    low: Any
    high: Any
    negated: bool = False


@dataclass
class LikeExpr:
    expr: Any
    pattern: Any
    negated: bool = False
    case_insensitive: bool = False


@dataclass
class IsExpr:
    expr: Any
    kind: str  # 'NULL', 'TRUE' or 'FALSE'
    negated: bool = False


@dataclass
class ExistsExpr:
    subquery: Any


@dataclass
class SubqueryExpr:
    subquery: Any


@dataclass
class SelectItem:
    expr: Any  # expression or Star
    alias: Optional[str] = None


@dataclass
class TableRef:
    name: Optional[str] = None        # base table name
    subquery: Any = None              # derived table query
    alias: Optional[str] = None


@dataclass
class JoinClause:
    kind: str  # 'INNER', 'LEFT', 'RIGHT', 'FULL', 'CROSS'
    table: TableRef
    on: Any = None


@dataclass
class OrderTerm:
    expr: Any
    descending: bool = False
    nulls_first: Optional[bool] = None  # None = dialect default


@dataclass
class SelectQuery:
    items: list
    distinct: bool = False
    from_table: Optional[TableRef] = None
    joins: list = field(default_factory=list)
    where: Any = None
    group_by: list = field(default_factory=list)
    having: Any = None
    order_by: list = field(default_factory=list)
    limit: Optional[int] = None
    offset: int = 0


@dataclass
class SetOperation:
    op: str  # 'UNION', 'INTERSECT', 'EXCEPT'
    left: Any
    right: Any
    all: bool = False
    order_by: list = field(default_factory=list)
    limit: Optional[int] = None
    offset: int = 0


@dataclass
class InsertStatement:
    table: str
    columns: Optional[list]
    rows: Optional[list] = None       # list of expression lists (VALUES)
    select: Any = None                # INSERT ... SELECT form


@dataclass
class UpdateStatement:
    table: str
    alias: Optional[str]
    assignments: list                 # [(column, expr), ...]
    where: Any = None


@dataclass
class DeleteStatement:
    table: str
    where: Any = None


@dataclass
class CreateTableStatement:
    table: str
    columns: list
    if_not_exists: bool = False


@dataclass
class DropTableStatement:
    table: str
    if_exists: bool = False


# ---------------------------------------------------------------------------
# Parser (recursive descent)
# ---------------------------------------------------------------------------
#
# Precedence, loosest first:
#   OR  <  AND  <  NOT  <  comparison (=, IN, BETWEEN, LIKE, IS)
#       <  additive (+, -, ||)  <  multiplicative (*, /, %)
#       <  unary +/-
#       <  primary (literal, column, function, CASE, CAST, subquery, parens)


class Parser:
    """Turn a token list into a statement AST.  See :func:`parse`."""

    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.parameter_count = 0

    # -- token stream helpers ------------------------------------------------

    @property
    def current(self) -> Token:
        return self.tokens[self.pos]

    def peek(self, ahead: int = 1) -> Token:
        index = min(self.pos + ahead, len(self.tokens) - 1)
        return self.tokens[index]

    def advance(self) -> Token:
        token = self.current
        if token.kind != "EOF":
            self.pos += 1
        return token

    def error(self, message: str, token: Optional[Token] = None) -> ParseError:
        token = token or self.current
        return ParseError(message, token.line, token.column)

    def at_keyword(self, *words: str) -> bool:
        return self.current.kind == "KEYWORD" and self.current.value in words

    def accept_keyword(self, *words: str) -> Optional[str]:
        if self.at_keyword(*words):
            return self.advance().value
        return None

    def expect_keyword(self, word: str) -> Token:
        if not self.at_keyword(word):
            raise self.error(
                f"expected {word}, found {self.current.describe()}")
        return self.advance()

    def at_punct(self, *marks: str) -> bool:
        return self.current.kind == "PUNCT" and self.current.value in marks

    def accept_punct(self, *marks: str) -> Optional[str]:
        if self.at_punct(*marks):
            return self.advance().value
        return None

    def expect_punct(self, mark: str) -> Token:
        if not self.at_punct(mark):
            raise self.error(
                f"expected {mark!r}, found {self.current.describe()}")
        return self.advance()

    def at_op(self, *ops: str) -> bool:
        return self.current.kind == "OP" and self.current.value in ops

    def accept_op(self, *ops: str) -> Optional[str]:
        if self.at_op(*ops):
            return self.advance().value
        return None

    def expect_identifier(self, what: str = "identifier") -> str:
        # Some keywords double as plausible column names (year, month, day,
        # date, text...).  Accept them as identifiers where a name is
        # expected and they are not starting a clause.
        if self.current.kind == "IDENT":
            return self.advance().value
        if self.current.kind == "KEYWORD" and self.current.value in _NAME_KEYWORDS:
            return self.advance().value.lower()
        raise self.error(f"expected {what}, found {self.current.describe()}")

    # -- entry point -----------------------------------------------------------

    def parse_statement(self) -> Any:
        statement = self.parse_one_statement()
        self.accept_punct(";")
        if self.current.kind != "EOF":
            raise self.error(
                f"unexpected {self.current.describe()} after end of statement")
        return statement

    def parse_one_statement(self) -> Any:
        if self.at_keyword("SELECT") or self.at_punct("("):
            statement = self.parse_query()
        elif self.at_keyword("INSERT"):
            statement = self.parse_insert()
        elif self.at_keyword("UPDATE"):
            statement = self.parse_update()
        elif self.at_keyword("DELETE"):
            statement = self.parse_delete()
        elif self.at_keyword("CREATE"):
            statement = self.parse_create()
        elif self.at_keyword("DROP"):
            statement = self.parse_drop()
        else:
            raise self.error(
                "expected a SELECT, INSERT, UPDATE, DELETE, CREATE or DROP "
                f"statement, found {self.current.describe()}")
        return statement

    # -- queries ---------------------------------------------------------------

    def parse_query(self) -> Any:
        """Parse a SELECT, possibly combined with set operations."""
        left = self.parse_select_core()
        if not self.at_keyword("UNION", "INTERSECT", "EXCEPT"):
            self.parse_trailing(left)
            return left
        while self.at_keyword("UNION", "INTERSECT", "EXCEPT"):
            op = self.advance().value
            take_all = bool(self.accept_keyword("ALL"))
            if op != "UNION" and take_all:
                raise self.error(f"{op} ALL is not supported")
            self.accept_keyword("DISTINCT")
            right = self.parse_select_core()
            left = SetOperation(op=op, left=left, right=right, all=take_all)
        self.parse_trailing(left)
        return left

    def parse_select_core(self) -> SelectQuery:
        """Parse SELECT ... up to (but excluding) ORDER BY / LIMIT / OFFSET."""
        if self.at_punct("("):
            # Parenthesized query used as a set-operation operand: only a
            # plain SELECT core is allowed inside.
            self.advance()
            inner = self.parse_select_core()
            self.expect_punct(")")
            return inner
        self.expect_keyword("SELECT")
        distinct = False
        if self.accept_keyword("DISTINCT"):
            distinct = True
        else:
            self.accept_keyword("ALL")
        items = self.parse_select_list()
        query = SelectQuery(items=items, distinct=distinct)
        if self.accept_keyword("FROM"):
            query.from_table = self.parse_table_ref()
            query.joins = self.parse_joins()
        if self.accept_keyword("WHERE"):
            query.where = self.parse_expression()
        if self.accept_keyword("GROUP"):
            self.expect_keyword("BY")
            query.group_by = self.parse_expression_list()
        if self.accept_keyword("HAVING"):
            query.having = self.parse_expression()
        return query

    def parse_trailing(self, query: Any) -> None:
        """Attach ORDER BY / LIMIT / OFFSET to a query or set operation."""
        if self.accept_keyword("ORDER"):
            self.expect_keyword("BY")
            query.order_by = self.parse_order_list()
        if self.accept_keyword("LIMIT"):
            query.limit = self.parse_limit_value()
        if self.accept_keyword("OFFSET"):
            query.offset = self.parse_limit_value(allow_all=False)

    def parse_limit_value(self, allow_all: bool = True) -> Optional[int]:
        if allow_all and self.accept_keyword("ALL"):
            return None
        token = self.current
        if token.kind == "NUMBER" and isinstance(token.value, int):
            self.advance()
            if token.value < 0:
                raise self.error("LIMIT/OFFSET must not be negative", token)
            return token.value
        raise self.error(
            f"expected a non-negative integer, found {token.describe()}")

    def parse_select_list(self) -> list:
        items = [self.parse_select_item()]
        while self.accept_punct(","):
            items.append(self.parse_select_item())
        return items

    def parse_select_item(self) -> SelectItem:
        if self.at_op("*"):
            self.advance()
            return SelectItem(Star())
        # alias.*  -- two-token lookahead so `a * b` still parses as product.
        if (self.current.kind == "IDENT" and self.peek().kind == "PUNCT"
                and self.peek().value == "."
                and self.peek(2).kind == "OP" and self.peek(2).value == "*"):
            table = self.advance().value
            self.advance()  # '.'
            self.advance()  # '*'
            return SelectItem(Star(table=table))
        expr = self.parse_expression()
        alias = self.parse_optional_alias()
        return SelectItem(expr, alias)

    def parse_optional_alias(self) -> Optional[str]:
        if self.accept_keyword("AS"):
            return self.expect_identifier("alias")
        if self.current.kind == "IDENT":
            return self.advance().value
        if (self.current.kind == "KEYWORD"
                and self.current.value in _NAME_KEYWORDS
                and self.peek().kind in ("PUNCT", "EOF", "KEYWORD")):
            # e.g. SELECT x year FROM ... is too ambiguous; only accept a
            # bare name-keyword alias when a clause boundary follows.
            return self.advance().value.lower()
        return None

    def parse_table_ref(self) -> TableRef:
        if self.at_punct("("):
            self.advance()
            subquery = self.parse_query()
            self.expect_punct(")")
            alias = self.parse_optional_alias()
            if alias is None:
                raise self.error("a derived table (subquery in FROM) "
                                 "requires an alias")
            return TableRef(subquery=subquery, alias=alias)
        name = self.expect_identifier("table name")
        alias = self.parse_optional_alias()
        return TableRef(name=name, alias=alias)

    def parse_joins(self) -> list:
        joins: list = []
        while True:
            if self.accept_punct(","):
                joins.append(JoinClause("CROSS", self.parse_table_ref()))
                continue
            kind = None
            if self.accept_keyword("JOIN") or (
                    self.accept_keyword("INNER") and self.expect_keyword("JOIN")):
                kind = "INNER"
            elif self.accept_keyword("LEFT"):
                self.accept_keyword("OUTER")
                self.expect_keyword("JOIN")
                kind = "LEFT"
            elif self.accept_keyword("RIGHT"):
                self.accept_keyword("OUTER")
                self.expect_keyword("JOIN")
                kind = "RIGHT"
            elif self.accept_keyword("FULL"):
                self.accept_keyword("OUTER")
                self.expect_keyword("JOIN")
                kind = "FULL"
            elif self.accept_keyword("CROSS"):
                self.expect_keyword("JOIN")
                kind = "CROSS"
            if kind is None:
                return joins
            table = self.parse_table_ref()
            on = None
            if kind == "CROSS":
                if self.at_keyword("ON"):
                    raise self.error("CROSS JOIN does not take an ON clause")
            else:
                self.expect_keyword("ON")
                on = self.parse_expression()
            joins.append(JoinClause(kind, table, on))

    def parse_order_list(self) -> list:
        terms = [self.parse_order_term()]
        while self.accept_punct(","):
            terms.append(self.parse_order_term())
        return terms

    def parse_order_term(self) -> OrderTerm:
        expr = self.parse_expression()
        descending = False
        if self.accept_keyword("DESC"):
            descending = True
        else:
            self.accept_keyword("ASC")
        nulls_first = None
        if self.accept_keyword("NULLS"):
            if self.accept_keyword("FIRST"):
                nulls_first = True
            elif self.accept_keyword("LAST"):
                nulls_first = False
            else:
                raise self.error("expected FIRST or LAST after NULLS")
        return OrderTerm(expr, descending, nulls_first)

    def parse_expression_list(self) -> list:
        exprs = [self.parse_expression()]
        while self.accept_punct(","):
            exprs.append(self.parse_expression())
        return exprs

    # -- DML / DDL ---------------------------------------------------------------

    def parse_insert(self) -> InsertStatement:
        self.expect_keyword("INSERT")
        self.expect_keyword("INTO")
        table = self.expect_identifier("table name")
        columns = None
        if self.accept_punct("("):
            columns = [self.expect_identifier("column name")]
            while self.accept_punct(","):
                columns.append(self.expect_identifier("column name"))
            self.expect_punct(")")
        if self.accept_keyword("VALUES"):
            rows = []
            while True:
                self.expect_punct("(")
                rows.append(self.parse_expression_list())
                self.expect_punct(")")
                if not self.accept_punct(","):
                    break
            return InsertStatement(table, columns, rows=rows)
        if self.at_keyword("SELECT") or self.at_punct("("):
            return InsertStatement(table, columns, select=self.parse_query())
        raise self.error("expected VALUES or SELECT in INSERT")

    def parse_update(self) -> UpdateStatement:
        self.expect_keyword("UPDATE")
        table = self.expect_identifier("table name")
        alias = self.parse_optional_alias()
        self.expect_keyword("SET")
        assignments = []
        while True:
            column = self.expect_identifier("column name")
            if not self.accept_op("="):
                raise self.error("expected '=' in SET assignment")
            assignments.append((column, self.parse_expression()))
            if not self.accept_punct(","):
                break
        where = None
        if self.accept_keyword("WHERE"):
            where = self.parse_expression()
        return UpdateStatement(table, alias, assignments, where)

    def parse_delete(self) -> DeleteStatement:
        self.expect_keyword("DELETE")
        self.expect_keyword("FROM")
        table = self.expect_identifier("table name")
        where = None
        if self.accept_keyword("WHERE"):
            where = self.parse_expression()
        return DeleteStatement(table, where)

    def parse_create(self) -> CreateTableStatement:
        self.expect_keyword("CREATE")
        self.expect_keyword("TABLE")
        if_not_exists = False
        if self.accept_keyword("IF"):
            self.expect_keyword("NOT")
            self.expect_keyword("EXISTS")
            if_not_exists = True
        table = self.expect_identifier("table name")
        self.expect_punct("(")
        columns = []
        while True:
            if self.current.kind == "IDENT" and \
                    self.current.value.upper() in (
                        "PRIMARY", "FOREIGN", "CONSTRAINT", "CHECK") or (
                    self.current.kind == "IDENT"
                    and self.current.value.upper() == "UNIQUE"
                    and self.peek().kind == "PUNCT"
                    and self.peek().value == "("):
                self._skip_table_constraint()
            else:
                columns.append(self.expect_identifier("column name"))
                # Skip an optional type name and simple column constraints
                # (e.g. `id INT PRIMARY KEY`, `name VARCHAR(50) NOT NULL`):
                # types are advisory in a list-of-dicts store.
                self._skip_column_type()
            if not self.accept_punct(","):
                break
        self.expect_punct(")")
        return CreateTableStatement(table, columns, if_not_exists)

    def _skip_table_constraint(self) -> None:
        """Skip PRIMARY KEY (...) / FOREIGN KEY ... / CHECK (...) etc."""
        depth = 0
        while self.current.kind != "EOF":
            if depth == 0 and self.at_punct(",", ")"):
                return
            if self.at_punct("("):
                depth += 1
            elif self.at_punct(")"):
                depth -= 1
            self.advance()

    def _skip_column_type(self) -> None:
        while True:
            if self.current.kind == "KEYWORD" and self.current.value in _TYPE_WORDS:
                self.advance()
                if self.accept_punct("("):  # VARCHAR(50), DECIMAL(10, 2)
                    depth = 1
                    while depth and self.current.kind != "EOF":
                        if self.at_punct("("):
                            depth += 1
                        elif self.at_punct(")"):
                            depth -= 1
                        self.advance()
                continue
            if self.current.kind == "IDENT" and self.current.value.upper() in (
                    "PRIMARY", "KEY", "NOT", "UNIQUE", "DEFAULT", "REFERENCES",
                    "CHECK", "AUTOINCREMENT", "AUTO_INCREMENT"):
                word = self.advance().value.upper()
                if word == "DEFAULT":
                    self.accept_op("-", "+")
                    if self.current.kind in ("NUMBER", "STRING"):
                        self.advance()
                    elif self.at_keyword("NULL", "TRUE", "FALSE"):
                        self.advance()
                continue
            if self.at_keyword("NOT"):
                self.advance()
                self.accept_keyword("NULL")
                continue
            if self.at_keyword("NULL"):
                self.advance()
                continue
            return

    def parse_drop(self) -> DropTableStatement:
        self.expect_keyword("DROP")
        self.expect_keyword("TABLE")
        if_exists = False
        if self.accept_keyword("IF"):
            self.expect_keyword("EXISTS")
            if_exists = True
        table = self.expect_identifier("table name")
        return DropTableStatement(table, if_exists)

    # -- expressions -------------------------------------------------------------

    def parse_expression(self) -> Any:
        return self.parse_or()

    def parse_or(self) -> Any:
        left = self.parse_and()
        while self.accept_keyword("OR"):
            left = BinaryOp("OR", left, self.parse_and())
        return left

    def parse_and(self) -> Any:
        left = self.parse_not()
        while self.accept_keyword("AND"):
            left = BinaryOp("AND", left, self.parse_not())
        return left

    def parse_not(self) -> Any:
        if self.accept_keyword("NOT"):
            return UnaryOp("NOT", self.parse_not())
        return self.parse_comparison()

    def parse_comparison(self) -> Any:
        left = self.parse_additive()
        # IS [NOT] NULL / TRUE / FALSE
        if self.accept_keyword("IS"):
            negated = bool(self.accept_keyword("NOT"))
            if self.accept_keyword("NULL"):
                return IsExpr(left, "NULL", negated)
            if self.accept_keyword("TRUE"):
                return IsExpr(left, "TRUE", negated)
            if self.accept_keyword("FALSE"):
                return IsExpr(left, "FALSE", negated)
            raise self.error("expected NULL, TRUE or FALSE after IS")
        negated = False
        if self.at_keyword("NOT") and self.peek().kind == "KEYWORD" \
                and self.peek().value in ("IN", "BETWEEN", "LIKE", "ILIKE"):
            self.advance()
            negated = True
        if self.accept_keyword("IN"):
            self.expect_punct("(")
            if self.at_keyword("SELECT") or self.at_punct("("):
                subquery = self.parse_query()
                self.expect_punct(")")
                return InExpr(left, subquery=subquery, negated=negated)
            items = self.parse_expression_list()
            self.expect_punct(")")
            return InExpr(left, items=items, negated=negated)
        if self.accept_keyword("BETWEEN"):
            low = self.parse_additive()
            self.expect_keyword("AND")
            high = self.parse_additive()
            return BetweenExpr(left, low, high, negated)
        if self.at_keyword("LIKE", "ILIKE"):
            insensitive = self.advance().value == "ILIKE"
            pattern = self.parse_additive()
            return LikeExpr(left, pattern, negated, insensitive)
        if negated:
            raise self.error("expected IN, BETWEEN or LIKE after NOT")
        if self.at_op("=", "<>", "!=", "<", "<=", ">", ">="):
            op = self.advance().value
            return BinaryOp(op, left, self.parse_additive())
        return left

    def parse_additive(self) -> Any:
        left = self.parse_multiplicative()
        while self.at_op("+", "-", "||"):
            op = self.advance().value
            left = BinaryOp(op, left, self.parse_multiplicative())
        return left

    def parse_multiplicative(self) -> Any:
        left = self.parse_unary()
        while self.at_op("*", "/", "%"):
            op = self.advance().value
            left = BinaryOp(op, left, self.parse_unary())
        return left

    def parse_unary(self) -> Any:
        if self.at_op("-", "+"):
            op = self.advance().value
            return UnaryOp(op, self.parse_unary())
        return self.parse_primary()

    def parse_primary(self) -> Any:
        token = self.current
        if token.kind == "NUMBER":
            self.advance()
            return Literal(token.value)
        if token.kind == "STRING":
            self.advance()
            return Literal(token.value)
        if self.accept_punct("?"):
            parameter = Parameter(self.parameter_count)
            self.parameter_count += 1
            return parameter
        if self.accept_keyword("NULL"):
            return Literal(None)
        if self.accept_keyword("TRUE"):
            return Literal(True)
        if self.accept_keyword("FALSE"):
            return Literal(False)
        if self.at_keyword("CASE"):
            return self.parse_case()
        if self.at_keyword("CAST"):
            return self.parse_cast()
        if self.accept_keyword("EXISTS"):
            self.expect_punct("(")
            subquery = self.parse_query()
            self.expect_punct(")")
            return ExistsExpr(subquery)
        if self.at_keyword("EXTRACT"):
            return self.parse_extract()
        if self.at_keyword("LEFT", "RIGHT") and self.peek().kind == "PUNCT" \
                and self.peek().value == "(":
            # LEFT/RIGHT are join keywords that double as string functions.
            return self.parse_function_call(self.advance().value)
        if self.at_punct("("):
            self.advance()
            if self.at_keyword("SELECT") or self.at_punct("("):
                subquery = self.parse_query()
                self.expect_punct(")")
                return SubqueryExpr(subquery)
            expr = self.parse_expression()
            self.expect_punct(")")
            return expr
        if token.kind == "IDENT" or (
                token.kind == "KEYWORD" and token.value in _NAME_KEYWORDS):
            name = self.expect_identifier()
            if self.at_punct("("):
                return self.parse_function_call(name)
            if self.accept_punct("."):
                column = self.expect_identifier("column name after '.'")
                return ColumnRef(column, table=name)
            return ColumnRef(name)
        raise self.error(f"expected an expression, found {token.describe()}")

    def parse_case(self) -> CaseExpr:
        self.expect_keyword("CASE")
        operand = None
        if not self.at_keyword("WHEN"):
            operand = self.parse_expression()
        whens = []
        while self.accept_keyword("WHEN"):
            condition = self.parse_expression()
            if operand is not None:
                condition = BinaryOp("=", operand, condition)
            self.expect_keyword("THEN")
            whens.append((condition, self.parse_expression()))
        if not whens:
            raise self.error("CASE requires at least one WHEN")
        else_expr = None
        if self.accept_keyword("ELSE"):
            else_expr = self.parse_expression()
        self.expect_keyword("END")
        return CaseExpr(whens, else_expr)

    def parse_cast(self) -> CastExpr:
        self.expect_keyword("CAST")
        self.expect_punct("(")
        expr = self.parse_expression()
        self.expect_keyword("AS")
        type_token = self.current
        if type_token.kind == "KEYWORD":
            type_name = self.advance().value
        elif type_token.kind == "IDENT":
            type_name = self.advance().value.upper()
        else:
            raise self.error("expected a type name in CAST")
        if self.accept_punct("("):  # VARCHAR(50) etc. -- length is ignored
            depth = 1
            while depth and self.current.kind != "EOF":
                if self.at_punct("("):
                    depth += 1
                elif self.at_punct(")"):
                    depth -= 1
                self.advance()
        self.expect_punct(")")
        return CastExpr(expr, type_name)

    def parse_extract(self) -> FuncCall:
        self.expect_keyword("EXTRACT")
        self.expect_punct("(")
        part = self.current
        if part.kind == "KEYWORD" and part.value in ("YEAR", "MONTH", "DAY"):
            self.advance()
            field_name = part.value
        else:
            raise self.error("EXTRACT supports YEAR, MONTH and DAY")
        self.expect_keyword("FROM")
        expr = self.parse_expression()
        self.expect_punct(")")
        return FuncCall(field_name, [expr])

    def parse_function_call(self, name: str) -> FuncCall:
        self.expect_punct("(")
        distinct = bool(self.accept_keyword("DISTINCT"))
        self.accept_keyword("ALL")
        if self.at_op("*"):
            self.advance()
            self.expect_punct(")")
            return FuncCall(name.upper(), [], distinct=distinct, star=True)
        args = []
        if not self.at_punct(")"):
            args = self.parse_expression_list()
        self.expect_punct(")")
        return FuncCall(name.upper(), args, distinct=distinct)


# Keywords that may still serve as a bare column/table name in positions
# where a name is expected (e.g. a column literally called "year").
_NAME_KEYWORDS = frozenset(
    {"YEAR", "MONTH", "DAY", "DATE", "TEXT", "TIMESTAMP", "FIRST", "LAST"})

_TYPE_WORDS = frozenset(
    {"INT", "INTEGER", "FLOAT", "REAL", "DOUBLE", "TEXT", "VARCHAR",
     "BOOLEAN", "BOOL", "DATE", "TIMESTAMP"})


def parse(sql: str) -> Any:
    """Parse one SQL statement and return its AST.

    Raises :class:`TokenizeError` or :class:`ParseError` (both subclasses of
    :class:`SQLError`) with line/column information on invalid input.
    """
    return Parser(tokenize(sql)).parse_statement()


def format_expression(expr: Any) -> str:
    """Render an expression AST back to compact SQL text.

    Used for default output column names, e.g. ``SUM(salary)`` becomes
    ``"sum(salary)"`` and ``a + b`` becomes ``"a + b"``.
    """
    if isinstance(expr, Literal):
        if expr.value is None:
            return "null"
        if isinstance(expr.value, bool):
            return "true" if expr.value else "false"
        if isinstance(expr.value, str):
            return "'" + expr.value.replace("'", "''") + "'"
        return repr(expr.value)
    if isinstance(expr, Parameter):
        return "?"
    if isinstance(expr, ColumnRef):
        return f"{expr.table}.{expr.name}" if expr.table else expr.name
    if isinstance(expr, Star):
        return f"{expr.table}.*" if expr.table else "*"
    if isinstance(expr, BinaryOp):
        return (f"{format_expression(expr.left)} {expr.op.lower()} "
                f"{format_expression(expr.right)}")
    if isinstance(expr, UnaryOp):
        if expr.op == "NOT":
            return f"not {format_expression(expr.operand)}"
        return f"{expr.op}{format_expression(expr.operand)}"
    if isinstance(expr, FuncCall):
        if expr.star:
            inner = "*"
        else:
            inner = ", ".join(format_expression(a) for a in expr.args)
            if expr.distinct:
                inner = "distinct " + inner
        return f"{expr.name.lower()}({inner})"
    if isinstance(expr, CaseExpr):
        return "case"
    if isinstance(expr, CastExpr):
        return f"cast({format_expression(expr.expr)} as {expr.type_name.lower()})"
    if isinstance(expr, InExpr):
        return f"{format_expression(expr.expr)} in (...)"
    if isinstance(expr, BetweenExpr):
        return (f"{format_expression(expr.expr)} between "
                f"{format_expression(expr.low)} and "
                f"{format_expression(expr.high)}")
    if isinstance(expr, LikeExpr):
        return f"{format_expression(expr.expr)} like {format_expression(expr.pattern)}"
    if isinstance(expr, IsExpr):
        neg = " not" if expr.negated else ""
        return f"{format_expression(expr.expr)} is{neg} {expr.kind.lower()}"
    if isinstance(expr, (ExistsExpr, SubqueryExpr)):
        return "(select ...)"
    return "expr"


# ---------------------------------------------------------------------------
# Tables and database
# ---------------------------------------------------------------------------


def _infer_columns(rows: Sequence[dict]) -> list:
    """Union of row keys, in first-seen order."""
    columns: list = []
    seen: set = set()
    for row in rows:
        for key in row:
            lowered = str(key).lower()
            if lowered not in seen:
                seen.add(lowered)
                columns.append(str(key))
    return columns


class Table:
    """A named table: a list of row dicts plus a known column list.

    The column list is inferred from the rows when not supplied, which is
    what lets an empty table still answer ``SELECT *`` / outer joins with
    the right NULL-filled columns when its schema is declared up front
    (via :meth:`Database.register` or ``CREATE TABLE``).
    """

    def __init__(self, name: str, rows: Optional[Iterable[dict]] = None,
                 columns: Optional[Sequence[str]] = None) -> None:
        self.name = name
        # A list is kept by reference so INSERT/DELETE are visible to the
        # caller; any other iterable is materialized into a new list.
        self.rows: list = rows if isinstance(rows, list) else \
            list(rows) if rows is not None else []
        for row in self.rows:
            if not isinstance(row, dict):
                raise ExecutionError(
                    f"table {name!r}: every row must be a dict, "
                    f"got {type(row).__name__}")
        self.columns: list = (list(columns) if columns is not None
                              else _infer_columns(self.rows))

    def column_spelling(self, name: str) -> Optional[str]:
        """Return the stored spelling of column *name*, or None."""
        lowered = name.lower()
        for column in self.columns:
            if column.lower() == lowered:
                return column
        return None

    def ensure_column(self, name: str) -> str:
        spelling = self.column_spelling(name)
        if spelling is None:
            self.columns.append(name)
            return name
        return spelling

    def __len__(self) -> int:
        return len(self.rows)

    def __repr__(self) -> str:
        return f"Table({self.name!r}, rows={len(self.rows)}, columns={self.columns!r})"


class Database:
    """A collection of named tables.  Names match case-insensitively."""

    def __init__(self, tables: Optional[dict] = None) -> None:
        self._tables: dict = {}
        if tables:
            for name, rows in tables.items():
                self.register(name, rows)

    def register(self, name: str, rows: Optional[Iterable[dict]] = None,
                 columns: Optional[Sequence[str]] = None) -> Table:
        """Add (or replace) a table from a list of row dicts.

        A list of dicts is kept by reference, so ``INSERT`` / ``UPDATE`` /
        ``DELETE`` mutations are visible in the caller's own list.
        """
        if isinstance(rows, Table):
            table = rows
            table.name = name
        else:
            table = Table(name, rows, columns)
        self._tables[name.lower()] = table
        return table

    def get(self, name: str) -> Table:
        table = self._tables.get(name.lower())
        if table is None:
            known = ", ".join(sorted(t.name for t in self._tables.values()))
            raise ExecutionError(
                f"unknown table {name!r}" + (f" (known tables: {known})"
                                              if known else ""))
        return table

    def exists(self, name: str) -> bool:
        return name.lower() in self._tables

    def drop(self, name: str) -> bool:
        return self._tables.pop(name.lower(), None) is not None

    def table_names(self) -> list:
        return [table.name for table in self._tables.values()]

    def __contains__(self, name: str) -> bool:
        return self.exists(name)

    def __getitem__(self, name: str) -> Table:
        return self.get(name)


# ---------------------------------------------------------------------------
# Value helpers: typing, comparison, three-valued logic
# ---------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, Decimal)) \
        and not isinstance(value, bool)


def _type_name(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "BOOLEAN"
    if _is_number(value):
        return "NUMBER"
    if isinstance(value, str):
        return "TEXT"
    if isinstance(value, (datetime.date, datetime.datetime)):
        return "DATE"
    return type(value).__name__.upper()


def _comparable_pair(left: Any, right: Any) -> tuple:
    """Normalize a pair for comparison or raise on a type mismatch."""
    if _is_number(left) and _is_number(right):
        return float(left), float(right)
    if isinstance(left, bool) and isinstance(right, bool):
        return left, right
    if isinstance(left, str) and isinstance(right, str):
        return left, right
    if isinstance(left, (datetime.date, datetime.datetime)) and \
            isinstance(right, (datetime.date, datetime.datetime)):
        # Compare dates and datetimes by their ISO text when mixed.
        if type(left) is type(right):
            return left, right
        return left.isoformat(), right.isoformat()
    if type(left) is type(right):
        return left, right
    raise ExecutionError(
        f"cannot compare {_type_name(left)} with {_type_name(right)} "
        f"({left!r} vs {right!r}); use CAST to convert explicitly")


def _compare(op: str, left: Any, right: Any) -> Optional[bool]:
    """SQL comparison: any NULL operand makes the result NULL (None)."""
    if left is None or right is None:
        return None
    a, b = _comparable_pair(left, right)
    if op == "=":
        return a == b
    if op in ("<>", "!="):
        return a != b
    if op == "<":
        return a < b
    if op == "<=":
        return a <= b
    if op == ">":
        return a > b
    if op == ">=":
        return a >= b
    raise ExecutionError(f"unknown comparison operator {op!r}")


def _require_bool(value: Any, context: str) -> Optional[bool]:
    if value is None or isinstance(value, bool):
        return value
    raise ExecutionError(
        f"{context} must be BOOLEAN or NULL, got {_type_name(value)} {value!r}")


def _sql_and(left: Any, right: Any) -> Optional[bool]:
    left = _require_bool(left, "AND operand")
    right = _require_bool(right, "AND operand")
    if left is False or right is False:
        return False
    if left is None or right is None:
        return None
    return True


def _sql_or(left: Any, right: Any) -> Optional[bool]:
    left = _require_bool(left, "OR operand")
    right = _require_bool(right, "OR operand")
    if left is True or right is True:
        return True
    if left is None or right is None:
        return None
    return False


def _sql_not(value: Any) -> Optional[bool]:
    value = _require_bool(value, "NOT operand")
    return None if value is None else not value


def _truthy(value: Any, context: str) -> bool:
    """WHERE/HAVING/ON semantics: only TRUE keeps the row."""
    return _require_bool(value, context) is True


def _arithmetic(op: str, left: Any, right: Any) -> Any:
    if left is None or right is None:
        return None
    if op == "||":
        return _to_text(left) + _to_text(right)
    if not (_is_number(left) and _is_number(right)):
        raise ExecutionError(
            f"operator {op} requires numbers, got {_type_name(left)} "
            f"and {_type_name(right)}")
    if op == "+":
        return left + right
    if op == "-":
        return left - right
    if op == "*":
        return left * right
    if op == "/":
        if right == 0:
            return None
        return left / right
    if op == "%":
        if right == 0:
            return None
        return left % right
    raise ExecutionError(f"unknown arithmetic operator {op!r}")


def _to_text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _cast(value: Any, type_name: str) -> Any:
    if value is None:
        return None
    target = type_name.upper()
    try:
        if target in ("INT", "INTEGER"):
            if isinstance(value, bool):
                return 1 if value else 0
            if _is_number(value):
                return int(value)  # truncates toward zero, like SQL
            return int(float(str(value).strip()))
        if target in ("FLOAT", "REAL", "DOUBLE", "DECIMAL", "NUMERIC"):
            if isinstance(value, bool):
                return 1.0 if value else 0.0
            return float(value)
        if target in ("TEXT", "VARCHAR", "CHAR", "STRING"):
            return _to_text(value)
        if target in ("BOOL", "BOOLEAN"):
            if isinstance(value, bool):
                return value
            if _is_number(value):
                return value != 0
            lowered = str(value).strip().lower()
            if lowered in ("true", "t", "yes", "y", "1"):
                return True
            if lowered in ("false", "f", "no", "n", "0"):
                return False
            raise ValueError(f"not a boolean: {value!r}")
        if target == "DATE":
            if isinstance(value, datetime.datetime):
                return value.date()
            if isinstance(value, datetime.date):
                return value
            return datetime.date.fromisoformat(str(value).strip())
    except (ValueError, TypeError) as exc:
        raise ExecutionError(
            f"cannot CAST {value!r} AS {target}: {exc}") from exc
    raise ExecutionError(f"unsupported CAST target type {type_name!r}")


def _like_matches(value: Any, pattern: Any, case_insensitive: bool) -> Optional[bool]:
    if value is None or pattern is None:
        return None
    if not isinstance(pattern, str):
        raise ExecutionError("LIKE pattern must be TEXT")
    text = value if isinstance(value, str) else _to_text(value)
    regex_parts = []
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "%":
            regex_parts.append(".*")
        elif ch == "_":
            regex_parts.append(".")
        elif ch == "\\" and i + 1 < len(pattern):
            i += 1
            regex_parts.append(re.escape(pattern[i]))
        else:
            regex_parts.append(re.escape(ch))
        i += 1
    flags = re.IGNORECASE if case_insensitive else 0
    return re.fullmatch("".join(regex_parts), text, flags | re.DOTALL) is not None


def _hashable(value: Any) -> Any:
    """A hashable stand-in for grouping/distinct keys."""
    if isinstance(value, float) and math.isnan(value):
        return ("__nan__",)
    try:
        hash(value)
        return value
    except TypeError:
        return ("__unhashable__", repr(value))


def _sort_key_compare(a: Any, b: Any) -> int:
    """Total order for ORDER BY across the value types rows can hold."""
    if a is None and b is None:
        return 0
    # NULL placement is handled by the caller; here None sorts smallest.
    if a is None:
        return -1
    if b is None:
        return 1
    if _is_number(a) and _is_number(b):
        return (a > b) - (a < b)
    if isinstance(a, bool) and isinstance(b, bool):
        return (a > b) - (a < b)
    if isinstance(a, str) and isinstance(b, str):
        return (a > b) - (a < b)
    if isinstance(a, (datetime.date, datetime.datetime)) and \
            isinstance(b, (datetime.date, datetime.datetime)):
        ai, bi = a.isoformat(), b.isoformat()
        return (ai > bi) - (ai < bi)
    # Mixed types: order by type rank, then by text, so sorting never crashes.
    rank = {bool: 0, int: 1, float: 1, Decimal: 1, str: 2,
            datetime.date: 3, datetime.datetime: 3}
    ra, rb = rank.get(type(a), 4), rank.get(type(b), 4)
    if ra != rb:
        return (ra > rb) - (ra < rb)
    ta, tb = _to_text(a), _to_text(b)
    return (ta > tb) - (ta < tb)


# ---------------------------------------------------------------------------
# Scalar functions
# ---------------------------------------------------------------------------


def _need_number(value: Any, func: str) -> float:
    if not _is_number(value):
        raise ExecutionError(
            f"{func} requires a number, got {_type_name(value)} {value!r}")
    return value


def _need_text(value: Any, func: str) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        raise ExecutionError(f"{func} called with NULL")  # guarded by callers
    return _to_text(value)


def _date_part(value: Any, part: str) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, (datetime.date, datetime.datetime)):
        return getattr(value, part)
    if isinstance(value, str):
        text = value.strip()
        for parser in (datetime.datetime.fromisoformat,
                       datetime.date.fromisoformat):
            try:
                return getattr(parser(text), part)
            except ValueError:
                continue
    raise ExecutionError(
        f"cannot extract {part} from {_type_name(value)} {value!r}")


def _round_half_up(value: float, digits: int = 0) -> float:
    quantum = Decimal(1).scaleb(-digits)
    return float(Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_UP))


# Each entry: (min_args, max_args or None, implementation).
# Implementations receive already-evaluated argument values; most scalar
# functions are strict (NULL in -> NULL out) except COALESCE / NULLIF /
# IIF / CONCAT / GREATEST / LEAST, which handle NULLs themselves.
def _strict(func):
    def wrapper(args):
        if any(arg is None for arg in args):
            return None
        return func(args)
    return wrapper


SCALAR_FUNCTIONS: dict = {
    "UPPER": (1, 1, _strict(lambda a: _need_text(a[0], "UPPER").upper())),
    "LOWER": (1, 1, _strict(lambda a: _need_text(a[0], "LOWER").lower())),
    "INITCAP": (1, 1, _strict(lambda a: _need_text(a[0], "INITCAP").title())),
    "TRIM": (1, 1, _strict(lambda a: _need_text(a[0], "TRIM").strip())),
    "LTRIM": (1, 1, _strict(lambda a: _need_text(a[0], "LTRIM").lstrip())),
    "RTRIM": (1, 1, _strict(lambda a: _need_text(a[0], "RTRIM").rstrip())),
    "LENGTH": (1, 1, _strict(lambda a: len(_need_text(a[0], "LENGTH")))),
    "CHAR_LENGTH": (1, 1, _strict(lambda a: len(_need_text(a[0], "CHAR_LENGTH")))),
    "REVERSE": (1, 1, _strict(lambda a: _need_text(a[0], "REVERSE")[::-1])),
    "ABS": (1, 1, _strict(lambda a: abs(_need_number(a[0], "ABS")))),
    "CEIL": (1, 1, _strict(lambda a: math.ceil(_need_number(a[0], "CEIL")))),
    "CEILING": (1, 1, _strict(lambda a: math.ceil(_need_number(a[0], "CEILING")))),
    "FLOOR": (1, 1, _strict(lambda a: math.floor(_need_number(a[0], "FLOOR")))),
    "SIGN": (1, 1, _strict(
        lambda a: (lambda v: (v > 0) - (v < 0))(_need_number(a[0], "SIGN")))),
    "SQRT": (1, 1, _strict(lambda a: (
        math.sqrt(a[0]) if _need_number(a[0], "SQRT") >= 0 else None))),
    "ROUND": (1, 2, _strict(lambda a: _round_half_up(
        _need_number(a[0], "ROUND"),
        int(_need_number(a[1], "ROUND")) if len(a) > 1 else 0))),
    "TRUNC": (1, 2, _strict(lambda a: (
        math.trunc(_need_number(a[0], "TRUNC")
                   * 10 ** (int(_need_number(a[1], "TRUNC"))
                            if len(a) > 1 else 0))
        / 10 ** (int(a[1]) if len(a) > 1 else 0)))),
    "POWER": (2, 2, _strict(lambda a: float(
        _need_number(a[0], "POWER")) ** float(_need_number(a[1], "POWER")))),
    "MOD": (2, 2, _strict(lambda a: (
        None if _need_number(a[1], "MOD") == 0
        else _need_number(a[0], "MOD") % a[1]))),
    "COALESCE": (1, None, lambda a: next((v for v in a if v is not None), None)),
    "NULLIF": (2, 2, lambda a: None if _compare("=", a[0], a[1]) else a[0]),
    "IIF": (3, 3, lambda a: a[1] if _truthy(a[0], "IIF condition") else a[2]),
    "CONCAT": (1, None, lambda a: "".join(
        _to_text(v) for v in a if v is not None)),
    "SUBSTRING": (2, 3, _strict(lambda a: _substring(a))),
    "SUBSTR": (2, 3, _strict(lambda a: _substring(a))),
    "REPLACE": (3, 3, _strict(lambda a: _need_text(a[0], "REPLACE").replace(
        _need_text(a[1], "REPLACE"), _need_text(a[2], "REPLACE")))),
    "LEFT": (2, 2, _strict(lambda a: _need_text(a[0], "LEFT")[
        :max(0, int(_need_number(a[1], "LEFT")))])),
    "RIGHT": (2, 2, _strict(lambda a: _need_text(a[0], "RIGHT")[
        len(_need_text(a[0], "RIGHT")) - max(0, int(_need_number(a[1], "RIGHT"))):]
        if int(_need_number(a[1], "RIGHT")) > 0 else "")),
    "REPEAT": (2, 2, _strict(lambda a: _need_text(a[0], "REPEAT")
                              * max(0, int(_need_number(a[1], "REPEAT"))))),
    "GREATEST": (1, None, lambda a: _greatest_least(a, want_max=True)),
    "LEAST": (1, None, lambda a: _greatest_least(a, want_max=False)),
    "YEAR": (1, 1, lambda a: _date_part(a[0], "year")),
    "MONTH": (1, 1, lambda a: _date_part(a[0], "month")),
    "DAY": (1, 1, lambda a: _date_part(a[0], "day")),
    "TYPEOF": (1, 1, lambda a: _type_name(a[0]).lower()),
}


def _substring(args: list) -> str:
    text = _need_text(args[0], "SUBSTRING")
    start = int(_need_number(args[1], "SUBSTRING"))
    # SQL substring is 1-based; a start below 1 eats into the length.
    begin = max(start - 1, 0)
    if len(args) > 2:
        length = int(_need_number(args[2], "SUBSTRING"))
        if start < 1:
            length += start - 1
        if length < 0:
            raise ExecutionError("SUBSTRING length must not be negative")
        return text[begin:begin + length]
    return text[begin:]


def _greatest_least(args: list, want_max: bool) -> Any:
    present = [v for v in args if v is not None]
    if not present:
        return None
    best = present[0]
    for value in present[1:]:
        order = _sort_key_compare(value, best)
        if (want_max and order > 0) or (not want_max and order < 0):
            best = value
    return best


# ---------------------------------------------------------------------------
# Aggregate functions
# ---------------------------------------------------------------------------

AGGREGATE_FUNCTIONS = frozenset({
    "COUNT", "SUM", "AVG", "MIN", "MAX", "STRING_AGG", "GROUP_CONCAT",
    "MEDIAN", "STDDEV", "STDDEV_POP", "VARIANCE", "VARIANCE_POP",
    "BOOL_AND", "BOOL_OR", "EVERY",
})


def _aggregate_values(name: str, values: list, extra_args: list) -> Any:
    """Compute aggregate *name* over already-evaluated non-row values.

    ``values`` holds the per-row argument values (NULLs included; each
    aggregate decides how to treat them).  ``extra_args`` holds constant
    extra arguments such as the STRING_AGG separator.
    """
    present = [v for v in values if v is not None]
    if name == "COUNT":
        return len(present)
    if name in ("SUM", "AVG"):
        for value in present:
            _need_number(value, name)
        if not present:
            return None
        total = sum(present)
        return total if name == "SUM" else total / len(present)
    if name in ("MIN", "MAX"):
        if not present:
            return None
        best = present[0]
        for value in present[1:]:
            order = _sort_key_compare(value, best)
            if (name == "MAX" and order > 0) or (name == "MIN" and order < 0):
                best = value
        return best
    if name in ("STRING_AGG", "GROUP_CONCAT"):
        if not present:
            return None
        separator = ","
        if extra_args:
            if extra_args[0] is None:
                return None
            separator = _to_text(extra_args[0])
        return separator.join(_to_text(v) for v in present)
    if name == "MEDIAN":
        for value in present:
            _need_number(value, name)
        if not present:
            return None
        ordered = sorted(present)
        mid = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[mid]
        return (ordered[mid - 1] + ordered[mid]) / 2
    if name in ("STDDEV", "STDDEV_POP", "VARIANCE", "VARIANCE_POP"):
        for value in present:
            _need_number(value, name)
        sample = name in ("STDDEV", "VARIANCE")
        if len(present) < (2 if sample else 1):
            return None
        mean = sum(present) / len(present)
        squared = sum((v - mean) ** 2 for v in present)
        variance = squared / (len(present) - 1 if sample else len(present))
        return math.sqrt(variance) if name.startswith("STDDEV") else variance
    if name in ("BOOL_AND", "EVERY"):
        if not present:
            return None
        return all(_require_bool(v, name) for v in present)
    if name == "BOOL_OR":
        if not present:
            return None
        return any(_require_bool(v, name) for v in present)
    raise ExecutionError(f"unknown aggregate function {name}")


# ---------------------------------------------------------------------------
# Expression analysis helpers
# ---------------------------------------------------------------------------


def _child_expressions(expr: Any) -> list:
    """Direct sub-expressions, not descending into subqueries."""
    if isinstance(expr, BinaryOp):
        return [expr.left, expr.right]
    if isinstance(expr, UnaryOp):
        return [expr.operand]
    if isinstance(expr, FuncCall):
        return list(expr.args)
    if isinstance(expr, CaseExpr):
        children = []
        for condition, result in expr.whens:
            children.extend([condition, result])
        if expr.else_expr is not None:
            children.append(expr.else_expr)
        return children
    if isinstance(expr, CastExpr):
        return [expr.expr]
    if isinstance(expr, InExpr):
        return [expr.expr] + list(expr.items or [])
    if isinstance(expr, BetweenExpr):
        return [expr.expr, expr.low, expr.high]
    if isinstance(expr, LikeExpr):
        return [expr.expr, expr.pattern]
    if isinstance(expr, IsExpr):
        return [expr.expr]
    return []


def _contains_aggregate(expr: Any) -> bool:
    if isinstance(expr, FuncCall) and expr.name in AGGREGATE_FUNCTIONS:
        return True
    return any(_contains_aggregate(child)
               for child in _child_expressions(expr))


def _validate_grouped(expr: Any, group_by: list) -> None:
    """Enforce strict grouping for one SELECT/HAVING/ORDER BY expression."""
    if expr is None or isinstance(expr, Literal):
        return
    if any(expr == group_expr for group_expr in group_by):
        return
    if isinstance(expr, FuncCall) and expr.name in AGGREGATE_FUNCTIONS:
        for arg in expr.args:
            if _contains_aggregate(arg):
                raise ExecutionError(
                    f"aggregate {expr.name} may not contain another aggregate")
        return
    if isinstance(expr, ColumnRef):
        for group_expr in group_by:
            if isinstance(group_expr, ColumnRef) \
                    and group_expr.name.lower() == expr.name.lower() \
                    and (group_expr.table is None or expr.table is None
                         or group_expr.table.lower() == expr.table.lower()):
                return
        raise ExecutionError(
            f"column {format_expression(expr)!r} must appear in the "
            "GROUP BY clause or be used inside an aggregate function")
    if isinstance(expr, (ExistsExpr, SubqueryExpr)):
        return  # correlated references are resolved at run time
    for child in _child_expressions(expr):
        _validate_grouped(child, group_by)


def _substitute_aliases(expr: Any, alias_map: dict,
                        schema_columns: set) -> Any:
    """Replace references to SELECT aliases in GROUP BY / HAVING.

    ``SELECT dept_id AS d, COUNT(*) AS n ... GROUP BY d HAVING n > 1`` is
    accepted (PostgreSQL/MySQL style).  A name that is also a real input
    column keeps referring to the column, and substitution does not descend
    into subqueries, where the alias is not in scope.
    """
    if expr is None or isinstance(expr, (Literal, Parameter, Star,
                                         ExistsExpr, SubqueryExpr)):
        return expr
    if isinstance(expr, ColumnRef):
        if expr.table is None and expr.name.lower() in alias_map \
                and expr.name.lower() not in schema_columns:
            return alias_map[expr.name.lower()]
        return expr
    if isinstance(expr, InExpr) and expr.subquery is not None:
        clone = copy.copy(expr)
        clone.expr = _substitute_aliases(expr.expr, alias_map, schema_columns)
        return clone
    clone = copy.copy(expr)
    if isinstance(expr, BinaryOp):
        clone.left = _substitute_aliases(expr.left, alias_map, schema_columns)
        clone.right = _substitute_aliases(expr.right, alias_map,
                                          schema_columns)
    elif isinstance(expr, UnaryOp):
        clone.operand = _substitute_aliases(expr.operand, alias_map,
                                            schema_columns)
    elif isinstance(expr, FuncCall):
        clone.args = [_substitute_aliases(arg, alias_map, schema_columns)
                      for arg in expr.args]
    elif isinstance(expr, CaseExpr):
        clone.whens = [(_substitute_aliases(c, alias_map, schema_columns),
                        _substitute_aliases(r, alias_map, schema_columns))
                       for c, r in expr.whens]
        clone.else_expr = _substitute_aliases(expr.else_expr, alias_map,
                                              schema_columns)
    elif isinstance(expr, CastExpr):
        clone.expr = _substitute_aliases(expr.expr, alias_map, schema_columns)
    elif isinstance(expr, InExpr):
        clone.expr = _substitute_aliases(expr.expr, alias_map, schema_columns)
        clone.items = [_substitute_aliases(item, alias_map, schema_columns)
                       for item in expr.items or []]
    elif isinstance(expr, BetweenExpr):
        clone.expr = _substitute_aliases(expr.expr, alias_map, schema_columns)
        clone.low = _substitute_aliases(expr.low, alias_map, schema_columns)
        clone.high = _substitute_aliases(expr.high, alias_map, schema_columns)
    elif isinstance(expr, LikeExpr):
        clone.expr = _substitute_aliases(expr.expr, alias_map, schema_columns)
        clone.pattern = _substitute_aliases(expr.pattern, alias_map,
                                            schema_columns)
    elif isinstance(expr, IsExpr):
        clone.expr = _substitute_aliases(expr.expr, alias_map, schema_columns)
    return clone


# ---------------------------------------------------------------------------
# Execution engine
# ---------------------------------------------------------------------------


@dataclass
class _BoundTable:
    """One table occurrence bound into a row environment."""

    alias: str
    columns: list
    row: Optional[dict]  # None = NULL-extended row from an outer join

    def value(self, column: str) -> Any:
        if self.row is None:
            return None
        spelling = next((c for c in self.columns
                         if c.lower() == column.lower()), None)
        if spelling is not None and spelling in self.row:
            return self.row[spelling]
        for key, value in self.row.items():
            if str(key).lower() == column.lower():
                return value
        return None

    def has_column(self, column: str) -> bool:
        return any(c.lower() == column.lower() for c in self.columns)


# An environment maps lower-cased alias -> _BoundTable for one output row
# (before projection).  Outer environments support correlated subqueries.
_Env = dict


def _null_env(schema: Sequence) -> _Env:
    return {alias.lower(): _BoundTable(alias, list(columns), None)
            for alias, columns in schema}


class QueryEngine:
    """Executes SQL statements against a :class:`Database`.

    >>> engine = QueryEngine({"t": [{"a": 1}, {"a": 2}]})
    >>> engine.execute("SELECT SUM(a) AS total FROM t")
    [{'total': 3}]
    """

    def __init__(self, tables: Any = None) -> None:
        if isinstance(tables, Database):
            self.database = tables
        else:
            self.database = Database(tables)
        self._params: tuple = ()

    # -- public API ------------------------------------------------------------

    def register(self, name: str, rows: Optional[Iterable[dict]] = None,
                 columns: Optional[Sequence[str]] = None) -> Table:
        """Add or replace a table; see :meth:`Database.register`."""
        return self.database.register(name, rows, columns)

    def table_names(self) -> list:
        return self.database.table_names()

    def describe_table(self, name: str) -> dict:
        """Column names, inferred types, row count and NULL counts."""
        table = self.database.get(name)
        columns = []
        for column in table.columns:
            types = set()
            nulls = 0
            for row in table.rows:
                value = _BoundTable(table.name, table.columns, row).value(column)
                if value is None:
                    nulls += 1
                else:
                    types.add(_type_name(value).lower())
            columns.append({
                "name": column,
                "types": sorted(types),
                "null_count": nulls,
            })
        return {"name": table.name, "row_count": len(table.rows),
                "columns": columns}

    def execute(self, sql: Any, params: Optional[Sequence] = None) -> Any:
        """Run one statement.

        ``SELECT`` returns ``list[dict]``; ``INSERT``/``UPDATE``/``DELETE``
        return the affected row count; ``CREATE``/``DROP`` return 0.
        Positional ``?`` placeholders are filled from *params*.
        """
        statement = parse(sql) if isinstance(sql, str) else sql
        previous = self._params
        self._params = tuple(params) if params is not None else ()
        try:
            if isinstance(statement, (SelectQuery, SetOperation)):
                rows, _columns = self._execute_query(statement, outer=())
                return rows
            return self._execute_dml(statement)
        finally:
            self._params = previous

    def execute_script(self, sql: str) -> list:
        """Run several ``;``-separated statements, returning each result."""
        parser = Parser(tokenize(sql))
        results = []
        while parser.current.kind != "EOF":
            statement = parser.parse_one_statement()
            parser.accept_punct(";")
            results.append(self.execute(statement))
        return results

    def explain(self, sql: str) -> dict:
        """Summarize how a statement will run, without executing it."""
        statement = parse(sql)
        if isinstance(statement, SetOperation):
            return {"statement": "SELECT", "set_operation": statement.op,
                    "all": statement.all,
                    "limit": statement.limit, "offset": statement.offset}
        if not isinstance(statement, SelectQuery):
            return {"statement": type(statement).__name__
                    .replace("Statement", "").upper()}
        tables = []
        if statement.from_table is not None:
            tables.append(self._table_ref_label(statement.from_table))
            tables.extend(self._table_ref_label(join.table)
                          for join in statement.joins)
        aggregates = sorted({
            item.expr.name for item in statement.items
            if isinstance(item.expr, FuncCall)
            and item.expr.name in AGGREGATE_FUNCTIONS})
        return {
            "statement": "SELECT",
            "distinct": statement.distinct,
            "tables": tables,
            "joins": [join.kind for join in statement.joins],
            "has_where": statement.where is not None,
            "group_by": [format_expression(e) for e in statement.group_by],
            "has_having": statement.having is not None,
            "aggregates": aggregates,
            "order_by": [format_expression(t.expr)
                         for t in statement.order_by],
            "limit": statement.limit,
            "offset": statement.offset,
        }

    @staticmethod
    def _table_ref_label(ref: TableRef) -> str:
        if ref.subquery is not None:
            return f"(subquery) AS {ref.alias}"
        if ref.alias and ref.alias.lower() != (ref.name or "").lower():
            return f"{ref.name} AS {ref.alias}"
        return ref.name or "?"

    # -- query execution ---------------------------------------------------------

    def _execute_query(self, query: Any, outer: tuple) -> tuple:
        """Return (rows, output_column_names) for a SELECT / set operation."""
        if isinstance(query, SetOperation):
            return self._execute_set_operation(query, outer)
        return self._execute_select(query, outer)

    def _materialize(self, ref: TableRef, outer: tuple) -> tuple:
        """Return (alias, columns, row_dicts) for one FROM/JOIN operand."""
        if ref.subquery is not None:
            rows, columns = self._execute_query(ref.subquery, outer)
            return ref.alias, columns, rows
        table = self.database.get(ref.name)
        return ref.alias or table.name, list(table.columns), table.rows

    def _execute_select(self, query: SelectQuery, outer: tuple) -> tuple:
        for clause, expr in (("WHERE", query.where),
                             ("GROUP BY", None)):
            if expr is not None and _contains_aggregate(expr):
                raise ExecutionError(
                    f"aggregate functions are not allowed in {clause}")
        for group_expr in query.group_by:
            if _contains_aggregate(group_expr):
                raise ExecutionError(
                    "aggregate functions are not allowed in GROUP BY")

        # FROM + JOINs -> list of environments, plus the alias schema.
        schema: list = []  # [(alias, columns), ...] in FROM order
        if query.from_table is None:
            if query.joins:
                raise ExecutionError("JOIN without FROM")
            envs: list = [{}]
        else:
            alias, columns, rows = self._materialize(query.from_table, outer)
            schema.append((alias, columns))
            envs = [{alias.lower(): _BoundTable(alias, columns, row)}
                    for row in rows]
            for join in query.joins:
                envs, schema = self._apply_join(envs, schema, join, outer)

        if query.where is not None:
            envs = [env for env in envs
                    if _truthy(self._eval(query.where, env, outer),
                               "WHERE condition")]

        # GROUP BY / HAVING may reference SELECT aliases.
        alias_map = {item.alias.lower(): item.expr for item in query.items
                     if item.alias and not isinstance(item.expr, Star)}
        if alias_map and (query.group_by or query.having is not None):
            schema_columns = {column.lower() for _alias, columns in schema
                              for column in columns}
            query.group_by = [_substitute_aliases(e, alias_map,
                                                  schema_columns)
                              for e in query.group_by]
            query.having = _substitute_aliases(query.having, alias_map,
                                               schema_columns)

        has_aggregate = any(
            _contains_aggregate(item.expr) for item in query.items
            if not isinstance(item.expr, Star)) \
            or _contains_aggregate(query.having) \
            or any(_contains_aggregate(term.expr)
                   for term in query.order_by)
        grouped = bool(query.group_by) or query.having is not None \
            or has_aggregate

        output_columns, star_plan = self._plan_projection(query, schema)
        if grouped:
            self._validate_grouped_query(query, output_columns)

        # Build (representative env, group envs or None) units.
        if not grouped:
            units = [(env, None) for env in envs]
        elif query.group_by:
            groups: dict = {}
            order: list = []
            for env in envs:
                key = tuple(_hashable(self._eval(e, env, outer))
                            for e in query.group_by)
                if key not in groups:
                    groups[key] = (env, [])
                    order.append(key)
                groups[key][1].append(env)
            units = [groups[key] for key in order]
        else:
            representative = envs[0] if envs else _null_env(schema)
            units = [(representative, envs)]

        if query.having is not None:
            units = [(env, group) for env, group in units
                     if _truthy(self._eval(query.having, env, outer, group),
                                "HAVING condition")]

        # Project and compute sort keys.
        projected: list = []  # (output row dict, [sort key values])
        for env, group in units:
            values: list = []
            for item in query.items:
                if isinstance(item.expr, Star):
                    for alias, columns in star_plan[id(item)]:
                        bound = env[alias.lower()]
                        values.extend(bound.value(column)
                                      for column in columns)
                else:
                    values.append(self._eval(item.expr, env, outer, group))
            row = dict(zip(output_columns, values))
            sort_keys = [self._order_value(term, query, output_columns,
                                           row, env, outer, group)
                         for term in query.order_by]
            projected.append((row, sort_keys))

        if query.order_by:
            projected.sort(key=cmp_to_key(
                lambda a, b: self._compare_rows(a[1], b[1], query.order_by)))

        rows = [row for row, _keys in projected]
        if query.distinct:
            seen: set = set()
            unique = []
            for row in rows:
                key = tuple(_hashable(row[column])
                            for column in output_columns)
                if key not in seen:
                    seen.add(key)
                    unique.append(row)
            rows = unique
        rows = self._apply_limit(rows, query.limit, query.offset)
        return rows, output_columns

    def _apply_join(self, envs: list, schema: list, join: JoinClause,
                    outer: tuple) -> tuple:
        if join.on is not None and _contains_aggregate(join.on):
            raise ExecutionError(
                "aggregate functions are not allowed in JOIN ON")
        alias, columns, rows = self._materialize(join.table, outer)
        if any(existing.lower() == alias.lower() for existing, _ in schema):
            raise ExecutionError(
                f"duplicate table alias {alias!r}; give each occurrence "
                "of a table its own alias (required for self-joins)")
        right_bounds = [_BoundTable(alias, columns, row) for row in rows]
        null_right = _BoundTable(alias, columns, None)
        result: list = []
        matched_right: set = set()
        for env in envs:
            matched = False
            for index, bound in enumerate(right_bounds):
                merged = {**env, alias.lower(): bound}
                if join.on is None or _truthy(
                        self._eval(join.on, merged, outer), "JOIN ON condition"):
                    result.append(merged)
                    matched = True
                    matched_right.add(index)
            if not matched and join.kind in ("LEFT", "FULL"):
                result.append({**env, alias.lower(): null_right})
        if join.kind in ("RIGHT", "FULL"):
            null_left = _null_env(schema)
            for index, bound in enumerate(right_bounds):
                if index not in matched_right:
                    result.append({**null_left, alias.lower(): bound})
        return result, schema + [(alias, columns)]

    def _plan_projection(self, query: SelectQuery, schema: list) -> tuple:
        """Static output column names + star expansion plan."""
        names: list = []
        star_plan: dict = {}
        for item in query.items:
            if isinstance(item.expr, Star):
                if item.expr.table is not None:
                    wanted = item.expr.table.lower()
                    expansion = [(alias, columns) for alias, columns in schema
                                 if alias.lower() == wanted]
                    if not expansion:
                        raise ExecutionError(
                            f"unknown table alias {item.expr.table!r} "
                            f"in {item.expr.table}.*")
                else:
                    if not schema:
                        raise ExecutionError("SELECT * requires a FROM clause")
                    expansion = list(schema)
                star_plan[id(item)] = expansion
                for _alias, columns in expansion:
                    names.extend(columns)
            elif item.alias:
                names.append(item.alias)
            elif isinstance(item.expr, ColumnRef):
                names.append(item.expr.name)
            else:
                names.append(format_expression(item.expr))
        # Disambiguate duplicate output names: name, name_2, name_3, ...
        seen: dict = {}
        unique_names = []
        for name in names:
            lowered = name.lower()
            count = seen.get(lowered, 0) + 1
            seen[lowered] = count
            unique_names.append(name if count == 1 else f"{name}_{count}")
        return unique_names, star_plan

    def _validate_grouped_query(self, query: SelectQuery,
                                output_columns: list) -> None:
        for item in query.items:
            if isinstance(item.expr, Star):
                raise ExecutionError(
                    "SELECT * is not allowed in a GROUP BY / aggregate "
                    "query; list the grouped columns explicitly")
            _validate_grouped(item.expr, query.group_by)
        _validate_grouped(query.having, query.group_by)
        for term in query.order_by:
            if self._is_output_reference(term.expr, output_columns):
                continue
            _validate_grouped(term.expr, query.group_by)

    @staticmethod
    def _is_output_reference(expr: Any, output_columns: list) -> bool:
        if isinstance(expr, Literal) and isinstance(expr.value, int) \
                and not isinstance(expr.value, bool):
            return True
        return isinstance(expr, ColumnRef) and expr.table is None and any(
            column.lower() == expr.name.lower()
            for column in output_columns)

    def _order_value(self, term: OrderTerm, query: SelectQuery,
                     output_columns: list, row: dict, env: _Env,
                     outer: tuple, group: Optional[list]) -> Any:
        expr = term.expr
        if isinstance(expr, Literal) and isinstance(expr.value, int) \
                and not isinstance(expr.value, bool):
            if not 1 <= expr.value <= len(output_columns):
                raise ExecutionError(
                    f"ORDER BY ordinal {expr.value} is out of range "
                    f"(1..{len(output_columns)})")
            return row[output_columns[expr.value - 1]]
        if isinstance(expr, ColumnRef) and expr.table is None:
            for column in output_columns:
                if column.lower() == expr.name.lower():
                    return row[column]
        return self._eval(expr, env, outer, group)

    @staticmethod
    def _compare_rows(keys_a: list, keys_b: list, terms: list) -> int:
        for value_a, value_b, term in zip(keys_a, keys_b, terms):
            nulls_first = term.nulls_first
            if nulls_first is None:
                nulls_first = term.descending  # PG: ASC last, DESC first
            if value_a is None or value_b is None:
                if value_a is None and value_b is None:
                    continue
                if value_a is None:
                    return -1 if nulls_first else 1
                return 1 if nulls_first else -1
            order = _sort_key_compare(value_a, value_b)
            if order:
                return -order if term.descending else order
        return 0

    @staticmethod
    def _apply_limit(rows: list, limit: Optional[int], offset: int) -> list:
        if offset:
            rows = rows[offset:]
        if limit is not None:
            rows = rows[:limit]
        return rows

    def _execute_set_operation(self, query: SetOperation,
                               outer: tuple) -> tuple:
        left_rows, columns = self._execute_query(query.left, outer)
        right_rows, right_columns = self._execute_query(query.right, outer)
        if len(right_columns) != len(columns):
            raise ExecutionError(
                f"{query.op} operands must have the same number of "
                f"columns ({len(columns)} vs {len(right_columns)})")
        right_values = [tuple(row[column] for column in right_columns)
                        for row in right_rows]

        def key_of(values: tuple) -> tuple:
            return tuple(_hashable(value) for value in values)

        if query.op == "UNION" and query.all:
            combined = left_rows + [dict(zip(columns, values))
                                    for values in right_values]
        elif query.op == "UNION":
            combined, seen = [], set()
            for values in [tuple(row[c] for c in columns)
                           for row in left_rows] + right_values:
                if key_of(values) not in seen:
                    seen.add(key_of(values))
                    combined.append(dict(zip(columns, values)))
        elif query.op in ("INTERSECT", "EXCEPT"):
            right_keys = {key_of(values) for values in right_values}
            combined, seen = [], set()
            for row in left_rows:
                values = tuple(row[c] for c in columns)
                present = key_of(values) in right_keys
                if (query.op == "INTERSECT") == present \
                        and key_of(values) not in seen:
                    seen.add(key_of(values))
                    combined.append(row)
        else:  # pragma: no cover - parser only builds the ops above
            raise ExecutionError(f"unknown set operation {query.op!r}")

        if query.order_by:
            def sort_keys(row: dict) -> list:
                keys = []
                for term in query.order_by:
                    expr = term.expr
                    if isinstance(expr, Literal) \
                            and isinstance(expr.value, int) \
                            and not isinstance(expr.value, bool):
                        if not 1 <= expr.value <= len(columns):
                            raise ExecutionError(
                                f"ORDER BY ordinal {expr.value} is out of "
                                f"range (1..{len(columns)})")
                        keys.append(row[columns[expr.value - 1]])
                    elif isinstance(expr, ColumnRef) and expr.table is None \
                            and any(c.lower() == expr.name.lower()
                                    for c in columns):
                        keys.append(row[next(
                            c for c in columns
                            if c.lower() == expr.name.lower())])
                    else:
                        raise ExecutionError(
                            "ORDER BY after a set operation may only use "
                            "output column names or ordinals")
                return keys

            combined.sort(key=cmp_to_key(
                lambda a, b: self._compare_rows(
                    sort_keys(a), sort_keys(b), query.order_by)))
        return self._apply_limit(combined, query.limit, query.offset), columns

    # -- expression evaluation ---------------------------------------------------

    def _eval(self, expr: Any, env: _Env, outer: tuple = (),
              group: Optional[list] = None) -> Any:
        """Evaluate *expr* in one row environment.

        ``group`` is the list of environments forming the current group when
        evaluating a grouped/aggregate query, else None.  ``outer`` holds
        enclosing queries' environments for correlated subqueries.
        """
        if isinstance(expr, Literal):
            return expr.value
        if isinstance(expr, Parameter):
            if expr.index >= len(self._params):
                raise ExecutionError(
                    f"parameter ?{expr.index + 1} has no supplied value "
                    f"({len(self._params)} parameter(s) given)")
            return self._params[expr.index]
        if isinstance(expr, ColumnRef):
            return self._resolve_column(expr, env, outer)
        if isinstance(expr, UnaryOp):
            if expr.op == "NOT":
                return _sql_not(self._eval(expr.operand, env, outer, group))
            value = self._eval(expr.operand, env, outer, group)
            if value is None:
                return None
            if not _is_number(value):
                raise ExecutionError(
                    f"unary {expr.op} requires a number, got "
                    f"{_type_name(value)} {value!r}")
            return -value if expr.op == "-" else +value
        if isinstance(expr, BinaryOp):
            if expr.op == "AND":
                return _sql_and(self._eval(expr.left, env, outer, group),
                                self._eval(expr.right, env, outer, group))
            if expr.op == "OR":
                return _sql_or(self._eval(expr.left, env, outer, group),
                               self._eval(expr.right, env, outer, group))
            left = self._eval(expr.left, env, outer, group)
            right = self._eval(expr.right, env, outer, group)
            if expr.op in ("=", "<>", "!=", "<", "<=", ">", ">="):
                return _compare(expr.op, left, right)
            return _arithmetic(expr.op, left, right)
        if isinstance(expr, IsExpr):
            value = self._eval(expr.expr, env, outer, group)
            if expr.kind == "NULL":
                result = value is None
            elif expr.kind == "TRUE":
                result = value is True
            else:
                result = value is False
            return not result if expr.negated else result
        if isinstance(expr, BetweenExpr):
            value = self._eval(expr.expr, env, outer, group)
            low = self._eval(expr.low, env, outer, group)
            high = self._eval(expr.high, env, outer, group)
            result = _sql_and(_compare(">=", value, low),
                              _compare("<=", value, high))
            return _sql_not(result) if expr.negated else result
        if isinstance(expr, LikeExpr):
            result = _like_matches(
                self._eval(expr.expr, env, outer, group),
                self._eval(expr.pattern, env, outer, group),
                expr.case_insensitive)
            return _sql_not(result) if expr.negated else result
        if isinstance(expr, InExpr):
            return self._eval_in(expr, env, outer, group)
        if isinstance(expr, CaseExpr):
            for condition, result_expr in expr.whens:
                if _truthy(self._eval(condition, env, outer, group),
                           "CASE WHEN condition"):
                    return self._eval(result_expr, env, outer, group)
            if expr.else_expr is not None:
                return self._eval(expr.else_expr, env, outer, group)
            return None
        if isinstance(expr, CastExpr):
            return _cast(self._eval(expr.expr, env, outer, group),
                         expr.type_name)
        if isinstance(expr, ExistsExpr):
            rows, _columns = self._execute_query(
                expr.subquery, outer=(env,) + tuple(outer))
            return bool(rows)
        if isinstance(expr, SubqueryExpr):
            rows, columns = self._execute_query(
                expr.subquery, outer=(env,) + tuple(outer))
            if len(columns) != 1:
                raise ExecutionError(
                    "a scalar subquery must return exactly one column, "
                    f"got {len(columns)}")
            if not rows:
                return None
            if len(rows) > 1:
                raise ExecutionError(
                    "a scalar subquery returned more than one row")
            return rows[0][columns[0]]
        if isinstance(expr, FuncCall):
            return self._eval_function(expr, env, outer, group)
        if isinstance(expr, Star):
            raise ExecutionError("'*' is only valid in the SELECT list "
                                 "or inside COUNT(*)")
        raise ExecutionError(f"unsupported expression {expr!r}")

    def _eval_in(self, expr: InExpr, env: _Env, outer: tuple,
                 group: Optional[list]) -> Optional[bool]:
        value = self._eval(expr.expr, env, outer, group)
        if expr.subquery is not None:
            rows, columns = self._execute_query(
                expr.subquery, outer=(env,) + tuple(outer))
            if len(columns) != 1:
                raise ExecutionError(
                    "an IN subquery must return exactly one column, "
                    f"got {len(columns)}")
            candidates = [row[columns[0]] for row in rows]
        else:
            candidates = [self._eval(item, env, outer, group)
                          for item in expr.items or []]
        saw_null = value is None
        result: Optional[bool] = False
        for candidate in candidates:
            comparison = _compare("=", value, candidate)
            if comparison is True:
                result = True
                break
            if comparison is None:
                saw_null = True
        else:
            result = None if saw_null else False
        return _sql_not(result) if expr.negated else result

    def _eval_function(self, expr: FuncCall, env: _Env, outer: tuple,
                       group: Optional[list]) -> Any:
        name = expr.name
        if name in AGGREGATE_FUNCTIONS:
            return self._eval_aggregate(expr, env, outer, group)
        if name not in SCALAR_FUNCTIONS:
            known = ", ".join(sorted(SCALAR_FUNCTIONS))
            raise ExecutionError(
                f"unknown function {name} (known scalar functions: {known})")
        if expr.star:
            raise ExecutionError(f"{name}(*) is not valid; only COUNT(*)")
        if expr.distinct:
            raise ExecutionError(
                f"DISTINCT is only valid inside an aggregate, not {name}")
        min_args, max_args, implementation = SCALAR_FUNCTIONS[name]
        if len(expr.args) < min_args or \
                (max_args is not None and len(expr.args) > max_args):
            expected = (str(min_args) if min_args == max_args
                        else f"{min_args}..{max_args or 'n'}")
            raise ExecutionError(
                f"{name} expects {expected} argument(s), "
                f"got {len(expr.args)}")
        # Lazy forms: later arguments are only evaluated when needed.
        if name == "COALESCE":
            for arg in expr.args:
                value = self._eval(arg, env, outer, group)
                if value is not None:
                    return value
            return None
        if name == "IIF":
            branch = expr.args[1] if _truthy(
                self._eval(expr.args[0], env, outer, group),
                "IIF condition") else expr.args[2]
            return self._eval(branch, env, outer, group)
        values = [self._eval(arg, env, outer, group) for arg in expr.args]
        return implementation(values)

    def _eval_aggregate(self, expr: FuncCall, env: _Env, outer: tuple,
                        group: Optional[list]) -> Any:
        if group is None:
            raise ExecutionError(
                f"aggregate {expr.name} is not allowed here (aggregates "
                "belong in SELECT / HAVING / ORDER BY of a grouped query, "
                "and may not be nested)")
        if expr.star:
            if expr.name != "COUNT":
                raise ExecutionError(f"{expr.name}(*) is not valid; "
                                     "only COUNT(*)")
            return len(group)
        if not expr.args:
            raise ExecutionError(f"{expr.name} requires an argument")
        max_args = 2 if expr.name in ("STRING_AGG", "GROUP_CONCAT") else 1
        if len(expr.args) > max_args:
            raise ExecutionError(
                f"{expr.name} expects at most {max_args} argument(s), "
                f"got {len(expr.args)}")
        values = [self._eval(expr.args[0], row_env, outer)
                  for row_env in group]
        if expr.distinct:
            seen: set = set()
            unique = []
            for value in values:
                key = _hashable(value)
                if key not in seen:
                    seen.add(key)
                    unique.append(value)
            values = unique
        extra = [self._eval(arg, env, outer) for arg in expr.args[1:]]
        return _aggregate_values(expr.name, values, extra)

    def _resolve_column(self, ref: ColumnRef, env: _Env, outer: tuple) -> Any:
        unknown_schema = False
        for scope in (env,) + tuple(outer):
            if ref.table is not None:
                bound = scope.get(ref.table.lower())
                if bound is None:
                    continue
                if bound.has_column(ref.name):
                    return bound.value(ref.name)
                if not bound.columns:
                    return None  # empty table with undeclared schema
                raise ExecutionError(
                    f"unknown column {ref.table}.{ref.name} "
                    f"(table {bound.alias!r} has columns: "
                    f"{', '.join(bound.columns)})")
            matches = [bound for bound in scope.values()
                       if bound.has_column(ref.name)]
            if len(matches) > 1:
                aliases = ", ".join(bound.alias for bound in matches)
                raise ExecutionError(
                    f"ambiguous column {ref.name!r} (present in {aliases}); "
                    "qualify it with a table alias")
            if matches:
                return matches[0].value(ref.name)
            if any(not bound.columns for bound in scope.values()):
                unknown_schema = True
        if unknown_schema:
            return None
        available = sorted({column for scope in (env,) + tuple(outer)
                            for bound in scope.values()
                            for column in bound.columns})
        hint = f" (available columns: {', '.join(available)})" \
            if available else ""
        raise ExecutionError(f"unknown column {ref.name!r}{hint}")

    # -- DML / DDL -----------------------------------------------------------------

    def _execute_dml(self, statement: Any) -> int:
        if isinstance(statement, InsertStatement):
            return self._execute_insert(statement)
        if isinstance(statement, UpdateStatement):
            return self._execute_update(statement)
        if isinstance(statement, DeleteStatement):
            return self._execute_delete(statement)
        if isinstance(statement, CreateTableStatement):
            if self.database.exists(statement.table):
                if statement.if_not_exists:
                    return 0
                raise ExecutionError(
                    f"table {statement.table!r} already exists")
            lowered = [c.lower() for c in statement.columns]
            if len(set(lowered)) != len(lowered):
                raise ExecutionError(
                    f"duplicate column name in CREATE TABLE "
                    f"{statement.table!r}")
            self.database.register(statement.table, [],
                                   columns=statement.columns)
            return 0
        if isinstance(statement, DropTableStatement):
            if self.database.drop(statement.table):
                return 0
            if statement.if_exists:
                return 0
            raise ExecutionError(f"unknown table {statement.table!r}")
        raise ExecutionError(f"unsupported statement {statement!r}")

    def _execute_insert(self, statement: InsertStatement) -> int:
        table = self.database.get(statement.table)
        if statement.columns is not None:
            columns = statement.columns
            lowered = [c.lower() for c in columns]
            if len(set(lowered)) != len(lowered):
                raise ExecutionError("duplicate column in INSERT column list")
            if table.columns:
                for column in columns:
                    if table.column_spelling(column) is None:
                        raise ExecutionError(
                            f"unknown column {column!r} for table "
                            f"{table.name!r} (columns: "
                            f"{', '.join(table.columns)})")
            else:
                table.columns = list(columns)
        else:
            if not table.columns:
                raise ExecutionError(
                    f"cannot INSERT into {table.name!r} without a column "
                    "list: the table has no known columns")
            columns = list(table.columns)

        value_rows: list = []
        if statement.rows is not None:
            for exprs in statement.rows:
                if len(exprs) != len(columns):
                    raise ExecutionError(
                        f"INSERT has {len(columns)} column(s) but a VALUES "
                        f"row has {len(exprs)} value(s)")
                if any(_contains_aggregate(e) for e in exprs):
                    raise ExecutionError(
                        "aggregate functions are not allowed in VALUES")
                value_rows.append([self._eval(e, {}, ()) for e in exprs])
        else:
            rows, result_columns = self._execute_query(statement.select, ())
            if len(result_columns) != len(columns):
                raise ExecutionError(
                    f"INSERT has {len(columns)} column(s) but the SELECT "
                    f"returns {len(result_columns)}")
            value_rows = [[row[column] for column in result_columns]
                          for row in rows]

        spellings = [table.ensure_column(column) for column in columns]
        for values in value_rows:
            new_row = {column: None for column in table.columns}
            new_row.update(zip(spellings, values))
            table.rows.append(new_row)
        return len(value_rows)

    def _execute_update(self, statement: UpdateStatement) -> int:
        table = self.database.get(statement.table)
        alias = statement.alias or table.name
        targets = [column for column, _expr in statement.assignments]
        lowered = [c.lower() for c in targets]
        if len(set(lowered)) != len(lowered):
            raise ExecutionError("duplicate column in UPDATE SET list")
        if table.columns:
            for column in targets:
                if table.column_spelling(column) is None:
                    raise ExecutionError(
                        f"unknown column {column!r} for table "
                        f"{table.name!r} (columns: "
                        f"{', '.join(table.columns)})")
        for _column, expr in statement.assignments:
            if _contains_aggregate(expr):
                raise ExecutionError(
                    "aggregate functions are not allowed in UPDATE SET")
        if statement.where is not None \
                and _contains_aggregate(statement.where):
            raise ExecutionError(
                "aggregate functions are not allowed in WHERE")
        spellings = [table.ensure_column(column) for column in targets]

        updated = 0
        for row in table.rows:
            env = {alias.lower(): _BoundTable(alias, table.columns, row)}
            if statement.where is not None and not _truthy(
                    self._eval(statement.where, env, ()), "WHERE condition"):
                continue
            # Evaluate every assignment against the pre-update row.
            values = [self._eval(expr, env, ())
                      for _column, expr in statement.assignments]
            row.update(zip(spellings, values))
            updated += 1
        return updated

    def _execute_delete(self, statement: DeleteStatement) -> int:
        table = self.database.get(statement.table)
        if statement.where is not None \
                and _contains_aggregate(statement.where):
            raise ExecutionError(
                "aggregate functions are not allowed in WHERE")
        if statement.where is None:
            deleted = len(table.rows)
            table.rows[:] = []
            return deleted
        kept = []
        for row in table.rows:
            env = {table.name.lower():
                   _BoundTable(table.name, table.columns, row)}
            if _truthy(self._eval(statement.where, env, ()),
                       "WHERE condition"):
                continue
            kept.append(row)
        deleted = len(table.rows) - len(kept)
        table.rows[:] = kept
        return deleted


def execute_query(sql: str, tables: Any = None,
                  params: Optional[Sequence] = None) -> Any:
    """Run one SQL statement against *tables* (dict or :class:`Database`).

    Convenience wrapper around :class:`QueryEngine`; keep an engine (or a
    ``Database``) around when running several statements so DML/DDL effects
    and declared schemas persist between calls.
    """
    return QueryEngine(tables).execute(sql, params=params)


# Friendly aliases for callers integrating this module into a larger app.
SQLQueryEngine = QueryEngine
run_query = execute_query


def _demo() -> None:  # pragma: no cover - manual smoke demo
    engine = QueryEngine({
        "departments": [
            {"id": 1, "name": "Engineering"},
            {"id": 2, "name": "Sales"},
        ],
        "employees": [
            {"id": 1, "name": "Ada", "dept_id": 1, "salary": 120},
            {"id": 2, "name": "Bo", "dept_id": 1, "salary": 90},
            {"id": 3, "name": "Cy", "dept_id": 2, "salary": 80},
            {"id": 4, "name": "Di", "dept_id": None, "salary": 60},
        ],
    })
    query = """
        SELECT d.name AS department, COUNT(*) AS headcount,
               AVG(e.salary) AS avg_salary
        FROM employees e
        LEFT JOIN departments d ON d.id = e.dept_id
        GROUP BY d.name
        ORDER BY headcount DESC, department
    """
    for row in engine.execute(query):
        print(row)


if __name__ == "__main__":  # pragma: no cover
    _demo()
