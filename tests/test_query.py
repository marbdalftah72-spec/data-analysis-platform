"""Tests for src/query_sql.py -- run with either:

    python3 -m unittest discover -s tests -v
    python3 tests/test_query.py
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from query_sql import (  # noqa: E402
    Database,
    ExecutionError,
    ParseError,
    QueryEngine,
    SQLError,
    TokenizeError,
    execute_query,
    parse,
    tokenize,
)


def make_tables():
    return {
        "departments": [
            {"id": 1, "name": "Engineering", "budget": 500},
            {"id": 2, "name": "Sales", "budget": 300},
            {"id": 3, "name": "Empty Dept", "budget": 100},
        ],
        "employees": [
            {"id": 1, "name": "Ada", "dept_id": 1, "salary": 120, "manager_id": None},
            {"id": 2, "name": "Bo", "dept_id": 1, "salary": 90, "manager_id": 1},
            {"id": 3, "name": "Cy", "dept_id": 2, "salary": 80, "manager_id": 1},
            {"id": 4, "name": "Di", "dept_id": 2, "salary": None, "manager_id": 3},
            {"id": 5, "name": "Ed", "dept_id": None, "salary": 60, "manager_id": None},
        ],
    }


class EngineTestCase(unittest.TestCase):
    def setUp(self):
        self.tables = make_tables()
        self.engine = QueryEngine(self.tables)

    def q(self, sql, params=None):
        return self.engine.execute(sql, params=params)


class TestTokenizer(EngineTestCase):
    def test_token_kinds_and_values(self):
        tokens = tokenize("SELECT name, 42, 1.5, 'hi' FROM t WHERE a >= 2")
        kinds = [t.kind for t in tokens]
        self.assertEqual(kinds[0], "KEYWORD")
        self.assertEqual(tokens[0].value, "SELECT")
        self.assertIn(("NUMBER", 42), [(t.kind, t.value) for t in tokens])
        self.assertIn(("NUMBER", 1.5), [(t.kind, t.value) for t in tokens])
        self.assertIn(("STRING", "hi"), [(t.kind, t.value) for t in tokens])
        self.assertIn(("OP", ">="), [(t.kind, t.value) for t in tokens])
        self.assertEqual(tokens[-1].kind, "EOF")

    def test_comments_and_escaped_quote(self):
        rows = self.q("-- leading comment\n"
                      "SELECT 'it''s' AS x /* block\ncomment */")
        self.assertEqual(rows, [{"x": "it's"}])

    def test_quoted_identifiers(self):
        engine = QueryEngine({"t": [{"full name": "Ada", "order": 1}]})
        rows = engine.execute('SELECT "full name", [order] FROM t')
        self.assertEqual(rows, [{"full name": "Ada", "order": 1}])

    def test_unterminated_string_raises(self):
        with self.assertRaises(TokenizeError):
            tokenize("SELECT 'oops")

    def test_bad_character_raises_with_position(self):
        with self.assertRaises(TokenizeError) as ctx:
            tokenize("SELECT a # b")
        self.assertEqual(ctx.exception.line, 1)
        self.assertGreater(ctx.exception.column, 1)


class TestBasicSelect(EngineTestCase):
    def test_select_star_and_where(self):
        rows = self.q("SELECT * FROM employees WHERE dept_id = 1 ORDER BY id")
        self.assertEqual([r["name"] for r in rows], ["Ada", "Bo"])
        self.assertEqual(rows[0]["salary"], 120)

    def test_case_insensitive_keywords_tables_columns(self):
        rows = self.q("select NAME from EMPLOYEES where Id = 3")
        self.assertEqual(rows, [{"NAME": "Cy"}])

    def test_aliases_with_and_without_as(self):
        rows = self.q("SELECT name AS n, salary s FROM employees WHERE id = 1")
        self.assertEqual(rows, [{"n": "Ada", "s": 120}])

    def test_select_without_from(self):
        self.assertEqual(self.q("SELECT 1 + 2 * 3 AS v"), [{"v": 7}])
        self.assertEqual(self.q("SELECT (1 + 2) * 3 AS v"), [{"v": 9}])

    def test_arithmetic_and_division_by_zero(self):
        rows = self.q("SELECT 5 / 2 AS a, 5 % 2 AS b, 1 / 0 AS c, -3 AS d")
        self.assertEqual(rows, [{"a": 2.5, "b": 1, "c": None, "d": -3}])

    def test_string_concat(self):
        rows = self.q("SELECT name || ' #' || id AS label FROM employees "
                      "WHERE id = 2")
        self.assertEqual(rows, [{"label": "Bo #2"}])

    def test_distinct(self):
        rows = self.q("SELECT DISTINCT dept_id FROM employees "
                      "ORDER BY dept_id")
        self.assertEqual([r["dept_id"] for r in rows], [1, 2, None])

    def test_duplicate_output_names_disambiguated(self):
        rows = self.q("SELECT id, id FROM employees WHERE id = 1")
        self.assertEqual(rows, [{"id": 1, "id_2": 1}])

    def test_sparse_rows_read_missing_keys_as_null(self):
        engine = QueryEngine({"t": [{"a": 1}, {"a": 2, "b": 9}]})
        rows = engine.execute("SELECT a, b FROM t ORDER BY a")
        self.assertEqual(rows, [{"a": 1, "b": None}, {"a": 2, "b": 9}])

    def test_parameters(self):
        rows = self.q("SELECT name FROM employees "
                      "WHERE dept_id = ? AND salary > ?", params=(1, 100))
        self.assertEqual(rows, [{"name": "Ada"}])
        with self.assertRaises(ExecutionError):
            self.q("SELECT name FROM employees WHERE id = ?")

    def test_execute_query_convenience(self):
        rows = execute_query("SELECT COUNT(*) AS n FROM employees",
                             make_tables())
        self.assertEqual(rows, [{"n": 5}])


class TestWhereExpressions(EngineTestCase):
    def test_and_or_not_precedence(self):
        rows = self.q("SELECT name FROM employees WHERE dept_id = 2 "
                      "OR dept_id = 1 AND salary > 100 ORDER BY id")
        self.assertEqual([r["name"] for r in rows], ["Ada", "Cy", "Di"])
        rows = self.q("SELECT name FROM employees "
                      "WHERE NOT (dept_id = 1) ORDER BY id")
        self.assertEqual([r["name"] for r in rows], ["Cy", "Di"])

    def test_null_three_valued_logic(self):
        # salary NULL: neither > 0 nor NOT (> 0) keeps Di.
        rows = self.q("SELECT name FROM employees WHERE salary > 0 ORDER BY id")
        self.assertNotIn("Di", [r["name"] for r in rows])
        rows = self.q("SELECT name FROM employees "
                      "WHERE NOT (salary > 0) ORDER BY id")
        self.assertEqual(rows, [])
        rows = self.q("SELECT name FROM employees WHERE salary IS NULL")
        self.assertEqual(rows, [{"name": "Di"}])
        rows = self.q("SELECT name FROM employees "
                      "WHERE manager_id IS NOT NULL ORDER BY id")
        self.assertEqual([r["name"] for r in rows], ["Bo", "Cy", "Di"])

    def test_in_list_and_not_in(self):
        rows = self.q("SELECT name FROM employees WHERE id IN (1, 3, 5) "
                      "ORDER BY id")
        self.assertEqual([r["name"] for r in rows], ["Ada", "Cy", "Ed"])
        rows = self.q("SELECT name FROM employees WHERE id NOT IN (1, 3, 5) "
                      "ORDER BY id")
        self.assertEqual([r["name"] for r in rows], ["Bo", "Di"])

    def test_in_with_null_is_unknown(self):
        # 2 IN (1, NULL) is UNKNOWN, so no row; 1 IN (1, NULL) is TRUE.
        self.assertEqual(self.q("SELECT 1 AS x WHERE 2 IN (1, NULL)"), [])
        self.assertEqual(self.q("SELECT 1 AS x WHERE 1 IN (1, NULL)"),
                         [{"x": 1}])

    def test_between(self):
        rows = self.q("SELECT name FROM employees "
                      "WHERE salary BETWEEN 80 AND 100 ORDER BY id")
        self.assertEqual([r["name"] for r in rows], ["Bo", "Cy"])
        rows = self.q("SELECT name FROM employees "
                      "WHERE salary NOT BETWEEN 80 AND 100 ORDER BY id")
        self.assertEqual([r["name"] for r in rows], ["Ada", "Ed"])

    def test_like_and_ilike(self):
        rows = self.q("SELECT name FROM employees WHERE name LIKE 'A%'")
        self.assertEqual(rows, [{"name": "Ada"}])
        rows = self.q("SELECT name FROM employees WHERE name LIKE '_o'")
        self.assertEqual(rows, [{"name": "Bo"}])
        rows = self.q("SELECT name FROM employees WHERE name ILIKE 'a%'")
        self.assertEqual(rows, [{"name": "Ada"}])
        rows = self.q(r"SELECT 1 AS x WHERE 'a%b' LIKE 'a\%b'")
        self.assertEqual(rows, [{"x": 1}])

    def test_comparison_operators(self):
        rows = self.q("SELECT name FROM employees WHERE salary <> 90 "
                      "AND salary != 80 ORDER BY id")
        self.assertEqual([r["name"] for r in rows], ["Ada", "Ed"])
        rows = self.q("SELECT name FROM employees WHERE salary >= 90 "
                      "ORDER BY id")
        self.assertEqual([r["name"] for r in rows], ["Ada", "Bo"])


class TestJoins(EngineTestCase):
    def test_inner_join(self):
        rows = self.q(
            "SELECT e.name AS emp, d.name AS dept FROM employees e "
            "JOIN departments d ON d.id = e.dept_id ORDER BY e.id")
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0], {"emp": "Ada", "dept": "Engineering"})
        self.assertEqual(rows[-1], {"emp": "Di", "dept": "Sales"})

    def test_left_join_null_extends(self):
        rows = self.q(
            "SELECT e.name AS emp, d.name AS dept FROM employees e "
            "LEFT JOIN departments d ON d.id = e.dept_id ORDER BY e.id")
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[-1], {"emp": "Ed", "dept": None})

    def test_right_and_full_join(self):
        rows = self.q(
            "SELECT d.name AS dept, e.name AS emp FROM employees e "
            "RIGHT JOIN departments d ON d.id = e.dept_id ORDER BY dept, emp")
        self.assertIn({"dept": "Empty Dept", "emp": None}, rows)
        self.assertEqual(len(rows), 5)  # Ed (no dept) is dropped
        rows = self.q(
            "SELECT d.name AS dept, e.name AS emp FROM employees e "
            "FULL OUTER JOIN departments d ON d.id = e.dept_id")
        self.assertEqual(len(rows), 6)  # 4 matched + Ed + Empty Dept
        self.assertIn({"dept": None, "emp": "Ed"}, rows)
        self.assertIn({"dept": "Empty Dept", "emp": None}, rows)

    def test_cross_and_comma_join(self):
        rows = self.q("SELECT COUNT(*) AS n FROM employees "
                      "CROSS JOIN departments")
        self.assertEqual(rows, [{"n": 15}])
        rows = self.q("SELECT COUNT(*) AS n FROM employees e, departments d "
                      "WHERE d.id = e.dept_id")
        self.assertEqual(rows, [{"n": 4}])

    def test_self_join(self):
        rows = self.q(
            "SELECT e.name AS emp, m.name AS mgr FROM employees e "
            "LEFT JOIN employees m ON m.id = e.manager_id ORDER BY e.id")
        self.assertEqual(rows[0], {"emp": "Ada", "mgr": None})
        self.assertEqual(rows[1], {"emp": "Bo", "mgr": "Ada"})
        self.assertEqual(rows[3], {"emp": "Di", "mgr": "Cy"})

    def test_qualified_star(self):
        rows = self.q("SELECT e.* FROM employees e JOIN departments d "
                      "ON d.id = e.dept_id WHERE e.id = 1")
        self.assertEqual(rows[0]["name"], "Ada")
        self.assertNotIn("budget", rows[0])

    def test_ambiguous_column_raises(self):
        with self.assertRaises(ExecutionError):
            self.q("SELECT name FROM employees e JOIN departments d "
                   "ON d.id = e.dept_id")

    def test_duplicate_alias_raises(self):
        with self.assertRaises(ExecutionError):
            self.q("SELECT * FROM employees e JOIN departments e "
                   "ON e.id = e.dept_id")


class TestGroupByAggregates(EngineTestCase):
    def test_group_by_with_aggregates(self):
        rows = self.q(
            "SELECT dept_id, COUNT(*) AS n, SUM(salary) AS total, "
            "AVG(salary) AS avg_sal, MIN(salary) AS lo, MAX(salary) AS hi "
            "FROM employees GROUP BY dept_id ORDER BY dept_id")
        self.assertEqual(rows[0], {"dept_id": 1, "n": 2, "total": 210,
                                   "avg_sal": 105.0, "lo": 90, "hi": 120})
        # Di's NULL salary is ignored by SUM/AVG but counted by COUNT(*).
        self.assertEqual(rows[1]["n"], 2)
        self.assertEqual(rows[1]["total"], 80)
        self.assertEqual(rows[2]["dept_id"], None)

    def test_having(self):
        rows = self.q(
            "SELECT dept_id, COUNT(*) AS n FROM employees "
            "GROUP BY dept_id HAVING COUNT(*) > 1 AND SUM(salary) > 100 "
            "ORDER BY dept_id")
        self.assertEqual(rows, [{"dept_id": 1, "n": 2}])

    def test_aggregate_without_group_by_and_empty_table(self):
        rows = self.q("SELECT COUNT(*) AS n, COUNT(salary) AS paid, "
                      "COUNT(DISTINCT dept_id) AS depts FROM employees")
        self.assertEqual(rows, [{"n": 5, "paid": 4, "depts": 2}])
        engine = QueryEngine({})
        engine.register("empty", [], columns=["id", "v"])
        rows = engine.execute("SELECT COUNT(*) AS n, SUM(v) AS s FROM empty")
        self.assertEqual(rows, [{"n": 0, "s": None}])
        rows = engine.execute("SELECT v, COUNT(*) AS n FROM empty GROUP BY v")
        self.assertEqual(rows, [])

    def test_count_distinct_and_sum_distinct(self):
        rows = self.q("SELECT COUNT(DISTINCT manager_id) AS mgrs, "
                      "SUM(DISTINCT dept_id) AS s FROM employees")
        self.assertEqual(rows, [{"mgrs": 2, "s": 3}])

    def test_string_agg_and_median(self):
        rows = self.q(
            "SELECT STRING_AGG(name, ',') AS names, MEDIAN(salary) AS med "
            "FROM employees WHERE dept_id = 1")
        self.assertEqual(rows, [{"names": "Ada,Bo", "med": 105.0}])

    def test_group_by_expression_and_join(self):
        rows = self.q(
            "SELECT d.name AS dept, COUNT(*) AS n FROM employees e "
            "LEFT JOIN departments d ON d.id = e.dept_id "
            "GROUP BY d.name ORDER BY n DESC, dept")
        self.assertEqual(rows[0], {"dept": "Engineering", "n": 2})
        self.assertEqual(rows[-1], {"dept": None, "n": 1})

    def test_group_by_and_having_may_use_aliases(self):
        rows = self.q("SELECT dept_id AS d, COUNT(*) AS n FROM employees "
                      "GROUP BY d HAVING n > 1 ORDER BY d")
        self.assertEqual(rows, [{"d": 1, "n": 2}, {"d": 2, "n": 2}])

    def test_strict_grouping_raises(self):
        with self.assertRaises(ExecutionError):
            self.q("SELECT name, COUNT(*) AS n FROM employees "
                   "GROUP BY dept_id")

    def test_aggregate_in_where_raises(self):
        with self.assertRaises(ExecutionError):
            self.q("SELECT name FROM employees WHERE COUNT(*) > 1")

    def test_nested_aggregate_raises(self):
        with self.assertRaises(ExecutionError):
            self.q("SELECT SUM(COUNT(*)) AS x FROM employees")


class TestOrderLimit(EngineTestCase):
    def test_order_by_desc_nulls_default(self):
        rows = self.q("SELECT name, salary FROM employees "
                      "ORDER BY salary DESC")
        # DESC defaults to NULLS FIRST (PostgreSQL convention).
        self.assertEqual(rows[0]["name"], "Di")
        self.assertEqual(rows[1]["name"], "Ada")
        rows = self.q("SELECT name FROM employees "
                      "ORDER BY salary ASC NULLS FIRST")
        self.assertEqual(rows[0]["name"], "Di")
        rows = self.q("SELECT name FROM employees ORDER BY salary ASC")
        self.assertEqual(rows[-1]["name"], "Di")

    def test_order_by_alias_ordinal_and_expression(self):
        rows = self.q("SELECT name, salary * 2 AS dbl FROM employees "
                      "WHERE salary IS NOT NULL ORDER BY dbl DESC LIMIT 2")
        self.assertEqual([r["name"] for r in rows], ["Ada", "Bo"])
        rows = self.q("SELECT name FROM employees ORDER BY 1 DESC LIMIT 1")
        self.assertEqual(rows, [{"name": "Ed"}])
        rows = self.q("SELECT name FROM employees "
                      "ORDER BY LENGTH(name), name DESC")
        self.assertEqual(rows[0]["name"], "Ed")

    def test_limit_offset(self):
        rows = self.q("SELECT name FROM employees ORDER BY id "
                      "LIMIT 2 OFFSET 1")
        self.assertEqual([r["name"] for r in rows], ["Bo", "Cy"])
        rows = self.q("SELECT name FROM employees ORDER BY id LIMIT 0")
        self.assertEqual(rows, [])
        with self.assertRaises(ParseError):
            self.q("SELECT name FROM employees LIMIT -1")
        with self.assertRaises(ParseError):
            self.q("SELECT name FROM employees LIMIT 1.5")


class TestFunctionsAndCase(EngineTestCase):
    def test_scalar_string_functions(self):
        rows = self.q("SELECT UPPER('ab') AS a, LOWER('AB') AS b, "
                      "LENGTH('hello') AS c, TRIM('  x ') AS d, "
                      "SUBSTRING('hello', 2, 3) AS e, "
                      "REPLACE('aaa', 'a', 'b') AS f, "
                      "LEFT('hello', 2) AS g, RIGHT('hello', 2) AS h, "
                      "CONCAT('a', NULL, 'b') AS i")
        self.assertEqual(rows, [{"a": "AB", "b": "ab", "c": 5, "d": "x",
                                 "e": "ell", "f": "bbb", "g": "he",
                                 "h": "lo", "i": "ab"}])

    def test_scalar_numeric_functions(self):
        rows = self.q("SELECT ABS(-3) AS a, ROUND(2.5) AS b, "
                      "ROUND(2.567, 2) AS c, FLOOR(1.9) AS d, "
                      "CEIL(1.1) AS e, MOD(7, 3) AS f, "
                      "COALESCE(NULL, 9) AS g, NULLIF(4, 4) AS h, "
                      "GREATEST(1, 9, 3) AS i, LEAST(1, 9, 3) AS j")
        self.assertEqual(rows, [{"a": 3, "b": 3.0, "c": 2.57, "d": 1,
                                 "e": 2, "f": 1, "g": 9, "h": None,
                                 "i": 9, "j": 1}])

    def test_case_searched_and_simple(self):
        rows = self.q(
            "SELECT name, CASE WHEN salary >= 100 THEN 'high' "
            "WHEN salary IS NULL THEN 'unknown' ELSE 'low' END AS band "
            "FROM employees ORDER BY id")
        self.assertEqual([r["band"] for r in rows],
                         ["high", "low", "low", "unknown", "low"])
        rows = self.q("SELECT CASE dept_id WHEN 1 THEN 'eng' "
                      "WHEN 2 THEN 'sales' ELSE 'none' END AS d "
                      "FROM employees WHERE id = 5")
        self.assertEqual(rows, [{"d": "none"}])

    def test_cast(self):
        rows = self.q("SELECT CAST('42' AS INT) AS a, "
                      "CAST(3.9 AS INT) AS b, CAST(7 AS TEXT) AS c, "
                      "CAST('true' AS BOOLEAN) AS d")
        self.assertEqual(rows, [{"a": 42, "b": 3, "c": "7", "d": True}])
        with self.assertRaises(ExecutionError):
            self.q("SELECT CAST('abc' AS INT) AS a")

    def test_date_parts_and_extract(self):
        rows = self.q("SELECT YEAR('2026-12-18') AS y, "
                      "EXTRACT(MONTH FROM '2026-12-18') AS m, "
                      "DAY('2026-12-18') AS d")
        self.assertEqual(rows, [{"y": 2026, "m": 12, "d": 18}])

    def test_unknown_function_and_arity(self):
        with self.assertRaises(ExecutionError):
            self.q("SELECT NOPE(1) AS x")
        with self.assertRaises(ExecutionError):
            self.q("SELECT UPPER('a', 'b') AS x")


class TestSubqueriesAndSets(EngineTestCase):
    def test_in_subquery(self):
        rows = self.q("SELECT name FROM employees WHERE dept_id IN "
                      "(SELECT id FROM departments WHERE budget > 400) "
                      "ORDER BY id")
        self.assertEqual([r["name"] for r in rows], ["Ada", "Bo"])

    def test_scalar_subquery(self):
        rows = self.q("SELECT name FROM employees WHERE salary > "
                      "(SELECT AVG(salary) FROM employees) ORDER BY id")
        self.assertEqual([r["name"] for r in rows], ["Ada", "Bo"])

    def test_correlated_exists(self):
        rows = self.q(
            "SELECT d.name AS dept FROM departments d WHERE EXISTS "
            "(SELECT 1 FROM employees e WHERE e.dept_id = d.id) "
            "ORDER BY d.id")
        self.assertEqual([r["dept"] for r in rows],
                         ["Engineering", "Sales"])

    def test_correlated_scalar_subquery(self):
        rows = self.q(
            "SELECT d.name AS dept, (SELECT COUNT(*) FROM employees e "
            "WHERE e.dept_id = d.id) AS n FROM departments d ORDER BY d.id")
        self.assertEqual(rows, [{"dept": "Engineering", "n": 2},
                                {"dept": "Sales", "n": 2},
                                {"dept": "Empty Dept", "n": 0}])

    def test_derived_table(self):
        rows = self.q(
            "SELECT dept_id, n FROM (SELECT dept_id, COUNT(*) AS n "
            "FROM employees GROUP BY dept_id) AS counts "
            "WHERE n > 1 ORDER BY dept_id")
        self.assertEqual(rows, [{"dept_id": 1, "n": 2},
                                {"dept_id": 2, "n": 2}])

    def test_derived_table_requires_alias(self):
        with self.assertRaises(ParseError):
            self.q("SELECT * FROM (SELECT 1 AS x)")

    def test_union_and_union_all(self):
        rows = self.q("SELECT name FROM employees WHERE id = 1 "
                      "UNION SELECT name FROM employees WHERE id = 1")
        self.assertEqual(rows, [{"name": "Ada"}])
        rows = self.q("SELECT name FROM employees WHERE id = 1 "
                      "UNION ALL SELECT name FROM employees WHERE id = 1")
        self.assertEqual(len(rows), 2)

    def test_intersect_except_and_set_order_limit(self):
        rows = self.q("SELECT dept_id FROM employees "
                      "INTERSECT SELECT id FROM departments "
                      "ORDER BY 1")
        self.assertEqual(rows, [{"dept_id": 1}, {"dept_id": 2}])
        rows = self.q("SELECT id FROM departments "
                      "EXCEPT SELECT dept_id FROM employees")
        self.assertEqual(rows, [{"id": 3}])
        rows = self.q("SELECT name FROM employees UNION "
                      "SELECT name FROM departments ORDER BY name LIMIT 2")
        self.assertEqual(rows, [{"name": "Ada"}, {"name": "Bo"}])

    def test_set_arity_mismatch_raises(self):
        with self.assertRaises(ExecutionError):
            self.q("SELECT id, name FROM employees UNION "
                   "SELECT id FROM departments")


class TestDmlDdl(EngineTestCase):
    def test_insert_values_and_visibility(self):
        affected = self.q("INSERT INTO departments (id, name, budget) "
                          "VALUES (4, 'Ops', 50), (5, 'HR', 40)")
        self.assertEqual(affected, 2)
        self.assertEqual(len(self.tables["departments"]), 5)
        rows = self.q("SELECT name FROM departments WHERE id = 4")
        self.assertEqual(rows, [{"name": "Ops"}])

    def test_insert_select_and_partial_columns(self):
        affected = self.q("INSERT INTO departments (id, name) "
                          "SELECT id + 10, name || ' copy' FROM departments "
                          "WHERE id = 1")
        self.assertEqual(affected, 1)
        rows = self.q("SELECT name, budget FROM departments WHERE id = 11")
        self.assertEqual(rows, [{"name": "Engineering copy", "budget": None}])

    def test_update_and_delete(self):
        affected = self.q("UPDATE employees SET salary = salary + 10 "
                          "WHERE dept_id = 1")
        self.assertEqual(affected, 2)
        rows = self.q("SELECT salary FROM employees WHERE id = 1")
        self.assertEqual(rows, [{"salary": 130}])
        affected = self.q("DELETE FROM employees WHERE salary IS NULL")
        self.assertEqual(affected, 1)
        self.assertEqual(self.q("SELECT COUNT(*) AS n FROM employees"),
                         [{"n": 4}])

    def test_create_insert_drop_table(self):
        self.assertEqual(
            self.q("CREATE TABLE notes (id INT PRIMARY KEY, "
                   "body VARCHAR(50) NOT NULL)"), 0)
        self.assertEqual(
            self.q("CREATE TABLE IF NOT EXISTS notes (id INT)"), 0)
        with self.assertRaises(ExecutionError):
            self.q("CREATE TABLE notes (id INT)")
        self.q("INSERT INTO notes VALUES (1, 'hello')")
        self.assertEqual(self.q("SELECT body FROM notes"),
                         [{"body": "hello"}])
        self.assertEqual(self.q("DROP TABLE notes"), 0)
        self.assertEqual(self.q("DROP TABLE IF EXISTS notes"), 0)
        with self.assertRaises(ExecutionError):
            self.q("SELECT * FROM notes")

    def test_create_table_with_table_constraint(self):
        self.q("CREATE TABLE pairs (a INT, b TEXT DEFAULT 'x', "
               "PRIMARY KEY (a), UNIQUE (b))")
        self.q("INSERT INTO pairs VALUES (1, 'one')")
        self.assertEqual(self.q("SELECT * FROM pairs"),
                         [{"a": 1, "b": "one"}])

    def test_execute_script(self):
        results = self.engine.execute_script(
            "CREATE TABLE t (a INT); INSERT INTO t VALUES (1), (2); "
            "SELECT SUM(a) AS s FROM t;")
        self.assertEqual(results, [0, 2, [{"s": 3}]])

    def test_describe_and_explain(self):
        info = self.engine.describe_table("employees")
        self.assertEqual(info["row_count"], 5)
        salary = next(c for c in info["columns"] if c["name"] == "salary")
        self.assertEqual(salary["null_count"], 1)
        plan = self.engine.explain(
            "SELECT dept_id, COUNT(*) AS n FROM employees "
            "WHERE salary > 0 GROUP BY dept_id HAVING COUNT(*) > 1 "
            "ORDER BY n LIMIT 3")
        self.assertEqual(plan["statement"], "SELECT")
        self.assertEqual(plan["aggregates"], ["COUNT"])
        self.assertEqual(plan["limit"], 3)
        self.assertTrue(plan["has_where"])


class TestErrors(EngineTestCase):
    def test_unknown_table_and_column(self):
        with self.assertRaises(ExecutionError):
            self.q("SELECT * FROM nope")
        with self.assertRaises(ExecutionError):
            self.q("SELECT nope FROM employees")
        with self.assertRaises(ExecutionError):
            self.q("SELECT e.nope FROM employees e")

    def test_parse_errors(self):
        for sql in ("SELECT FROM employees",
                    "SELECT name FROM",
                    "SELEC name FROM employees",
                    "SELECT name FROM employees WHERE",
                    "SELECT name FROM employees ORDER BY",
                    "SELECT name FROM employees; SELECT 1"):
            with self.assertRaises(ParseError, msg=sql):
                parse(sql)

    def test_type_mismatch_comparison(self):
        with self.assertRaises(ExecutionError):
            self.q("SELECT name FROM employees WHERE salary = '120'")
        rows = self.q("SELECT name FROM employees "
                      "WHERE salary = CAST('120' AS INT)")
        self.assertEqual(rows, [{"name": "Ada"}])

    def test_where_must_be_boolean(self):
        with self.assertRaises(ExecutionError):
            self.q("SELECT name FROM employees WHERE salary")

    def test_all_errors_are_sql_errors(self):
        for sql in ("SELECT 'unterminated", "SELECT FROM t",
                    "SELECT * FROM missing"):
            with self.assertRaises(SQLError, msg=sql):
                self.q(sql)

    def test_database_object_reuse(self):
        database = Database(make_tables())
        engine = QueryEngine(database)
        engine.execute("DELETE FROM employees WHERE id = 5")
        self.assertEqual(len(database.get("employees").rows), 4)
        self.assertIn("employees", database)


if __name__ == "__main__":
    unittest.main(verbosity=2)
