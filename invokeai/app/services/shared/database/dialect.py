"""SQL constructs that each backend spells differently, compiled for the backend in use."""

import functools
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from sqlalchemy import (
    Boolean,
    FromClause,
    Insert,
    Integer,
    Join,
    String,
    Table,
    UniqueConstraint,
    bindparam,
    func,
    literal_column,
)
from sqlalchemy.dialects import mysql, postgresql, sqlite
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.compiler import SQLCompiler
from sqlalchemy.sql.elements import ColumnElement
from sqlalchemy.sql.functions import FunctionElement
from sqlalchemy.sql.visitors import InternalTraversal
from sqlalchemy.types import TypeDecorator

from invokeai.app.services.shared.database.engines import (
    MARIADB_BINARY_COLLATION,
    MYSQL_BINARY_COLLATION,
    SERVER_DIALECTS,
)

_SIMPLE_JSON_PATH = re.compile(r"\$(\.[A-Za-z_][A-Za-z0-9_]*)+")
_LIKE_ESCAPE = "\\"


def _require_only_primary_key(table: Table) -> None:
    # MySQL and MariaDB resolve a conflict with any unique key, the other backends only one on the key named. A
    # unique index of the primary key's own columns (some migrated SQLite tables have one) is that same key.
    if not table.primary_key.columns:
        raise ValueError(f"Table {table.name} has no primary key")
    key = set(table.primary_key.columns)
    unique_keys = [
        set(constraint.columns) for constraint in table.constraints if isinstance(constraint, UniqueConstraint)
    ]
    unique_keys += [set(index.columns) for index in table.indexes if index.unique]
    if any(columns != key for columns in unique_keys):
        raise ValueError(f"Table {table.name} has a unique key besides its primary key")


def upsert(dialect_name: str, table: Table, *, update: Sequence[str]) -> Insert:
    """An INSERT into `table` that, where a row with the same primary key exists, sets that row's `update`
    columns to the values it would have inserted instead.

    Execute it with the row's values, keyed by column name. A column's `onupdate` does not apply to the update:
    list `updated_at` in `update` and pass its value. Every unique key of the table must be on the primary key's
    columns, because MySQL and MariaDB update the row a conflict with any unique key finds, the others only on the
    key named.
    """
    _require_only_primary_key(table)
    if dialect_name in SERVER_DIALECTS:
        on_server = mysql.insert(table)
        return on_server.on_duplicate_key_update({name: on_server.inserted[name] for name in update})
    if dialect_name == "sqlite":
        on_sqlite = sqlite.insert(table)
        return on_sqlite.on_conflict_do_update(
            index_elements=list(table.primary_key.columns),
            set_={name: on_sqlite.excluded[name] for name in update},
        )
    if dialect_name == "postgresql":
        on_postgresql = postgresql.insert(table)
        return on_postgresql.on_conflict_do_update(
            index_elements=list(table.primary_key.columns),
            set_={name: on_postgresql.excluded[name] for name in update},
        )
    raise ValueError(f"No upsert for the {dialect_name} dialect")


def upsert_greatest(dialect_name: str, table: Table, column: str) -> Insert:
    """An INSERT into `table` that, where a row with the same primary key exists, raises that row's `column` to the
    value it would have inserted instead, and leaves a greater or equal one as it is.

    One statement, so the comparison is with the latest committed value, under the row's lock. The column must not
    be nullable: the greatest of a NULL and a value is NULL. The table's unique keys are restricted as for `upsert`.
    """
    _require_only_primary_key(table)
    stored = table.c[column]
    if dialect_name in SERVER_DIALECTS:
        on_server = mysql.insert(table)
        return on_server.on_duplicate_key_update({column: func.greatest(stored, on_server.inserted[column])})
    key = list(table.primary_key.columns)
    if dialect_name == "sqlite":
        # With two arguments, SQLite's max() is the greater of them, not an aggregate.
        on_sqlite = sqlite.insert(table)
        return on_sqlite.on_conflict_do_update(
            index_elements=key, set_={column: func.max(stored, on_sqlite.excluded[column])}
        )
    if dialect_name == "postgresql":
        on_postgresql = postgresql.insert(table)
        return on_postgresql.on_conflict_do_update(
            index_elements=key, set_={column: func.greatest(stored, on_postgresql.excluded[column])}
        )
    raise ValueError(f"No upsert_greatest for the {dialect_name} dialect")


def insert_ignore(dialect_name: str, table: Table) -> Insert:
    """An INSERT into `table` that leaves a row with the same primary key as it is instead of failing.

    It skips that conflict only: a NULL, a failed CHECK and a missing foreign key still raise. (SQLite's `INSERT
    OR IGNORE` would skip the first two, MySQL's `INSERT IGNORE` all three.) Its row count does not tell whether
    the row was inserted: a skipped row counts 0 on SQLite and 1 on MySQL and MariaDB, which count the rows found.
    Every unique key must be on the primary key's columns, as for `upsert`.
    """
    _require_only_primary_key(table)
    if dialect_name in SERVER_DIALECTS:
        # MySQL has no DO NOTHING; setting a key column to its own value changes nothing.
        key = next(iter(table.primary_key.columns))
        return mysql.insert(table).on_duplicate_key_update({key.name: key})
    if dialect_name == "sqlite":
        return sqlite.insert(table).on_conflict_do_nothing(index_elements=list(table.primary_key.columns))
    if dialect_name == "postgresql":
        return postgresql.insert(table).on_conflict_do_nothing(index_elements=list(table.primary_key.columns))
    raise ValueError(f"No insert_ignore for the {dialect_name} dialect")


def sql_true() -> ColumnElement[bool]:
    """TRUE as the predicates of SQLite's partial indexes spell it (`WHERE is_intermediate = TRUE`).

    SQLAlchemy renders `true()` as 1 on SQLite, and SQLite's planner uses a partial index only for a query term
    that matches its predicate as written: `is_intermediate = 1` leaves `WHERE is_intermediate = TRUE` unused.
    """
    return literal_column("TRUE", Boolean())


def fixed_limit(count: int) -> ColumnElement[int]:
    """A LIMIT written into the statement, for a count that is the same on every execution, such as a lookup's 1.

    SQLite runs a statement whose LIMIT is a bound parameter 10-20 µs slower, on every execution and with the same
    plan, than one whose LIMIT is a literal. A count the caller chooses stays a bound parameter: each literal would
    be a statement of its own.
    """
    return literal_column(str(int(count)), Integer)


class JsonValue(ColumnElement[Any]):
    """The value at a member path of a JSON document held in a text column, as SQLite's `json_extract()` gives it.

    SQL NULL for a JSON null and for a missing member, and the text of a string, alike on every backend; with
    `integer`, the whole number of an integer member (a server refuses a fraction). Booleans, arrays, objects
    and numbers written with an exponent or trailing zeros come back differently per backend (SQLite gives 1
    for true, a server 'true'), so only strings and integers are compared.

    For the expressions of generated columns. MySQL and MariaDB need the CASE: `JSON_UNQUOTE()` turns a JSON
    null into the text 'null'.
    """

    inherit_cache = False

    def __init__(self, document: str, path: str, *, integer: bool = False) -> None:
        if _SIMPLE_JSON_PATH.fullmatch(path) is None:
            raise ValueError(f"Unsupported JSON path {path!r}: only member paths such as '$.meta.category' are")
        self.document = document
        self.path = path
        self.integer = integer


@compiles(JsonValue, "sqlite")
def _compile_json_value_sqlite(element: JsonValue, compiler: SQLCompiler, **kw: Any) -> str:
    return f"json_extract({compiler.preparer.quote(element.document)}, {_literal(compiler, element.path)})"


@compiles(JsonValue, "mysql")
@compiles(JsonValue, "mariadb")
def _compile_json_value_mysql(element: JsonValue, compiler: SQLCompiler, **kw: Any) -> str:
    extracted = f"JSON_EXTRACT({compiler.preparer.quote(element.document)}, {_literal(compiler, element.path)})"
    value = f"CASE WHEN JSON_TYPE({extracted}) = 'NULL' THEN NULL ELSE JSON_UNQUOTE({extracted}) END"
    return f"CAST({value} AS SIGNED)" if element.integer else value


@compiles(JsonValue, "postgresql")
def _compile_json_value_postgresql(element: JsonValue, compiler: SQLCompiler, **kw: Any) -> str:
    members = "{" + ",".join(element.path.split(".")[1:]) + "}"
    value = f"(CAST({compiler.preparer.quote(element.document)} AS JSONB) #>> {_literal(compiler, members)})"
    return f"CAST({value} AS BIGINT)" if element.integer else value


class JsonString(FunctionElement[str]):
    """The string at a member path of a JSON document in a text column, for a query; SQL NULL when the document is
    no valid JSON, the member is missing, or it holds anything but a string.

    The same on every backend: SQLite's `json_extract()` would give 1 for true where a server gives 'true'.
    """

    inherit_cache = True
    name = "json_string"

    def __init__(self, document: ColumnElement[Any], path: str) -> None:
        if _SIMPLE_JSON_PATH.fullmatch(path) is None:
            raise ValueError(f"Unsupported JSON path {path!r}: only member paths such as '$.meta.category' are")
        super().__init__(document, literal_column(f"'{path}'"))


@compiles(JsonString, "sqlite")
def _compile_json_string_sqlite(element: JsonString, compiler: SQLCompiler, **kw: Any) -> str:
    document, path = (compiler.process(clause, **kw) for clause in element.clauses)
    # Nested, so that json_type() never reads a document json_valid() rejected: it would raise.
    member = f"CASE WHEN json_type({document}, {path}) = 'text' THEN json_extract({document}, {path}) END"
    return f"CASE WHEN json_valid({document}) THEN {member} END"


@compiles(JsonString, "mysql")
@compiles(JsonString, "mariadb")
def _compile_json_string_mysql(element: JsonString, compiler: SQLCompiler, **kw: Any) -> str:
    document, path = (compiler.process(clause, **kw) for clause in element.clauses)
    extracted = f"JSON_EXTRACT({document}, {path})"
    # JSON_TYPE() answers in utf8mb4_bin, which MySQL will not compare with a literal in the connection's collation.
    member = f"CASE WHEN JSON_TYPE({extracted}) = 'STRING' COLLATE utf8mb4_bin THEN JSON_UNQUOTE({extracted}) END"
    return f"CASE WHEN JSON_VALID({document}) THEN {member} END"


def fold_case(text: str) -> str:
    """`text` with each character mapped to its simple lowercase (`Å` to `å`): what SQLite matches by and what the
    stored sort keys hold.

    Character by character: `ß` stays apart from `ss`, the final sigma `ς` from `σ`, and the length never changes. A
    character whose lowercase is more than one character stays as it is (`İ`).

    The stored keys (`workflow_library.name_key`, `fonts.family_key`, `fonts.label_key` and `users.username_key`) hold this
    (the last is unique, and the key a sign-in finds a username by, so a change must also settle collisions): changing the
    function makes them stale, and needs a migration that writes them again.

    A server's LOWER() is not this function: it keeps some characters `fold_case` folds (MariaDB keeps `ẞ`), folds
    some it keeps (`İ`), and its tables are of another Unicode version (MariaDB's differ from Python's much more than
    MySQL's: about 740 code points against about 130 below 0x20000, measured). So a server is never given a pattern
    folded here (see `LikePattern`); only SQLite searches by `fold_case`: exactly for a text with a non-ASCII
    character, and for an ASCII text but for the KELVIN SIGN in a value.
    """
    if text.isascii():
        # The same, without a call per character: the sorts of whole lists fold every name they hold.
        return text.lower()
    return "".join(lowered if len(lowered := character.lower()) == 1 else character for character in text)


# Cased characters exist in the first two planes only (`test_dialect` scans every code point to make a new Unicode
# version fail loudly).
_CASED_CODE_POINTS = 0x20000


def warm_glob_classes() -> None:
    """Builds the table of the GLOB classes (about 15 ms), so that the first search of a text beyond ASCII does not
    build it while it holds the SQLite lock."""
    _preimages()


@functools.cache
def _preimages() -> dict[str, tuple[str, ...]]:
    # The characters `fold_case` maps to another one, grouped by it: every one, the canonical singletons too (the
    # KELVIN SIGN folds to `k`). A scan of the cased planes, made on first need and kept.
    preimages: dict[str, list[str]] = {}
    for code_point in range(_CASED_CODE_POINTS):
        if 0xD800 <= code_point <= 0xDFFF:
            continue
        character = chr(code_point)
        folded = character.lower()
        if len(folded) == 1 and folded != character:
            preimages.setdefault(folded, []).append(character)
    return {folded: tuple(characters) for folded, characters in preimages.items()}


@dataclass(frozen=True, slots=True)
class LikePattern:
    """What a `CaseInsensitiveLike` is matched with: `values`, the parameters to bind (`bind`), and `globs`, the
    statement shape they need: 0 for a LIKE pattern, else the number of GLOB patterns, any one of which matches
    (the statement is built with `CaseInsensitiveLike(column, name, pattern.globs)` and takes `pattern.bind(name,
    globs)` as its parameters).

    On SQLite, a text of ASCII letters (and of characters with no case) is a LIKE pattern of the text in lowercase:
    SQLite's LIKE ignores the case of ASCII letters, and that is all the text needs. It costs what the plain LIKE
    did. One exception: a value that holds the KELVIN SIGN (which `fold_case` folds to `k`) is not found by a text
    with a `k`.

    Any other text is GLOB patterns with a character class for each letter that has other cases, holding every
    character `fold_case` maps to it: `å` becomes a class of `å`, `Å` and the ANGSTROM SIGN, and the `k` of a text
    with other letters one of `k`, `K` and the KELVIN SIGN (GLOB is case sensitive, so the capitals of ASCII letters
    are in it). They match exactly the values whose `fold_case` holds the `fold_case` of the text: no value more,
    none fewer, and no normalization of the text is needed. SQLite has no escape character for GLOB, so `*`, `?` and
    `[` are written as classes of their own.

    A pattern that contains the text starts with `*`, and SQLite skips ahead to the next character of a pattern only
    when that is a literal; after a class it tries every position, several times slower. So when the first letter
    has a class, there is one pattern per member of it, each starting with the member as a literal (`*å...`, `*Å...`).
    A prefix pattern does not start with `*` and has one.

    SQLite refuses a pattern of more than 50,000 bytes, and a pattern is larger than its text: a LIKE pattern is the
    text with `%`, `_` and `\\` escaped (2 bytes each), a GLOB letter with other cases a class of 4 to 10 bytes (about
    12,000 ASCII letters, or 5,000 of the widest, in one text). A pattern over it is NULL, which matches nothing, so
    the search answers instead of failing; but a text that long finds nothing on SQLite where a server finds it. That
    is a limit of SQLite only, for texts of thousands of characters. The API bounds the search texts it takes, so only
    a text that is stored and unbounded, such as a workflow tag, gets here.

    On a server, `values` is the one LIKE pattern of the text as given, which the statement lowers itself. A server's
    LOWER() keeps some characters `fold_case` folds (MariaDB keeps `ẞ`) and folds some it keeps (`İ`), so a pattern
    folded in Python could miss the very value it was taken from there. (MySQL 8.4 lowers `ẞ` to `ß`.)
    """

    values: tuple[Optional[str], ...]
    globs: int

    def __post_init__(self) -> None:
        if len(self.values) != max(self.globs, 1):
            raise ValueError(f"a pattern of {self.globs} GLOB patterns has {len(self.values)} values")

    def bind(self, name: str, globs: int) -> dict[str, Optional[str]]:
        """The parameters of `CaseInsensitiveLike(column, name, globs)`. A statement of another shape than the
        pattern's would drop alternatives of it without an error, so that is an error here."""
        if globs != self.globs:
            raise ValueError(f"the statement takes {globs} GLOB patterns of `{name}`, the pattern has {self.globs}")
        return dict(zip(_bind_names(name, globs), self.values, strict=True))


def _bind_names(name: str, globs: int) -> list[str]:
    """The names of the parameters of `CaseInsensitiveLike(column, name, globs)`: the one of a LIKE pattern, else one
    for each GLOB pattern. The statement and its parameters both take their names from here."""
    return [name if index == 0 else f"{name}_{index}" for index in range(max(globs, 1))]


def bind_no_pattern(name: str, globs: int) -> dict[str, None]:
    """The parameters of `CaseInsensitiveLike(column, name, globs)` that match nothing (a NULL pattern)."""
    return dict.fromkeys(_bind_names(name, globs))


class CaseInsensitiveLike(FunctionElement[bool]):
    """`expression` matches the pattern `name`, ignoring case; see `LikePattern`. `globs` is the pattern's, and part
    of the statement's shape: bind `pattern.bind(name)`.

    On SQLite, `expression LIKE pattern ESCAPE '\\'` or, for GLOB patterns, `expression GLOB pattern` for each of
    them, ORed. On a server, `lower(expression) LIKE lower(pattern) ESCAPE '\\'`, with backslash escaping `%` and `_`
    in the pattern.
    """

    inherit_cache = True
    type = Boolean()
    name = "case_insensitive_like"
    # A condition as it stands: otherwise a WHERE clause compares it with 1, which keeps SQLite from turning a
    # LIKE on an index with its collation into a range of that index.
    _is_implicitly_boolean = True
    _traverse_internals = [
        *FunctionElement._traverse_internals,
        ("globs", InternalTraversal.dp_plain_obj),
    ]

    def __init__(self, expression: ColumnElement[str], name: str, globs: int) -> None:
        super().__init__(expression, *(bindparam(bind_name) for bind_name in _bind_names(name, globs)))
        self.globs = globs


class ContainsText(FunctionElement[bool]):
    """Whether `haystack` contains `needle` as written, case and all; NULL for a NULL needle. `instr()` on SQLite,
    MySQL and MariaDB, `strpos()` on Postgres: a substring test that needs no pattern escaping."""

    inherit_cache = True
    type = Boolean()
    name = "contains_text"
    _is_implicitly_boolean = True

    def __init__(self, haystack: ColumnElement[str], needle: ColumnElement[str]) -> None:
        super().__init__(haystack, needle)


@compiles(ContainsText)
def _compile_contains_text(element: ContainsText, compiler: SQLCompiler, **kw: Any) -> str:
    haystack, needle = (compiler.process(clause, **kw) for clause in element.clauses)
    return f"(instr({haystack}, {needle}) > 0)"


@compiles(ContainsText, "postgresql")
def _compile_contains_text_postgresql(element: ContainsText, compiler: SQLCompiler, **kw: Any) -> str:
    haystack, needle = (compiler.process(clause, **kw) for clause in element.clauses)
    return f"(strpos({haystack}, {needle}) > 0)"


def _escape_like(text: str) -> str:
    escaped = text.replace(_LIKE_ESCAPE, _LIKE_ESCAPE * 2)
    return escaped.replace("%", _LIKE_ESCAPE + "%").replace("_", _LIKE_ESCAPE + "_")


def _glob_class(character: str) -> list[str]:
    """The characters that match `character` in a GLOB pattern: it and everything that folds to it."""
    return [character, *_preimages().get(character, ())]


def _glob_literal(character: str) -> str:
    # `*`, `?` and `[` are the only characters GLOB reads as more than themselves outside a class.
    return f"[{character}]" if character in "*?[" else character


def _glob_character(character: str) -> str:
    members = _glob_class(character)
    return "[" + "".join(members) + "]" if len(members) > 1 else _glob_literal(character)


# SQLite raises "LIKE or GLOB pattern too complex" for a pattern of more than this many bytes.
_SQLITE_MAX_PATTERN_BYTES = 50_000


def _within_sqlite_limit(value: str) -> Optional[str]:
    """`value`, or NULL (which matches nothing) when SQLite would refuse it (see `LikePattern`)."""
    too_long = len(value) > _SQLITE_MAX_PATTERN_BYTES or (
        len(value) > _SQLITE_MAX_PATTERN_BYTES // 10 and len(value.encode()) > _SQLITE_MAX_PATTERN_BYTES
    )
    return None if too_long else value


def _like_pattern(text: str, dialect_name: str, prefix: str, suffix: str, *, glob: bool) -> LikePattern:
    if dialect_name != "sqlite":
        return LikePattern((prefix + _escape_like(text) + suffix,), 0)
    pattern = _sqlite_like_pattern(text, prefix, suffix, glob=glob)
    return LikePattern(tuple(_within_sqlite_limit(value) for value in pattern.values), pattern.globs)


def _sqlite_like_pattern(text: str, prefix: str, suffix: str, *, glob: bool) -> LikePattern:
    if not glob:
        return LikePattern((prefix + _escape_like(text.lower()) + suffix,), 0)
    folded = fold_case(text)
    if not folded:
        return LikePattern(("*",), 1)
    rest = "".join(_glob_character(character) for character in folded[1:])
    if prefix:
        # Starts with `*`: the first letter is a literal in each pattern, so that SQLite skips ahead to it.
        values = tuple("*" + _glob_literal(member) + rest + "*" for member in _glob_class(folded[0]))
    else:
        values = (_glob_character(folded[0]) + rest + "*",)
    return LikePattern(values, len(values))


def _needs_glob(dialect_name: str, texts: Iterable[str]) -> bool:
    return dialect_name == "sqlite" and not all(text.isascii() for text in texts)


def like_prefix(prefix: str, dialect_name: str) -> LikePattern:
    """The `CaseInsensitiveLike` pattern of the values that start with `prefix`; `%`, `_` and `\\` in it match
    only themselves."""
    return _like_pattern(prefix, dialect_name, "", "%", glob=_needs_glob(dialect_name, (prefix,)))


def like_contains(text: str, dialect_name: str) -> LikePattern:
    """The `CaseInsensitiveLike` pattern of the values that contain `text`; `%`, `_` and `\\` in it match only
    themselves."""
    return _like_pattern(text, dialect_name, "%", "%", glob=_needs_glob(dialect_name, (text,)))


def like_contains_any(texts: Sequence[str], dialect_name: str) -> list[LikePattern]:
    """The `like_contains` patterns of `texts`, all of one shape (`globs`): the statement that matches them has one,
    and a statement for each combination would be many. On SQLite one text with a non-ASCII character makes them
    all GLOB patterns, and one with fewer alternatives has NULL (which matches nothing) for the rest."""
    glob = _needs_glob(dialect_name, texts)
    patterns = [_like_pattern(text, dialect_name, "%", "%", glob=glob) for text in texts]
    width = max((pattern.globs for pattern in patterns), default=0)
    return [
        LikePattern((*pattern.values, *[None] * (width - len(pattern.values))), pattern.globs and width)
        for pattern in patterns
    ]


@compiles(CaseInsensitiveLike, "sqlite")
def _compile_case_insensitive_like_sqlite(element: CaseInsensitiveLike, compiler: SQLCompiler, **kw: Any) -> str:
    expression, *patterns = (compiler.process(clause, **kw) for clause in element.clauses)
    if element.globs:
        matches = " OR ".join(f"{expression} GLOB {pattern}" for pattern in patterns)
        return f"({matches})" if len(patterns) > 1 else matches
    return f"{expression} LIKE {patterns[0]} ESCAPE {_literal(compiler, _LIKE_ESCAPE)}"


@compiles(CaseInsensitiveLike)
def _compile_case_insensitive_like(element: CaseInsensitiveLike, compiler: SQLCompiler, **kw: Any) -> str:
    expression, pattern, *_ = (compiler.process(clause, **kw) for clause in element.clauses)
    return f"lower({expression}) LIKE lower({pattern}) ESCAPE {_literal(compiler, _LIKE_ESCAPE)}"


# The longest string a bound set holds on a server: media names are at most 255 characters.
BOUND_SET_MAX_LENGTH = 255


def bound_set(values: Iterable[str] | Iterable[int]) -> str:
    """The parameter of an `InBoundSet`: the values as one JSON array."""
    return json.dumps(sorted(set(values)))


class InBoundSet(FunctionElement[bool]):
    """`expression IN` the strings or integers of a set bound as one parameter (`bound_set`), strings compared as
    stored, case and all.

    A set of any size is one statement and one parameter, where an IN list would bind every value and be a
    statement per length: for sets held in process memory, such as the media names of active queue items, and long
    lists a caller passes. Strings are at most `BOUND_SET_MAX_LENGTH` characters long. SQLite reads the array with
    `json_each()`, MySQL and MariaDB with `JSON_TABLE()`, strings in the tables' binary collation; an integer
    expression reads integers.
    """

    inherit_cache = True
    name = "in_bound_set"
    _is_implicitly_boolean = True

    def __init__(self, expression: ColumnElement[Any], values: ColumnElement[str]) -> None:
        super().__init__(expression, values)


def _of_integers(element: InBoundSet) -> bool:
    column_type = next(iter(element.clauses)).type
    if isinstance(column_type, TypeDecorator):
        column_type = column_type.impl_instance
    return isinstance(column_type, Integer)


@compiles(InBoundSet, "sqlite")
def _compile_in_bound_set_sqlite(element: InBoundSet, compiler: SQLCompiler, **kw: Any) -> str:
    expression, values = (compiler.process(clause, **kw) for clause in element.clauses)
    return f"{expression} IN (SELECT value FROM json_each({values}))"


@compiles(InBoundSet, "mysql")
@compiles(InBoundSet, "mariadb")
def _compile_in_bound_set_server(element: InBoundSet, compiler: SQLCompiler, **kw: Any) -> str:
    expression, values = (compiler.process(clause, **kw) for clause in element.clauses)
    if _of_integers(element):
        column = "value BIGINT PATH '$'"
    else:
        collation = MARIADB_BINARY_COLLATION if compiler.dialect.name == "mariadb" else MYSQL_BINARY_COLLATION
        column = f"value VARCHAR({BOUND_SET_MAX_LENGTH}) CHARACTER SET utf8mb4 COLLATE {collation} PATH '$'"
    return f"{expression} IN (SELECT bound.value FROM JSON_TABLE({values}, '$[*]' COLUMNS ({column})) AS bound)"


@compiles(InBoundSet, "postgresql")
def _compile_in_bound_set_postgresql(element: InBoundSet, compiler: SQLCompiler, **kw: Any) -> str:
    expression, values = (compiler.process(clause, **kw) for clause in element.clauses)
    value = "CAST(value AS BIGINT)" if _of_integers(element) else "value"
    return f"{expression} IN (SELECT {value} FROM jsonb_array_elements_text(CAST({values} AS JSONB)) AS value)"


class KeysetAfter(FunctionElement[bool]):
    """`(first, second) > (first_value, second_value)`: the rows after a keyset position, in that order.

    A row value on SQLite, whose planner starts an index range at it; spelled out elsewhere, since MariaDB does
    not start a range at a row value (`first > a OR (first = a AND second > b)`).
    """

    inherit_cache = True
    name = "keyset_after"
    _is_implicitly_boolean = True

    def __init__(
        self,
        first: ColumnElement[Any],
        second: ColumnElement[Any],
        first_value: ColumnElement[Any],
        second_value: ColumnElement[Any],
    ) -> None:
        super().__init__(first, second, first_value, second_value)


@compiles(KeysetAfter, "sqlite")
def _compile_keyset_after_sqlite(element: KeysetAfter, compiler: SQLCompiler, **kw: Any) -> str:
    first, second, first_value, second_value = (compiler.process(clause, **kw) for clause in element.clauses)
    return f"({first}, {second}) > ({first_value}, {second_value})"


@compiles(KeysetAfter)
def _compile_keyset_after(element: KeysetAfter, compiler: SQLCompiler, **kw: Any) -> str:
    first, second, first_value, second_value = (compiler.process(clause, **kw) for clause in element.clauses)
    return f"({first} > {first_value} OR ({first} = {first_value} AND {second} > {second_value}))"


class Unindexed(FunctionElement[Any]):
    """`column` in a WHERE term that SQLite must not look up through an index: `+column` there, `column` elsewhere.

    SQLite keeps no table statistics, so it takes `queue_id = ?` (or `user_id = ?`) for a selective term and can
    walk an index on it through a queue's whole history, when another term (a status, a batch, an id) finds the few
    rows wanted. The unary plus keeps the term off every index.
    """

    inherit_cache = True
    name = "unindexed"

    def __init__(self, column: ColumnElement[Any]) -> None:
        super().__init__(column)
        self.type = column.type


@compiles(Unindexed, "sqlite")
def _compile_unindexed_sqlite(element: Unindexed, compiler: SQLCompiler, **kw: Any) -> str:
    (column,) = (compiler.process(clause, **kw) for clause in element.clauses)
    return f"+{column}"


@compiles(Unindexed)
def _compile_unindexed(element: Unindexed, compiler: SQLCompiler, **kw: Any) -> str:
    (column,) = (compiler.process(clause, **kw) for clause in element.clauses)
    return column


class OrderedJoin(Join):
    """An inner join that SQLite plans with its left side as the outer loop.

    SQLite never reorders the tables of a CROSS JOIN, so it renders as `left CROSS JOIN right ON ...` there: a
    planner hint that keeps the work proportional to the left side (a board's membership, say, rather than every
    image an index would offer first). Other backends get a plain JOIN and choose the order themselves. Inner only:
    a CROSS JOIN has no outer form.
    """

    inherit_cache = True

    def __init__(self, left: FromClause, right: FromClause, onclause: ColumnElement[bool]) -> None:
        super().__init__(left, right, onclause)


@compiles(OrderedJoin, "sqlite")
def _compile_ordered_join_sqlite(element: OrderedJoin, compiler: SQLCompiler, **kw: Any) -> str:
    # `SQLCompiler.visit_join` with CROSS JOIN for JOIN. The ON clause tells SQLAlchemy's linter that the two sides
    # are joined, as it does for a plain join.
    kw.pop("asfrom", None)
    assert element.onclause is not None
    left = compiler.process(element.left, asfrom=True, **kw)
    right = compiler.process(element.right, asfrom=True, **kw)
    return f"{left} CROSS JOIN {right} ON {compiler.process(element.onclause, **kw)}"


def _literal(compiler: SQLCompiler, value: str) -> str:
    return compiler.render_literal_value(value, String())
