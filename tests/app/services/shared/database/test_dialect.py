"""Constructs of `dialect.py` beyond what the query modules exercise on every backend."""

import random
import sys
import unicodedata

import pytest
from sqlalchemy import Column, Index, Integer, MetaData, String, Table, bindparam, insert, select
from sqlalchemy.dialects import mysql, postgresql, sqlite
from sqlalchemy.engine import Dialect

from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.dialect import (
    CaseInsensitiveLike,
    InBoundSet,
    LikePattern,
    bound_set,
    fixed_limit,
    fold_case,
    insert_ignore,
    like_contains,
    like_contains_any,
    like_prefix,
    upsert,
    upsert_greatest,
)
from invokeai.app.services.shared.database.schema.client_state import client_state
from invokeai.app.services.shared.database.schema.images import images
from invokeai.app.services.shared.database.schema.session_queue import session_queue, session_queue_turns
from invokeai.app.services.shared.database.schema.users import users


def test_an_upsert_refuses_a_table_with_a_unique_key_besides_its_primary_key() -> None:
    # MySQL would update the row whichever unique key matched; the other backends only on the primary key.
    with pytest.raises(ValueError, match="unique key besides its primary key"):
        upsert("sqlite", users, update=["username"])


def test_an_insert_ignore_refuses_a_table_with_a_unique_key_besides_its_primary_key() -> None:
    # MySQL would skip the row whichever unique key matched; the other backends only on the primary key.
    with pytest.raises(ValueError, match="unique key besides its primary key"):
        insert_ignore("sqlite", users)


def _keyed_table(*unique_index_columns: str) -> Table:
    table = Table("keyed", MetaData(), Column("name", String(10), primary_key=True), Column("value", Integer))
    if unique_index_columns:
        Index("keyed_unique", *(table.c[name] for name in unique_index_columns), unique=True)
    return table


def test_a_unique_index_of_the_primary_key_columns_is_that_same_key() -> None:
    # Some migrated SQLite tables index their primary key once more, uniquely (images.image_name).
    table = _keyed_table("name")

    sql = str(insert_ignore("sqlite", table).compile(dialect=sqlite.dialect()))
    upsert("sqlite", table, update=["value"])

    assert "ON CONFLICT (name) DO NOTHING" in sql


@pytest.mark.parametrize("columns", [("value",), ("name", "value")])
def test_a_unique_index_of_other_columns_is_refused(columns: tuple[str, ...]) -> None:
    # A key on more columns than the primary key's is another key too: MySQL resolves a conflict on either.
    with pytest.raises(ValueError, match="unique key besides its primary key"):
        insert_ignore("sqlite", _keyed_table(*columns))


def test_an_upsert_refuses_a_table_without_a_primary_key() -> None:
    table = Table("no_key", MetaData(), Column("value", Integer))

    with pytest.raises(ValueError, match="no primary key"):
        upsert("sqlite", table, update=["value"])


@pytest.mark.parametrize("dialect", [sqlite.dialect(), mysql.dialect()])
def test_a_case_insensitive_like_is_a_condition_as_it_stands(dialect: object) -> None:
    # Compared with 1, a LIKE keeps SQLite from searching an index with its collation by range.
    statement = select(client_state.c.key).where(CaseInsensitiveLike(client_state.c.key, "pattern", 0))

    sql = str(statement.compile(dialect=dialect))  # type: ignore[arg-type]

    assert "LIKE" in sql and not sql.rstrip().endswith(("= 1", "= true"))


def test_fold_case_lowers_each_character_on_its_own() -> None:
    assert fold_case("ÅLAND Åland") == "åland åland"
    # A character whose lowercase is longer stays as it is.
    assert fold_case("İ") == "İ"
    assert fold_case("\u212a") == "k"  # KELVIN SIGN
    assert fold_case("ΑΣ") == "ασ"  # no final sigma
    assert fold_case("ß") == "ß"
    assert fold_case("Hello, World_1%") == "hello, world_1%"


def test_the_unicode_version_is_the_one_the_stored_sort_keys_were_written_with() -> None:
    # `fold_case` is Python's `str.lower()`, which follows the Unicode version of the interpreter. The sort keys that
    # `workflow_library` and `fonts` store hold its result, so a version that changes a lowercase leaves them stale
    # (the order differs from a freshly written key's). So does `users.username_key`, which is unique and the key a
    # sign-in finds a username by: a stale one breaks that sign-in and lets two usernames collide. When this fails after an upgrade of Python, compare the
    # `fold_case` of every code point between the two versions: if one differs, write a migration that recomputes the
    # keys (`2026_11_23_add_case_folded_name_keys` is the model) before changing the version here.
    assert unicodedata.unidata_version == "15.0.0"


def test_no_character_beyond_the_scanned_planes_has_a_lowercase() -> None:
    # The pattern of a text with other letters scans code points below 0x20000: a new Unicode version with cased
    # letters above fails here.
    assert [hex(x) for x in range(0x20000, sys.maxunicode + 1) if chr(x).lower() != chr(x)] == []


_STORED = [
    "Åland",
    "xxåLAND",
    "Aland",
    "aland",
    "50%",
    "a_b",
    "a\\b",
    "ab",
    "İstanbul",
    "STRAẞE",
    "Ångstrom",  # ANGSTROM SIGN
    "Kelvin",
    "Kelvin",  # KELVIN SIGN
    "x*y",
    "x?y",
    "[å]",
    "xyz",
]


def _store(database: Database, names: list[str]) -> None:
    with database.begin(write=True) as conn:
        conn.execute(
            insert(images),
            [
                {"image_name": name, "image_origin": "internal", "image_category": "general", "width": 1, "height": 1}
                for name in names
            ],
        )


def _names_like(database: Database, pattern: LikePattern) -> set[str]:
    statement = select(images.c.image_name).where(CaseInsensitiveLike(images.c.image_name, "pattern", pattern.globs))
    with database.begin(write=False) as conn:
        return set(conn.execute(statement, pattern.bind("pattern", pattern.globs)).scalars())


@pytest.fixture
def stored_names(database: Database) -> Database:
    _store(database, _STORED)
    return database


@pytest.mark.parametrize("term", ["åland", "ÅLAND", "Åland"])
def test_a_contains_pattern_finds_the_text_whatever_the_case_of_either_side(stored_names: Database, term: str) -> None:
    assert _names_like(stored_names, like_contains(term, stored_names.dialect_name)) == {"Åland", "xxåLAND"}


def test_a_prefix_pattern_finds_only_the_values_that_start_with_the_text(stored_names: Database) -> None:
    dialect = stored_names.dialect_name

    assert _names_like(stored_names, like_prefix("ÅLAND", dialect)) == {"Åland"}
    assert _names_like(stored_names, like_prefix("aland", dialect)) == {"Aland", "aland"}


def test_a_value_whose_lowercase_is_longer_finds_itself(stored_names: Database) -> None:
    # `fold_case` keeps `İ`; a server's LOWER() may fold it, on the stored value and the pattern alike.
    assert _names_like(stored_names, like_contains("İstanbul", stored_names.dialect_name)) == {"İstanbul"}


def test_a_value_a_server_does_not_lower_finds_itself(stored_names: Database) -> None:
    # `fold_case` folds `ẞ` to `ß`; MariaDB's LOWER() keeps it (MySQL 8.4's lowers it to `ß`).
    assert _names_like(stored_names, like_contains("STRAẞE", stored_names.dialect_name)) == {"STRAẞE"}


@pytest.mark.parametrize(
    ("term", "found"),
    [("%", {"50%"}), ("_", {"a_b"}), ("\\", {"a\\b"}), ("*", {"x*y"}), ("?", {"x?y"}), ("[", {"[å]"})],
)
def test_the_characters_of_a_pattern_match_only_themselves(stored_names: Database, term: str, found: set[str]) -> None:
    assert _names_like(stored_names, like_contains(term, stored_names.dialect_name)) == found


@pytest.mark.parametrize("term", ["å]", "[Å", "[å]", "å*", "x*", "x?", "[x"])
def test_the_characters_glob_reads_specially_match_only_themselves_beside_other_letters(
    stored_names: Database, term: str
) -> None:
    # On SQLite a text with a letter beyond ASCII is a GLOB pattern, where `*`, `?` and `[` mean more: `x?` must not
    # find `xyz`, `[å` no `å` alone.
    expected = {name for name in _STORED if fold_case(term) in fold_case(name)}

    assert _names_like(stored_names, like_contains(term, stored_names.dialect_name)) == expected


@pytest.mark.sqlite_only
def test_a_text_with_other_letters_finds_every_character_that_folds_to_its_letters_on_sqlite(
    stored_names: Database,
) -> None:
    # GLOB is case sensitive, so the class of a letter holds its capital and the signs that only canonically equal it.
    assert _names_like(stored_names, like_contains("Ångstrom", "sqlite")) == {"Ångstrom"}
    assert _names_like(stored_names, like_contains("Ångstrom", "sqlite")) == {"Ångstrom"}
    assert _names_like(stored_names, like_contains("Kelvin", "sqlite")) == {"Kelvin", "Kelvin"}
    assert _names_like(stored_names, like_contains("ελvin", "sqlite")) == set()


@pytest.mark.sqlite_only
def test_a_text_of_ascii_letters_does_not_find_the_kelvin_sign_on_sqlite(stored_names: Database) -> None:
    # The one miss left, and the price of the plain LIKE for a text of ASCII letters: SQLite's LIKE equates `k`
    # with `K` only.
    assert _names_like(stored_names, like_contains("kelvin", "sqlite")) == {"Kelvin"}


def test_only_a_text_with_a_non_ascii_character_is_matched_by_glob_on_sqlite() -> None:
    # The plain LIKE is what keeps a text of ASCII letters as fast as on main; a server never takes a GLOB pattern.
    assert like_prefix("Abc_1", "sqlite").globs == like_contains("kit", "sqlite").globs == 0
    assert like_contains("åland", "sqlite").globs > 0
    assert like_contains("Åland", "mysql").globs == 0


def test_the_patterns_of_a_list_of_texts_are_all_of_one_shape() -> None:
    mixed = like_contains_any(["alpha", "åland", "beta", "ωmega"], "sqlite")

    assert len({pattern.globs for pattern in mixed}) == 1 and mixed[0].globs > 0
    assert {pattern.globs for pattern in like_contains_any(["alpha", "beta"], "sqlite")} == {0}
    assert {pattern.globs for pattern in like_contains_any(["alpha", "åland"], "mysql")} == {0}


def test_a_pattern_is_bound_only_to_a_statement_of_its_own_shape() -> None:
    three = like_contains("kå", "sqlite")  # K, k, KELVIN SIGN
    assert three.globs == 3

    assert list(three.bind("pattern", 3)) == ["pattern", "pattern_1", "pattern_2"]
    with pytest.raises(ValueError, match="takes 1 GLOB"):
        three.bind("pattern", 1)  # the extra alternatives would be dropped, and the search under-match
    with pytest.raises(ValueError, match="the pattern has 0"):
        like_contains("kit", "sqlite").bind("pattern", 3)


def test_a_pattern_has_a_value_for_each_of_its_glob_patterns() -> None:
    with pytest.raises(ValueError):
        LikePattern(("*a*", "*b*"), 1)
    with pytest.raises(ValueError):
        LikePattern(("a%",), 3)


def test_a_text_with_fewer_alternatives_than_the_others_matches_nothing_in_the_rest() -> None:
    patterns = like_contains_any(["kå", "xå"], "sqlite")  # 3 alternatives, then 2

    assert patterns[0].globs == patterns[1].globs == 3
    assert patterns[1].values[2] is None


@pytest.mark.sqlite_only
def test_a_padded_alternative_does_not_change_what_a_text_finds(database: Database) -> None:
    _store(database, ["xÅ", "Kå", "KÅ", "other"])
    narrow, wide = like_contains_any(["xå", "kå"], "sqlite")
    statement = select(images.c.image_name).where(CaseInsensitiveLike(images.c.image_name, "pattern", wide.globs))

    with database.begin(write=False) as conn:
        found = {
            text: set(conn.execute(statement, pattern.bind("pattern", pattern.globs)).scalars())
            for text, pattern in (("narrow", narrow), ("wide", wide))
        }

    assert found == {"narrow": {"xÅ"}, "wide": {"Kå", "KÅ"}}


@pytest.mark.sqlite_only
def test_a_text_whose_first_letter_has_other_forms_finds_every_stored_form_on_sqlite(database: Database) -> None:
    # The first letter of a contains pattern is a literal, so a pattern is made per form of it: the KELVIN SIGN
    # and the OHM SIGN, which only canonically equal `k` and `ω`, must not drop out.
    kelvin = ["kå", "KÅ", "Kå", "KÅ", "xKåy"]
    ohm = ["ωå", "ΩÅ", "Ωå", "ΩÅ"]
    others = ["jå", "ψå", "å"]
    _store(database, [*kelvin, *ohm, *others])

    assert _names_like(database, like_contains("Kå", "sqlite")) == set(kelvin)
    assert _names_like(database, like_contains("kÅ", "sqlite")) == set(kelvin)
    assert _names_like(database, like_contains("Ωå", "sqlite")) == set(ohm)
    assert _names_like(database, like_prefix("Ωå", "sqlite")) == set(ohm)
    assert _names_like(database, like_prefix("K", "sqlite")) == set(kelvin[:4])


@pytest.mark.sqlite_only
def test_a_like_and_a_glob_pattern_on_one_column_are_separate_statements(stored_names: Database) -> None:
    # The two statements differ only in the kind of pattern: the one built second must not run as the first.
    assert _names_like(stored_names, like_contains("aland", "sqlite")) == {"Aland", "aland"}
    assert _names_like(stored_names, like_contains("åland", "sqlite")) == {"Åland", "xxåLAND"}
    assert _names_like(stored_names, like_contains("aland", "sqlite")) == {"Aland", "aland"}


@pytest.mark.sqlite_only
def test_one_character_finds_exactly_the_characters_that_fold_to_it_on_sqlite(database: Database) -> None:
    # Every character with a lowercase, and the lowercase: a text of any one of them finds the characters whose
    # `fold_case` holds it, not one more or fewer. (`k` is the exception that a text of ASCII letters is.)
    characters = {chr(c) for c in range(0x20000) if not 0xD800 <= c <= 0xDFFF and chr(c).lower() != chr(c)}
    characters |= {lowered for character in characters if len(lowered := character.lower()) == 1}
    _store(database, sorted(characters))

    for term in sorted({fold_case(character) for character in characters}):
        expected = {character for character in characters if term in fold_case(character)}
        if term == "k":
            expected.discard("K")
        assert _names_like(database, like_contains(term, "sqlite")) == expected, term
        assert _names_like(database, like_prefix(term, "sqlite")) == expected, term


_ALPHABET = "aAbBkKKÅåÅеЕбБσΣςΩωΩİißẞ*?[]^-%_\\ x1"


@pytest.mark.sqlite_only
def test_texts_find_exactly_the_values_that_hold_them_after_folding_on_sqlite(database: Database) -> None:
    generator = random.Random(9975)
    values = sorted({"".join(generator.choices(_ALPHABET, k=generator.randint(1, 9))) for _ in range(500)})
    _store(database, values)
    terms = [generator.choice(values)[generator.randint(0, 2) :][: generator.randint(1, 5)] for _ in range(300)]
    terms += ["".join(generator.choices(_ALPHABET, k=generator.randint(1, 3))) for _ in range(200)]

    for term in filter(None, terms):
        # A text of ASCII letters is a LIKE pattern, which does not fold the KELVIN SIGN of a value.
        seen = [(value, fold_case(value.replace("K", "#") if term.isascii() else value)) for value in values]
        wanted = fold_case(term)
        assert _names_like(database, like_contains(term, "sqlite")) == {v for v, f in seen if wanted in f}, term
        assert _names_like(database, like_prefix(term, "sqlite")) == {v for v, f in seen if f.startswith(wanted)}, term


def test_a_text_of_many_letters_finds_exactly_its_values_on_every_backend(database: Database) -> None:
    letters = "абвгдежзийклмнопрстуфхцчшщъыьэюяё"
    differing = letters.upper()[:-1] + "Ж"
    names = [f"x-{letters.upper()}-x", letters, differing, letters[:-1], "other"]
    _store(database, names)

    assert _names_like(database, like_contains(letters.upper(), database.dialect_name)) == set(names[:2])
    assert _names_like(database, like_prefix(letters, database.dialect_name)) == {names[1]}


@pytest.mark.parametrize("dialect", [sqlite.dialect(), mysql.dialect()])
def test_a_fixed_limit_is_written_into_the_statement(dialect: object) -> None:
    # Bound, it would cost SQLite 10-20 µs per execution.
    compiled = select(users.c.email).limit(fixed_limit(1)).compile(dialect=dialect)  # type: ignore[arg-type]

    assert "LIMIT 1" in str(compiled)
    assert 1 not in compiled.params.values()


def test_an_upsert_compiles_for_postgresql() -> None:
    statement = upsert("postgresql", client_state, update=["value", "updated_at"])

    sql = str(statement.compile(dialect=postgresql.dialect()))

    assert "ON CONFLICT (user_id, key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at" in sql


@pytest.mark.parametrize(
    ("dialect", "raised"),
    [
        (sqlite.dialect(), "max(session_queue_turns.last_turn_at, excluded.last_turn_at)"),
        (mysql.dialect(), "greatest(session_queue_turns.last_turn_at, VALUES(last_turn_at))"),
        (mysql.dialect(is_mariadb=True), "greatest(session_queue_turns.last_turn_at, VALUES(last_turn_at))"),
        (postgresql.dialect(), "greatest(session_queue_turns.last_turn_at, excluded.last_turn_at)"),
    ],
    ids=["sqlite", "mysql", "mariadb", "postgresql"],
)
def test_an_upsert_greatest_keeps_the_greater_value(dialect: Dialect, raised: str) -> None:
    statement = upsert_greatest(dialect.name, session_queue_turns, "last_turn_at")

    sql = " ".join(str(statement.compile(dialect=dialect)).split())

    assert sql.endswith(f"last_turn_at = {raised}")


def test_an_insert_ignore_compiles_for_postgresql() -> None:
    statement = insert_ignore("postgresql", client_state)

    sql = str(statement.compile(dialect=postgresql.dialect()))

    assert "ON CONFLICT (user_id, key) DO NOTHING" in sql


def test_a_bound_set_matches_exactly_the_values_it_holds(database: Database) -> None:
    quoted = 'it\'s "quoted" \\ here.png'
    stored = ["a.png", "A.png", quoted, "ünïcode.png", "x" * 251 + ".png", "other.png"]
    with database.begin(write=True) as conn:
        conn.execute(
            insert(images),
            [
                {"image_name": name, "image_origin": "internal", "image_category": "general", "width": 1, "height": 1}
                for name in stored
            ],
        )
    statement = select(images.c.image_name).where(InBoundSet(images.c.image_name, bindparam("names")))

    def matching(values: list[str]) -> set[str]:
        with database.begin(write=False) as conn:
            return set(conn.execute(statement, {"names": bound_set(values)}).scalars())

    # Compared as stored: case, quotes, backslashes and letters beyond ASCII, up to the longest name.
    wanted = ["a.png", quoted, "ünïcode.png", "x" * 251 + ".png", "missing.png"]
    assert matching(wanted) == set(wanted) - {"missing.png"}
    assert matching([]) == set()


def test_a_bound_set_of_an_integer_column_matches_its_integers(database: Database) -> None:
    # Beyond 32 bits, so that reading the set as INT would miss it.
    large = 2**40
    with database.begin(write=True) as conn:
        for item_id in (large, large + 1, large + 2):
            conn.execute(
                insert(session_queue).values(
                    item_id=item_id, queue_id="q", batch_id="b", session_id=f"s{item_id}", session="{}"
                )
            )
    statement = select(session_queue.c.item_id).where(InBoundSet(session_queue.c.item_id, bindparam("ids")))

    with database.begin(write=False) as conn:
        found = set(conn.execute(statement, {"ids": bound_set([large, large + 2, 7])}).scalars())

    assert found == {large, large + 2}


def test_a_bound_set_of_an_integer_column_is_read_as_integers_on_every_server() -> None:
    statement = select(session_queue.c.item_id).where(InBoundSet(session_queue.c.item_id, bindparam("ids")))

    assert "value BIGINT PATH '$'" in str(statement.compile(dialect=mysql.dialect()))
    assert "CAST(value AS BIGINT)" in str(statement.compile(dialect=postgresql.dialect()))
