from invokeai.app.services.app_settings import AppSettingsService
from invokeai.app.services.external_generation.external_dismissals import DISMISSED_SETTING, ExternalModelDismissals
from invokeai.app.services.shared.database.database import Database

A = "external://openai/gpt-image-1"
B = "external://gemini/gemini-2.5-flash-image"


def test_dismissed_sources_survive_a_restart(mock_sqlite_database: Database) -> None:
    ExternalModelDismissals(AppSettingsService(mock_sqlite_database)).add({A, B})

    assert ExternalModelDismissals(AppSettingsService(mock_sqlite_database)).sources() == {A, B}


def test_a_source_can_be_taken_off_the_list(mock_sqlite_database: Database) -> None:
    dismissals = ExternalModelDismissals(AppSettingsService(mock_sqlite_database))
    dismissals.add({A, B})

    dismissals.remove({A, "external://never/listed"})

    assert dismissals.sources() == {B}


def test_adding_a_source_twice_lists_it_once(mock_sqlite_database: Database) -> None:
    service = AppSettingsService(mock_sqlite_database)
    dismissals = ExternalModelDismissals(service)

    dismissals.add({A})
    dismissals.add({A})

    assert service.get(DISMISSED_SETTING) == f'["{A}"]'


def test_a_stored_value_that_is_not_a_list_of_sources_counts_as_empty(mock_sqlite_database: Database) -> None:
    service = AppSettingsService(mock_sqlite_database)
    dismissals = ExternalModelDismissals(service)

    for stored in ("not json", '{"a": 1}', "[1, null]"):
        service.set(DISMISSED_SETTING, stored)
        assert dismissals.sources() == frozenset()
    service.set(DISMISSED_SETTING, f'[{{"x": 1}}, "{A}"]')
    assert dismissals.sources() == {A}


def test_without_a_store_the_list_lasts_for_the_process() -> None:
    dismissals = ExternalModelDismissals()

    dismissals.add({A})

    assert dismissals.sources() == {A}


def test_a_corrupt_stored_list_is_logged(mock_sqlite_database: Database, caplog) -> None:
    import logging

    service = AppSettingsService(mock_sqlite_database)
    service.set(DISMISSED_SETTING, "not json")

    with caplog.at_level(logging.WARNING):
        assert ExternalModelDismissals(service).sources() == frozenset()

    assert any(DISMISSED_SETTING in r.getMessage() for r in caplog.records)
