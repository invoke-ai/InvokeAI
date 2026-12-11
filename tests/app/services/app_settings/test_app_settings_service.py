import pytest
from sqlalchemy import delete

from invokeai.app.services.app_settings import AppSettingsService
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.schema.app_settings import app_settings


def test_the_jwt_secret_a_new_database_starts_with_is_read(database: Database) -> None:
    assert len(AppSettingsService(database).get_jwt_secret()) == 64


def test_a_database_without_a_jwt_secret_is_reported(database: Database) -> None:
    with database.begin(write=True) as conn:
        conn.execute(delete(app_settings).where(app_settings.c.key == "jwt_secret"))

    with pytest.raises(RuntimeError, match="JWT secret not found"):
        AppSettingsService(database).get_jwt_secret()


def test_a_setting_is_stored_replaced_and_read_back(database: Database) -> None:
    service = AppSettingsService(database)

    assert service.get("some.key") is None
    service.set("some.key", "one")
    service.set("some.key", "two")

    assert service.get("some.key") == "two"
    assert len(service.get_jwt_secret()) == 64
