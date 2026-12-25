import pytest
from sqlalchemy import create_engine, inspect

from fivccliche.cli import _rename_legacy_igm_table


def test_igm_upgrade_preserves_existing_rows_and_is_repeatable():
    with create_engine("sqlite://").begin() as conn:
        _rename_legacy_igm_table(conn)
        conn.exec_driver_sql(
            "CREATE TABLE user_image (uuid TEXT PRIMARY KEY, user_uuid TEXT, api_key TEXT)"
        )
        conn.exec_driver_sql("INSERT INTO user_image VALUES ('old', 'owner', 'fixture')")
        _rename_legacy_igm_table(conn)
        _rename_legacy_igm_table(conn)
        assert inspect(conn).get_table_names() == ["user_igm"]
        assert conn.exec_driver_sql("SELECT * FROM user_igm").one() == ("old", "owner", "fixture")


def test_igm_upgrade_refuses_ambiguous_tables():
    with create_engine("sqlite://").begin() as conn:
        for table in ("user_image", "user_igm"):
            conn.exec_driver_sql(f"CREATE TABLE {table} (id TEXT)")
        with pytest.raises(RuntimeError, match="Both user_image and user_igm exist"):
            _rename_legacy_igm_table(conn)
        assert set(inspect(conn).get_table_names()) == {"user_igm", "user_image"}
