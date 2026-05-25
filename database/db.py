import sqlite3
from pathlib import Path
from typing import Any, Iterable
from datetime import datetime, timedelta

from config import DATABASE_PATH


def current_time() -> str:
    return (datetime.utcnow() + timedelta(hours=8)).strftime("%Y-%m-%d %H:%M:%S")


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    schema_path = Path(__file__).with_name("schema_sqlite.sql")
    with get_connection() as conn:
        conn.executescript(schema_path.read_text(encoding="utf-8"))
        _migrate_existing_db(conn)
        _seed_default_users(conn)


def _column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return any(row["name"] == column for row in rows)


def _migrate_existing_db(conn: sqlite3.Connection) -> None:
    if not _column_exists(conn, "prediction_record", "user_id"):
        conn.execute("ALTER TABLE prediction_record ADD COLUMN user_id INTEGER")
    if not _column_exists(conn, "model_train_record", "created_by"):
        conn.execute("ALTER TABLE model_train_record ADD COLUMN created_by INTEGER")
    model_columns = {
        "data_start_date": "TEXT",
        "data_end_date": "TEXT",
        "reference_latest_date": "TEXT",
    }
    for column, column_type in model_columns.items():
        if not _column_exists(conn, "model_train_record", column):
            conn.execute(f"ALTER TABLE model_train_record ADD COLUMN {column} {column_type}")
    conn.execute(
        """
        UPDATE model_train_record
        SET data_start_date = COALESCE(data_start_date, train_start_date),
            data_end_date = COALESCE(data_end_date, train_end_date),
            reference_latest_date = COALESCE(reference_latest_date, data_end_date, train_end_date)
        WHERE data_start_date IS NULL OR data_end_date IS NULL OR reference_latest_date IS NULL
        """
    )
    prediction_columns = {
        "predict_start_date": "TEXT",
        "predict_end_date": "TEXT",
        "reference_window_start_date": "TEXT",
        "reference_window_end_date": "TEXT",
        "model_data_start_date": "TEXT",
        "model_data_end_date": "TEXT",
        "model_reference_latest_date": "TEXT",
        "compare_status": "TEXT",
        "actual_start_date": "TEXT",
        "actual_end_date": "TEXT",
        "actual_base_close": "REAL",
        "actual_latest_close": "REAL",
        "actual_change_pct": "REAL",
        "actual_trading_days": "INTEGER",
        "actual_label": "INTEGER",
        "actual_result": "TEXT",
        "is_correct": "INTEGER",
        "actual_summary": "TEXT",
        "compared_at": "TEXT",
    }
    for column, column_type in prediction_columns.items():
        if not _column_exists(conn, "prediction_record", column):
            conn.execute(f"ALTER TABLE prediction_record ADD COLUMN {column} {column_type}")


def _seed_default_users(conn: sqlite3.Connection) -> None:
    from werkzeug.security import generate_password_hash

    defaults = [
        ("admin", "admin123", "admin", "管理员"),
        ("user", "user123", "user", "普通用户"),
    ]
    for username, password, role, display_name in defaults:
        exists = conn.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone()
        if not exists:
            conn.execute(
                "INSERT INTO users(username, password_hash, role, display_name) VALUES (?, ?, ?, ?)",
                (username, generate_password_hash(password), role, display_name),
            )
    conn.commit()


def fetch_all(sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()
    return [dict(row) for row in rows]


def fetch_one(sql: str, params: Iterable[Any] = ()) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute(sql, tuple(params)).fetchone()
    return dict(row) if row else None


def execute(sql: str, params: Iterable[Any] = ()) -> int:
    with get_connection() as conn:
        cur = conn.execute(sql, tuple(params))
        conn.commit()
        return int(cur.lastrowid or 0)


def execute_many(sql: str, rows: Iterable[Iterable[Any]]) -> None:
    with get_connection() as conn:
        conn.executemany(sql, rows)
        conn.commit()
