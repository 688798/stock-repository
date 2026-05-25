from database.db import current_time, execute, fetch_all


def write_log(log_type: str, content: str, level: str = "INFO", stock_code: str | None = None) -> None:
    execute(
        """
        INSERT INTO system_log(log_type, log_level, log_content, related_stock_code, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (log_type, level, content, stock_code, current_time()),
    )


def list_logs(log_type: str | None = None, log_level: str | None = None, limit: int = 200) -> list[dict]:
    sql = "SELECT * FROM system_log WHERE 1=1"
    params: list = []
    if log_type:
        sql += " AND log_type = ?"
        params.append(log_type)
    if log_level:
        sql += " AND log_level = ?"
        params.append(log_level)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    return fetch_all(sql, params)
