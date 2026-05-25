from pathlib import Path

from database.db import execute, fetch_all, fetch_one


def delete_train_record(record_id: int) -> None:
    record = fetch_one("SELECT * FROM model_train_record WHERE id = ?", (record_id,))
    if not record:
        raise ValueError("模型记录不存在")
    for key in ("model_path", "scaler_path"):
        path = record.get(key)
        if path:
            try:
                Path(path).unlink(missing_ok=True)
            except OSError:
                pass
    execute("DELETE FROM prediction_record WHERE train_record_id = ?", (record_id,))
    execute("DELETE FROM model_eval_result WHERE train_record_id = ?", (record_id,))
    execute("DELETE FROM model_train_record WHERE id = ?", (record_id,))


def delete_stock(stock_code: str) -> None:
    records = fetch_all("SELECT id FROM model_train_record WHERE stock_code = ?", (stock_code,))
    for record in records:
        delete_train_record(int(record["id"]))
    execute("DELETE FROM prediction_record WHERE stock_code = ?", (stock_code,))
    execute("DELETE FROM stock_indicator WHERE stock_code = ?", (stock_code,))
    execute("DELETE FROM stock_daily WHERE stock_code = ?", (stock_code,))
    execute("DELETE FROM stock_info WHERE stock_code = ?", (stock_code,))


def delete_prediction(prediction_id: int, user: dict) -> None:
    row = fetch_one("SELECT * FROM prediction_record WHERE id = ?", (prediction_id,))
    if not row:
        raise ValueError("预测记录不存在")
    if user["role"] != "admin" and row.get("user_id") != user["id"]:
        raise PermissionError("只能删除自己的预测记录")
    execute("DELETE FROM prediction_record WHERE id = ?", (prediction_id,))


def clear_business_data() -> None:
    records = fetch_all("SELECT id FROM model_train_record")
    for record in records:
        delete_train_record(int(record["id"]))
    for table in ["prediction_record", "stock_indicator", "stock_daily", "stock_info", "system_log"]:
        execute(f"DELETE FROM {table}")
