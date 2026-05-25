from __future__ import annotations

import json
from datetime import datetime, timedelta

import joblib
import numpy as np
import torch

from config import DEFAULT_PREDICT_DAYS, DEFAULT_WINDOW_SIZE, FEATURE_COLUMNS
from database.db import current_time, execute, fetch_all, fetch_one
from services.log_service import write_log
from services.preprocess_service import load_feature_dataframe
from services.evaluate_service import calibrate_binary_scores
from services.train_service import best_train_record, build_model, get_train_record, select_dual_train_records


def predict_trend(
    stock_code: str = "",
    model_name: str = "LSTM",
    window_size: int = DEFAULT_WINDOW_SIZE,
    predict_days: int = DEFAULT_PREDICT_DAYS,
    user_id: int | None = None,
    train_record_id: int | None = None,
    train_record: dict | None = None,
) -> dict:
    record = train_record
    if record is None:
        record = get_train_record(int(train_record_id)) if train_record_id else best_train_record(stock_code, model_name, window_size, predict_days)
    if not record:
        raise ValueError("未找到匹配的模型，请先训练模型")
    if not record.get("model_path") or not record.get("scaler_path"):
        raise ValueError("模型文件记录不完整，请重新训练模型")

    stock_code = record["stock_code"]
    model_name = record["model_name"]
    window_size = int(record["window_size"])
    predict_days = int(record["predict_days"])
    model_reference_latest_date = record.get("reference_latest_date") or record.get("data_end_date") or record.get("train_end_date")

    checkpoint = torch.load(record["model_path"], map_location="cpu")
    feature_columns = checkpoint.get("feature_columns") or _record_feature_columns(record) or FEATURE_COLUMNS
    df = load_feature_dataframe(stock_code, end_date=model_reference_latest_date, feature_columns=feature_columns)
    if len(df) < window_size:
        raise ValueError("最近行情数据不足，无法构建预测窗口")

    scaler = joblib.load(record["scaler_path"])
    feature_values = df[feature_columns].astype(float).replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0).values
    scaled = scaler.transform(feature_values)
    x = torch.tensor(scaled[-window_size:].reshape(1, window_size, len(feature_columns)), dtype=torch.float32)

    model = build_model(model_name, input_size=checkpoint["input_size"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1).numpy()[0]
    raw_up_probability = float(probs[1])
    threshold = float(checkpoint.get("decision_threshold", 0.5))
    up_probability, down_probability = calibrate_binary_scores(raw_up_probability, threshold)
    predict_label = 1 if up_probability >= down_probability else 0
    predict_result = "上涨" if predict_label == 1 else "下跌或未上涨"
    latest_trade_date = str(df.iloc[-1]["trade_date"])
    reference_window_start_date = str(df.iloc[-window_size]["trade_date"])
    reference_window_end_date = latest_trade_date
    predict_start_date = latest_trade_date
    predict_end_date = _add_calendar_days(latest_trade_date, predict_days)
    model_data_start_date = record.get("data_start_date") or reference_window_start_date
    model_data_end_date = record.get("data_end_date") or latest_trade_date
    stock_info = fetch_one("SELECT stock_name FROM stock_info WHERE stock_code = ?", (stock_code,))
    stock_name = stock_info["stock_name"] if stock_info and stock_info.get("stock_name") else stock_code

    execute(
        """
        DELETE FROM prediction_record
        WHERE stock_code = ? AND model_name = ? AND predict_start_date = ? AND predict_end_date = ?
          AND window_size = ? AND predict_days = ?
          AND COALESCE(user_id, 0) = COALESCE(?, 0)
        """,
        (stock_code, model_name, predict_start_date, predict_end_date, window_size, predict_days, user_id),
    )
    prediction_id = execute(
        """
        INSERT INTO prediction_record(
            stock_code, stock_name, model_name, train_record_id, window_size, predict_days,
            up_probability, down_probability, predict_label, predict_result, latest_trade_date,
            predict_start_date, predict_end_date, reference_window_start_date, reference_window_end_date,
            model_data_start_date, model_data_end_date, model_reference_latest_date,
            user_id, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            stock_code,
            stock_name,
            model_name,
            record["id"],
            window_size,
            predict_days,
            round(up_probability, 2),
            round(down_probability, 2),
            predict_label,
            predict_result,
            latest_trade_date,
            predict_start_date,
            predict_end_date,
            reference_window_start_date,
            reference_window_end_date,
            model_data_start_date,
            model_data_end_date,
            model_reference_latest_date,
            user_id,
            current_time(),
        ),
    )
    write_log("PREDICT", f"{stock_code} 使用 {model_name} 预测：{predict_result}", stock_code=stock_code)
    return {
        "prediction_id": prediction_id,
        "stock_code": stock_code,
        "stock_name": stock_name,
        "model_name": model_name,
        "window_size": window_size,
        "predict_days": predict_days,
        "up_probability": round(up_probability, 2),
        "down_probability": round(down_probability, 2),
        "predict_label": predict_label,
        "predict_result": predict_result,
        "latest_trade_date": latest_trade_date,
        "predict_start_date": predict_start_date,
        "predict_end_date": predict_end_date,
        "reference_window_start_date": reference_window_start_date,
        "reference_window_end_date": reference_window_end_date,
        "model_data_start_date": model_data_start_date,
        "model_data_end_date": model_data_end_date,
        "model_reference_latest_date": model_reference_latest_date,
    }


def _add_calendar_days(date_text: str, days: int) -> str:
    base = datetime.strptime(date_text, "%Y-%m-%d")
    return (base + timedelta(days=int(days))).strftime("%Y-%m-%d")


def _record_feature_columns(record: dict) -> list[str] | None:
    raw = record.get("feature_columns") if record else None
    if not raw:
        return None
    try:
        columns = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None
    return columns if isinstance(columns, list) and columns else None


def predict_both_models(
    stock_code: str,
    window_size: int = DEFAULT_WINDOW_SIZE,
    predict_days: int = DEFAULT_PREDICT_DAYS,
    user_id: int | None = None,
) -> dict:
    results = []
    errors = []
    records = select_dual_train_records(stock_code, window_size, predict_days)
    if not records:
        raise ValueError("未找到可用于该股票、窗口长度和预测周期的 LSTM 或 Transformer 模型")
    for record in records:
        try:
            results.append(predict_trend(user_id=user_id, train_record=record))
        except Exception as exc:
            errors.append({"model_name": record.get("model_name"), "message": str(exc)})
    if not results:
        raise ValueError("LSTM 和 Transformer 均无法预测：" + "；".join(err["message"] for err in errors))
    same_cutoff = len({row["model_reference_latest_date"] for row in results}) == 1
    return {"results": results, "errors": errors, "same_cutoff": same_cutoff}


def list_predictions(stock_code: str | None = None, model_name: str | None = None, user_id: int | None = None) -> list[dict]:
    sql = """
        SELECT p.*, COALESCE(u.display_name, u.username, '管理员') AS source_user
        FROM prediction_record p
        LEFT JOIN users u ON u.id = p.user_id
        WHERE 1=1
    """
    params: list = []
    if stock_code:
        sql += " AND p.stock_code = ?"
        params.append(stock_code)
    if model_name:
        sql += " AND p.model_name = ?"
        params.append(model_name)
    if user_id:
        sql += " AND p.user_id = ?"
        params.append(user_id)
    sql += " ORDER BY p.id DESC LIMIT 200"
    return fetch_all(sql, params)
