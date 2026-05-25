from __future__ import annotations

from datetime import date, datetime, timedelta

from database.db import current_time, execute, fetch_one
from services.data_fetch_service import fetch_and_store, list_daily
from services.log_service import write_log


def compare_prediction(prediction_id: int, user: dict) -> dict:
    record = fetch_one("SELECT * FROM prediction_record WHERE id = ?", (prediction_id,))
    if not record:
        raise ValueError("预测记录不存在")
    if user["role"] != "admin" and record.get("user_id") != user["id"]:
        raise PermissionError("只能对比自己的预测记录")

    stock_code = record["stock_code"]
    base_date = record["latest_trade_date"]
    predict_end_date = record.get("predict_end_date") or _add_calendar_days(base_date, int(record["predict_days"] or 1))
    today = date.today().strftime("%Y-%m-%d")
    fetch_end_date = min(today, predict_end_date)

    try:
        fetch_and_store(stock_code, base_date, fetch_end_date)
    except Exception as exc:
        write_log("COMPARE", f"{stock_code} 自动补采实际行情失败，尝试使用本地真实数据：{exc}", "WARNING", stock_code)

    rows = list_daily(stock_code, base_date, fetch_end_date)
    if not rows:
        raise ValueError("未找到预测基准日及之后的真实行情数据")

    base_row = next((row for row in rows if row["trade_date"] == base_date), rows[0])
    future_rows = [row for row in rows if base_date < row["trade_date"] <= fetch_end_date]
    if not future_rows:
        raise ValueError("暂无预测基准日之后的真实交易数据，无法进行实际对比")

    target_row = future_rows[-1]
    natural_period_finished = today >= predict_end_date
    expected_calendar_days = _calendar_days_between(base_date, predict_end_date)
    observed_calendar_days = _calendar_days_between(base_date, target_row["trade_date"])
    actual_trading_days = len(future_rows)

    base_close = float(base_row["close_price"])
    actual_close = float(target_row["close_price"])
    change_pct = ((actual_close - base_close) / base_close * 100) if base_close else 0.0
    actual_label = 1 if actual_close > base_close else 0
    actual_result = "上涨" if actual_label == 1 else "下跌或未上涨"
    is_correct = 1 if actual_label == int(record["predict_label"]) else 0
    compare_status = "已完成" if natural_period_finished else "进行中"
    correctness_text = "准确" if is_correct == 1 else "不准确"

    if natural_period_finished:
        trading_day_note = (
            f"预测自然日期区间已结束，区间内共有 {actual_trading_days} 个真实交易日；"
            f"由于周末或节假日休市，交易日数量可能少于自然天数 {expected_calendar_days} 天。"
        )
    else:
        trading_day_note = (
            f"预测自然日期区间尚未结束，目前从 {base_date} 到 {target_row['trade_date']} "
            f"已获得 {actual_trading_days} 个真实交易日，覆盖 {observed_calendar_days} 个自然日；"
            f"最终截止自然日期为 {predict_end_date}。"
        )

    summary = (
        f"模型预测：{record['predict_result']}。"
        f"实际按自然日期区间 {base_date} 至 {predict_end_date} 统计，"
        f"使用区间内最后一个可用交易日 {target_row['trade_date']} 对比："
        f"基准收盘价 {base_close:.2f}，实际收盘价 {actual_close:.2f}，"
        f"涨跌幅 {change_pct:.2f}%，实际结果为{actual_result}。"
        f"{trading_day_note}"
        f"对比状态：{compare_status}，模型判断：{correctness_text}。"
    )

    execute(
        """
        UPDATE prediction_record
        SET compare_status = ?, actual_start_date = ?, actual_end_date = ?,
            actual_base_close = ?, actual_latest_close = ?, actual_change_pct = ?,
            actual_trading_days = ?, actual_label = ?, actual_result = ?,
            is_correct = ?, actual_summary = ?, compared_at = ?
        WHERE id = ?
        """,
        (
            compare_status,
            base_date,
            target_row["trade_date"],
            base_close,
            actual_close,
            change_pct,
            actual_trading_days,
            actual_label,
            actual_result,
            is_correct,
            summary,
            current_time(),
            prediction_id,
        ),
    )
    write_log("COMPARE", f"预测记录 {prediction_id} 实际对比完成：{correctness_text}", stock_code=stock_code)
    updated = fetch_one(
        """
        SELECT p.*, COALESCE(u.display_name, u.username, '管理员') AS source_user
        FROM prediction_record p
        LEFT JOIN users u ON u.id = p.user_id
        WHERE p.id = ?
        """,
        (prediction_id,),
    )
    return updated


def _add_calendar_days(date_text: str, days: int) -> str:
    base = datetime.strptime(date_text, "%Y-%m-%d")
    return (base + timedelta(days=int(days))).strftime("%Y-%m-%d")


def _calendar_days_between(start_date: str, end_date: str) -> int:
    start = datetime.strptime(start_date, "%Y-%m-%d").date()
    end = datetime.strptime(end_date, "%Y-%m-%d").date()
    return max(0, (end - start).days)
