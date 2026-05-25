from __future__ import annotations

from contextlib import contextmanager
import os
import re
from datetime import date, datetime, timedelta

import pandas as pd
import requests
from requests import RequestException

from database.db import current_time, execute, execute_many, fetch_all, fetch_one
from services.feature_service import compute_indicators
from services.log_service import write_log


CODE_PATTERN = re.compile(r"^\d{6}$")
PROXY_ENV_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")


@contextmanager
def without_proxy():
    old_values = {key: os.environ.get(key) for key in PROXY_ENV_KEYS}
    try:
        for key in PROXY_ENV_KEYS:
            os.environ.pop(key, None)
        os.environ["NO_PROXY"] = "*"
        os.environ["no_proxy"] = "*"
        yield
    finally:
        for key in PROXY_ENV_KEYS:
            if old_values[key] is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_values[key]


def normalize_date(value: str) -> str:
    return value.replace("-", "")


def to_display_date(value: str) -> str:
    value = (value or "").strip()
    if len(value) == 8 and value.isdigit():
        return f"{value[:4]}-{value[4:6]}-{value[6:]}"
    return value


def default_date_range() -> tuple[str, str]:
    end = date.today()
    start = end - timedelta(days=365 * 3)
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


def validate_stock_code(stock_code: str) -> str:
    code = (stock_code or "").strip()
    if not CODE_PATTERN.match(code):
        raise ValueError("股票代码必须为 6 位数字，例如 000001")
    return code


def prefixed_symbol(stock_code: str) -> str:
    return ("sh" if stock_code.startswith("6") else "sz") + stock_code


def fetch_a_stock(stock_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    code = validate_stock_code(stock_code)
    try:
        import akshare as ak
    except ImportError as exc:
        raise RuntimeError("未安装 akshare，请先执行 python -m pip install -r requirements.txt") from exc

    errors: list[str] = []
    try:
        raw = fetch_eastmoney_direct(code, start_date, end_date)
        return normalize_eastmoney_direct_frame(raw, code)
    except Exception as exc:
        errors.append(f"东方财富直连接口失败：{exc}")

    try:
        with without_proxy():
            raw = ak.stock_zh_a_hist(
                symbol=code,
                period="daily",
                start_date=normalize_date(start_date),
                end_date=normalize_date(end_date),
                adjust="qfq",
            )
        return normalize_eastmoney_frame(raw, code)
    except RequestException as exc:
        errors.append("东方财富接口连接失败")
    except Exception as exc:
        errors.append(f"东方财富接口失败：{exc}")

    try:
        with without_proxy():
            raw = ak.stock_zh_a_daily(
                symbol=prefixed_symbol(code),
                start_date=normalize_date(start_date),
                end_date=normalize_date(end_date),
                adjust="qfq",
            )
        return normalize_sina_frame(raw, code)
    except Exception as exc:
        errors.append(f"新浪接口失败：{exc}")

    try:
        with without_proxy():
            raw = ak.stock_zh_a_hist_tx(
                symbol=prefixed_symbol(code),
                start_date=normalize_date(start_date),
                end_date=normalize_date(end_date),
                adjust="qfq",
            )
        return normalize_tencent_frame(raw, code)
    except Exception as exc:
        errors.append(f"腾讯接口失败：{exc}")

    raise RuntimeError("真实行情获取失败，已尝试东方财富、新浪、腾讯三个真实数据源。原因：" + "；".join(errors))


def fetch_eastmoney_direct(stock_code: str, start_date: str, end_date: str) -> list[str]:
    secid = ("1." if stock_code.startswith("6") else "0.") + stock_code
    session = requests.Session()
    session.trust_env = False
    response = session.get(
        "https://push2his.eastmoney.com/api/qt/stock/kline/get",
        params={
            "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
            "ut": "7eea3edcaed734bea9cbfc24409ed989",
            "klt": "101",
            "fqt": "1",
            "secid": secid,
            "beg": normalize_date(start_date),
            "end": normalize_date(end_date),
        },
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=12,
    )
    response.raise_for_status()
    payload = response.json()
    data = payload.get("data") or {}
    klines = data.get("klines") or []
    if not klines:
        raise RuntimeError("东方财富直连未返回行情数据")
    return klines


def normalize_eastmoney_direct_frame(klines: list[str], code: str) -> pd.DataFrame:
    rows = []
    for item in klines:
        parts = item.split(",")
        if len(parts) < 11:
            continue
        rows.append(
            {
                "trade_date": parts[0],
                "open_price": parts[1],
                "close_price": parts[2],
                "high_price": parts[3],
                "low_price": parts[4],
                "volume": parts[5],
                "amount": parts[6],
                "pct_change": parts[8],
            }
        )
    return normalize_ohlcv_frame(
        pd.DataFrame(rows),
        code,
        ["trade_date", "open_price", "close_price", "high_price", "low_price", "volume", "amount", "pct_change"],
    )


def normalize_eastmoney_frame(raw: pd.DataFrame, code: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise RuntimeError("东方财富未返回行情数据")
    rename_map = {
        "日期": "trade_date",
        "开盘": "open_price",
        "收盘": "close_price",
        "最高": "high_price",
        "最低": "low_price",
        "成交量": "volume",
        "成交额": "amount",
        "涨跌幅": "pct_change",
    }
    return normalize_ohlcv_frame(raw.rename(columns=rename_map), code, list(rename_map.values()))


def normalize_sina_frame(raw: pd.DataFrame, code: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise RuntimeError("新浪未返回行情数据")
    df = raw.rename(
        columns={
            "date": "trade_date",
            "open": "open_price",
            "close": "close_price",
            "high": "high_price",
            "low": "low_price",
            "volume": "volume",
            "amount": "amount",
        }
    )
    df["pct_change"] = pd.to_numeric(df["close_price"], errors="coerce").pct_change().fillna(0) * 100
    return normalize_ohlcv_frame(
        df,
        code,
        ["trade_date", "open_price", "close_price", "high_price", "low_price", "volume", "amount", "pct_change"],
    )


def normalize_tencent_frame(raw: pd.DataFrame, code: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise RuntimeError("腾讯未返回行情数据")
    df = raw.rename(
        columns={
            "date": "trade_date",
            "open": "open_price",
            "close": "close_price",
            "high": "high_price",
            "low": "low_price",
            "amount": "volume",
        }
    )
    df["amount"] = pd.to_numeric(df["volume"], errors="coerce") * pd.to_numeric(df["close_price"], errors="coerce")
    df["pct_change"] = pd.to_numeric(df["close_price"], errors="coerce").pct_change().fillna(0) * 100
    return normalize_ohlcv_frame(
        df,
        code,
        ["trade_date", "open_price", "close_price", "high_price", "low_price", "volume", "amount", "pct_change"],
    )


def normalize_ohlcv_frame(raw: pd.DataFrame, code: str, needed: list[str]) -> pd.DataFrame:
    df = raw[[col for col in needed if col in raw.columns]].copy()
    for col in needed:
        if col not in df.columns:
            df[col] = 0
    df["stock_code"] = code
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d")
    for col in ["open_price", "close_price", "high_price", "low_price", "volume", "amount", "pct_change"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["trade_date", "close_price"])


def get_stock_name(stock_code: str) -> str:
    try:
        import akshare as ak

        with without_proxy():
            code_name = ak.stock_info_a_code_name()
        code_name["code"] = code_name["code"].astype(str).str.zfill(6)
        row = code_name[code_name["code"] == stock_code]
        if not row.empty:
            return str(row.iloc[0]["name"])
    except Exception:
        pass
    cached = fetch_all("SELECT stock_name FROM stock_info WHERE stock_code = ? LIMIT 1", (stock_code,))
    if cached and cached[0].get("stock_name"):
        return cached[0]["stock_name"]
    return stock_code


def search_stocks(keyword: str, limit: int = 20) -> list[dict]:
    keyword = (keyword or "").strip()
    if not keyword:
        return []
    try:
        import akshare as ak

        with without_proxy():
            df = ak.stock_info_a_code_name()
        df["code"] = df["code"].astype(str).str.zfill(6)
        mask = df["code"].str.contains(keyword, na=False, regex=False) | df["name"].astype(str).str.contains(keyword, na=False, regex=False)
        result = df.loc[mask, ["code", "name"]].head(limit)
        rows = [{"stock_code": row.code, "stock_name": row.name, "market": "A股"} for row in result.itertuples(index=False)]
        if not rows:
            raise RuntimeError(f"未查询到包含“{keyword}”的真实 A 股代码或名称")
        return rows
    except Exception as exc:
        cached = fetch_all(
            """
            SELECT stock_code, stock_name, market FROM stock_info
            WHERE stock_code LIKE ? OR stock_name LIKE ?
            ORDER BY stock_code LIMIT ?
            """,
            (f"%{keyword}%", f"%{keyword}%", limit),
        )
        if cached:
            return cached
        raise RuntimeError(f"真实股票代码查询失败：{exc}") from exc


def local_data_covers(stock_code: str, start_date: str, end_date: str) -> bool:
    row = local_data_summary(stock_code)
    if not row or not row["count"]:
        return False
    requested_start = datetime.strptime(to_display_date(start_date), "%Y-%m-%d").date()
    requested_end = datetime.strptime(to_display_date(end_date), "%Y-%m-%d").date()
    local_start = datetime.strptime(str(row["min_date"]), "%Y-%m-%d").date()
    local_end = datetime.strptime(str(row["max_date"]), "%Y-%m-%d").date()
    return local_start <= requested_start + timedelta(days=10) and local_end >= requested_end - timedelta(days=10)


def local_data_summary(stock_code: str) -> dict | None:
    return fetch_one(
        """
        SELECT MIN(trade_date) AS min_date, MAX(trade_date) AS max_date, COUNT(*) AS count
        FROM stock_daily WHERE stock_code = ?
        """,
        (stock_code,),
    )


def save_stock_daily(df: pd.DataFrame, stock_name: str | None = None) -> int:
    now = current_time()
    rows = [
        (
            row.stock_code,
            row.trade_date,
            float(row.open_price),
            float(row.close_price),
            float(row.high_price),
            float(row.low_price),
            int(row.volume or 0),
            float(row.amount or 0),
            float(row.pct_change or 0),
            now,
        )
        for row in df.itertuples(index=False)
    ]
    execute_many(
        """
        INSERT OR REPLACE INTO stock_daily(
            stock_code, trade_date, open_price, close_price, high_price, low_price,
            volume, amount, pct_change, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    if rows:
        execute(
            """
            INSERT INTO stock_info(stock_code, stock_name, market)
            VALUES (?, ?, ?)
            ON CONFLICT(stock_code) DO UPDATE SET stock_name = excluded.stock_name, updated_at = ?
            """,
            (rows[0][0], stock_name or rows[0][0], "A股", current_time()),
        )
    return len(rows)


def save_indicators(stock_code: str) -> int:
    df = get_daily_dataframe(stock_code)
    if df.empty:
        return 0
    df = compute_indicators(df)
    now = current_time()
    rows = [
        (
            row.stock_code,
            row.trade_date,
            float(row.ma5),
            float(row.ma10),
            float(row.ma20),
            float(row.rsi),
            float(row.macd),
            float(row.macd_signal),
            float(row.macd_hist),
            float(row.volume_ma5),
            float(row.return_rate),
            now,
        )
        for row in df.itertuples(index=False)
    ]
    execute_many(
        """
        INSERT OR REPLACE INTO stock_indicator(
            stock_code, trade_date, ma5, ma10, ma20, rsi, macd, macd_signal,
            macd_hist, volume_ma5, return_rate, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    return len(rows)


def fetch_and_store(stock_code: str, start_date: str, end_date: str) -> dict:
    stock_code = validate_stock_code(stock_code)
    if not start_date or not end_date:
        start_date, end_date = default_date_range()
    stock_name = get_stock_name(stock_code)
    if local_data_covers(stock_code, start_date, end_date):
        indicator_count = save_indicators(stock_code)
        write_log("DATA_FETCH", f"本地已有 {stock_code}({stock_name}) 指定范围行情，跳过重复联网采集", stock_code=stock_code)
        return {
            "stock_code": stock_code,
            "stock_name": stock_name,
            "insert_count": 0,
            "indicator_count": indicator_count,
            "message": "本地数据库已有该股票指定日期范围的真实行情，已跳过重复联网采集",
        }
    try:
        df = fetch_a_stock(stock_code, start_date, end_date)
    except RuntimeError as exc:
        summary = local_data_summary(stock_code)
        if summary and summary["count"]:
            indicator_count = save_indicators(stock_code)
            message = (
                f"真实行情接口暂时不可用，已保留本地真实数据："
                f"{summary['min_date']} 至 {summary['max_date']}，共 {summary['count']} 条。"
                f"接口原因：{exc}。"
            )
            write_log("DATA_FETCH", message, "WARNING", stock_code=stock_code)
            return {
                "stock_code": stock_code,
                "stock_name": stock_name,
                "insert_count": 0,
                "indicator_count": indicator_count,
                "message": message,
            }
        raise
    count = save_stock_daily(df, stock_name)
    indicator_count = save_indicators(stock_code)
    write_log("DATA_FETCH", f"采集 {stock_code}({stock_name}) 行情 {count} 条，指标 {indicator_count} 条", stock_code=stock_code)
    return {"stock_code": stock_code, "stock_name": stock_name, "insert_count": count, "indicator_count": indicator_count}


def get_daily_dataframe(stock_code: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
    sql = "SELECT * FROM stock_daily WHERE stock_code = ?"
    params: list = [stock_code]
    if start_date:
        sql += " AND trade_date >= ?"
        params.append(start_date)
    if end_date:
        sql += " AND trade_date <= ?"
        params.append(end_date)
    sql += " ORDER BY trade_date ASC"
    return pd.DataFrame(fetch_all(sql, params))


def list_daily(stock_code: str, start_date: str | None = None, end_date: str | None = None) -> list[dict]:
    sql = """
        SELECT d.*, COALESCE(i.stock_name, d.stock_code) AS stock_name
        FROM stock_daily d
        LEFT JOIN stock_info i ON i.stock_code = d.stock_code
        WHERE d.stock_code = ?
    """
    params: list = [stock_code]
    if start_date:
        sql += " AND d.trade_date >= ?"
        params.append(start_date)
    if end_date:
        sql += " AND d.trade_date <= ?"
        params.append(end_date)
    sql += " ORDER BY d.trade_date ASC"
    return fetch_all(sql, params)


def list_stocks() -> list[dict]:
    return fetch_all(
        """
        SELECT
            i.stock_code,
            COALESCE(i.stock_name, i.stock_code) AS stock_name,
            i.market,
            MIN(d.trade_date) AS start_date,
            MAX(d.trade_date) AS last_trade_date,
            COUNT(d.id) AS daily_count,
            i.updated_at
        FROM stock_info i
        LEFT JOIN stock_daily d ON d.stock_code = i.stock_code
        GROUP BY i.stock_code, i.stock_name, i.market, i.updated_at
        ORDER BY last_trade_date DESC, i.stock_code ASC
        """
    )
