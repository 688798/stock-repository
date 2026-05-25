from flask import Blueprint, request

from database.db import fetch_all
from routes.response import fail, ok
from services.auth_service import admin_required, login_required
from services.data_fetch_service import fetch_and_store, list_daily, list_stocks, search_stocks
from services.delete_service import delete_stock

stock_bp = Blueprint("stock_api", __name__, url_prefix="/api/stocks")


@stock_bp.post("/fetch")
@admin_required
def fetch_stock():
    payload = request.get_json(silent=True) or {}
    try:
        result = fetch_and_store(payload.get("stock_code", ""), payload.get("start_date", ""), payload.get("end_date", ""))
        return ok(result, result.get("message", "股票数据采集成功"))
    except Exception as exc:
        return fail(str(exc))


@stock_bp.get("/daily")
@login_required
def daily():
    stock_code = request.args.get("stock_code", "")
    if not stock_code:
        return fail("stock_code 不能为空")
    rows = list_daily(stock_code, request.args.get("start_date"), request.args.get("end_date"))
    return ok(rows, "查询成功")


@stock_bp.get("/list")
@login_required
def stocks():
    return ok(list_stocks(), "查询成功")


@stock_bp.get("/indicators")
@login_required
def indicators():
    stock_code = request.args.get("stock_code", "")
    if not stock_code:
        return fail("stock_code 不能为空")
    rows = fetch_all(
        """
        SELECT t.*, COALESCE(s.stock_name, t.stock_code) AS stock_name
        FROM stock_indicator t
        LEFT JOIN stock_info s ON s.stock_code = t.stock_code
        WHERE t.stock_code = ?
        ORDER BY t.trade_date ASC
        """,
        (stock_code,),
    )
    return ok(rows, "查询成功")


@stock_bp.get("/search")
@login_required
def search():
    keyword = request.args.get("q", "")
    try:
        return ok(search_stocks(keyword), "查询成功")
    except Exception as exc:
        return fail(str(exc))


@stock_bp.delete("/<stock_code>")
@admin_required
def delete_stock_route(stock_code):
    try:
        delete_stock(stock_code)
        return ok({"stock_code": stock_code}, "股票数据已删除")
    except Exception as exc:
        return fail(str(exc))
