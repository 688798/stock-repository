from flask import Blueprint

from database.db import fetch_one
from routes.response import ok
from services.auth_service import current_user, login_required
from services.predict_service import list_predictions
from services.data_fetch_service import list_stocks
from services.train_service import list_train_records

dashboard_bp = Blueprint("dashboard_api", __name__, url_prefix="/api/dashboard")


@dashboard_bp.get("/summary")
@login_required
def summary():
    user = current_user()
    stock_count = fetch_one("SELECT COUNT(*) AS c FROM stock_info")["c"]
    daily_count = fetch_one("SELECT COUNT(*) AS c FROM stock_daily")["c"]
    model_count = fetch_one("SELECT COUNT(*) AS c FROM model_train_record")["c"]
    if user["role"] == "admin":
        prediction_count = fetch_one("SELECT COUNT(*) AS c FROM prediction_record")["c"]
        latest_predictions = list_predictions()[:5]
    else:
        prediction_count = fetch_one("SELECT COUNT(*) AS c FROM prediction_record WHERE user_id = ?", (user["id"],))["c"]
        latest_predictions = list_predictions(user_id=user["id"])[:5]
    return ok(
        {
            "stock_count": stock_count,
            "daily_count": daily_count,
            "model_count": model_count,
            "prediction_count": prediction_count,
            "latest_predictions": latest_predictions,
            "latest_models": list_train_records(),
            "stocks": list_stocks(),
            "role": user["role"],
        },
        "查询成功",
    )
