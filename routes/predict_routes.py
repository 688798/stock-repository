from flask import Blueprint, request

from routes.response import fail, ok
from services.auth_service import current_user, login_required
from services.compare_service import compare_prediction
from services.delete_service import delete_prediction
from services.predict_service import list_predictions, predict_both_models, predict_trend
from config import DEFAULT_PREDICT_DAYS, DEFAULT_WINDOW_SIZE

predict_bp = Blueprint("predict_api", __name__, url_prefix="/api")


@predict_bp.post("/predict")
@login_required
def predict():
    payload = request.get_json(silent=True) or {}
    user = current_user()
    try:
        result = predict_trend(
            stock_code=payload.get("stock_code", ""),
            model_name=payload.get("model_name", "LSTM"),
            window_size=int(payload.get("window_size") or DEFAULT_WINDOW_SIZE),
            predict_days=int(payload.get("predict_days") or DEFAULT_PREDICT_DAYS),
            train_record_id=payload.get("train_record_id") or None,
            user_id=user["id"],
        )
        return ok(result, "预测成功")
    except Exception as exc:
        return fail(str(exc))


@predict_bp.post("/predict/all")
@login_required
def predict_all():
    payload = request.get_json(silent=True) or {}
    user = current_user()
    try:
        result = predict_both_models(
            stock_code=payload.get("stock_code", ""),
            window_size=int(payload.get("window_size") or DEFAULT_WINDOW_SIZE),
            predict_days=int(payload.get("predict_days") or DEFAULT_PREDICT_DAYS),
            user_id=user["id"],
        )
        return ok(result, "双模型预测完成")
    except Exception as exc:
        return fail(str(exc))


@predict_bp.get("/predictions")
@login_required
def predictions():
    user = current_user()
    user_id = None if user["role"] == "admin" else user["id"]
    return ok(list_predictions(request.args.get("stock_code"), request.args.get("model_name"), user_id), "查询成功")


@predict_bp.delete("/predictions/<int:prediction_id>")
@login_required
def delete_prediction_route(prediction_id):
    try:
        delete_prediction(prediction_id, current_user())
        return ok({"id": prediction_id}, "预测记录已删除")
    except PermissionError as exc:
        return fail(str(exc), 403)
    except Exception as exc:
        return fail(str(exc))


@predict_bp.post("/predictions/<int:prediction_id>/compare")
@login_required
def compare_prediction_route(prediction_id):
    try:
        result = compare_prediction(prediction_id, current_user())
        return ok(result, "实际情况对比完成")
    except PermissionError as exc:
        return fail(str(exc), 403)
    except Exception as exc:
        return fail(str(exc))
