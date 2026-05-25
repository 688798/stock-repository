from flask import Blueprint, request

from routes.response import fail, ok
from services.auth_service import admin_required, current_user, login_required
from services.delete_service import delete_train_record
from services.train_service import list_train_records, train_model
from config import DEFAULT_BATCH_SIZE, DEFAULT_EPOCHS, DEFAULT_PREDICT_DAYS, DEFAULT_WINDOW_SIZE

model_bp = Blueprint("model_api", __name__, url_prefix="/api/models")


@model_bp.post("/train")
@admin_required
def train():
    payload = request.get_json(silent=True) or {}
    user = current_user()
    try:
        result = train_model(
            stock_code=payload.get("stock_code", ""),
            model_name=payload.get("model_name", "LSTM"),
            window_size=int(payload.get("window_size") or DEFAULT_WINDOW_SIZE),
            predict_days=int(payload.get("predict_days") or DEFAULT_PREDICT_DAYS),
            epochs=int(payload.get("epochs") or DEFAULT_EPOCHS),
            batch_size=int(payload.get("batch_size") or DEFAULT_BATCH_SIZE),
            created_by=user["id"],
            data_end_date=payload.get("data_end_date"),
        )
        return ok(result, "模型训练完成")
    except Exception as exc:
        return fail(str(exc))


@model_bp.get("/train-records")
@admin_required
def train_records():
    return ok(list_train_records(request.args.get("stock_code"), request.args.get("model_name")), "查询成功")


@model_bp.get("/available")
@login_required
def available_models():
    return ok(list_train_records(request.args.get("stock_code"), request.args.get("model_name")), "查询成功")

@model_bp.delete("/train-records/<int:record_id>")
@admin_required
def delete_train_record_route(record_id):
    try:
        delete_train_record(record_id)
        return ok({"id": record_id}, "模型记录已删除")
    except Exception as exc:
        return fail(str(exc))
