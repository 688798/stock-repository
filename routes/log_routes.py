from flask import Blueprint, request

from routes.response import ok
from services.auth_service import admin_required
from services.log_service import list_logs

log_bp = Blueprint("log_api", __name__, url_prefix="/api/logs")


@log_bp.get("")
@admin_required
def logs():
    return ok(list_logs(request.args.get("log_type"), request.args.get("log_level")), "查询成功")
