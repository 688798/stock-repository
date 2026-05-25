from flask import jsonify


def ok(data=None, message: str = "操作成功"):
    return jsonify({"success": True, "message": message, "data": data})


def fail(message: str, status: int = 400):
    return jsonify({"success": False, "message": message, "data": None}), status

