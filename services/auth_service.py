from __future__ import annotations

from functools import wraps

from flask import redirect, request, session, url_for
from werkzeug.security import check_password_hash
from werkzeug.security import generate_password_hash

from database.db import execute, fetch_one
from routes.response import fail


def authenticate(username: str, password: str) -> dict | None:
    user = fetch_one("SELECT * FROM users WHERE username = ?", (username,))
    if user and check_password_hash(user["password_hash"], password):
        return user
    return None


def register_user(username: str, password: str, display_name: str | None = None) -> int:
    username = (username or "").strip()
    if len(username) < 3:
        raise ValueError("用户名至少 3 个字符")
    if len(password or "") < 6:
        raise ValueError("密码至少 6 个字符")
    exists = fetch_one("SELECT id FROM users WHERE username = ?", (username,))
    if exists:
        raise ValueError("用户名已存在")
    return execute(
        "INSERT INTO users(username, password_hash, role, display_name) VALUES (?, ?, ?, ?)",
        (username, generate_password_hash(password), "user", display_name or username),
    )


def current_user() -> dict | None:
    user_id = session.get("user_id")
    if not user_id:
        return None
    return fetch_one("SELECT id, username, role, display_name, created_at FROM users WHERE id = ?", (user_id,))


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if current_user():
            return view(*args, **kwargs)
        if request.path.startswith("/api/"):
            return fail("请先登录", 401)
        return redirect(url_for("auth.login_page"))

    return wrapped


def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        user = current_user()
        if user and user["role"] == "admin":
            return view(*args, **kwargs)
        if request.path.startswith("/api/"):
            return fail("需要管理员权限", 403)
        return redirect(url_for("dashboard_page"))

    return wrapped
