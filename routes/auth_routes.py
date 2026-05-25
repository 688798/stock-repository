from flask import Blueprint, redirect, render_template, request, session, url_for

from services.auth_service import authenticate, register_user

auth_bp = Blueprint("auth", __name__)


@auth_bp.get("/login")
def login_page():
    return render_template("login.html", error="")


@auth_bp.post("/login")
def login_submit():
    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    user = authenticate(username, password)
    if not user:
        return render_template("login.html", error="用户名或密码错误")
    session["user_id"] = user["id"]
    return redirect(url_for("dashboard_page"))


@auth_bp.get("/register")
def register_page():
    return render_template("register.html", error="")


@auth_bp.post("/register")
def register_submit():
    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    display_name = request.form.get("display_name", "").strip()
    try:
        user_id = register_user(username, password, display_name)
        session["user_id"] = user_id
        return redirect(url_for("dashboard_page"))
    except Exception as exc:
        return render_template("register.html", error=str(exc))


@auth_bp.get("/logout")
def logout():
    session.clear()
    return redirect(url_for("auth.login_page"))
