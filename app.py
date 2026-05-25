from flask import Flask, render_template

from config import SECRET_KEY, ensure_dirs
from database.db import init_db
from routes.auth_routes import auth_bp
from routes.dashboard_routes import dashboard_bp
from routes.log_routes import log_bp
from routes.model_routes import model_bp
from routes.predict_routes import predict_bp
from routes.stock_routes import stock_bp
from services.auth_service import admin_required, current_user, login_required


def create_app() -> Flask:
    ensure_dirs()
    init_db()
    app = Flask(__name__)
    app.config["SECRET_KEY"] = SECRET_KEY

    app.register_blueprint(auth_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(stock_bp)
    app.register_blueprint(model_bp)
    app.register_blueprint(predict_bp)
    app.register_blueprint(log_bp)

    @app.context_processor
    def inject_user():
        return {"current_user": current_user()}

    @app.route("/")
    @app.route("/dashboard")
    @login_required
    def dashboard_page():
        return render_template("dashboard.html", active="dashboard")

    @app.route("/stocks")
    @login_required
    def stock_page():
        return render_template("stock_data.html", active="stocks")

    @app.route("/models/train")
    @admin_required
    def train_page():
        return render_template("model_train.html", active="train")

    @app.route("/predict")
    @login_required
    def predict_page():
        return render_template("prediction.html", active="predict")

    @app.route("/predictions")
    @login_required
    def prediction_records_page():
        return render_template("prediction_records.html", active="records")

    @app.route("/logs")
    @admin_required
    def logs_page():
        return render_template("logs.html", active="logs")

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=True)
