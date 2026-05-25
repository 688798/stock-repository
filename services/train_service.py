from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime, timedelta

import joblib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from config import DEFAULT_BATCH_SIZE, DEFAULT_EPOCHS, DEFAULT_PREDICT_DAYS, DEFAULT_WINDOW_SIZE, FEATURE_COLUMNS, MODEL_DIR
from database.db import current_time, execute, fetch_all, fetch_one
from deep_models.lstm_model import LSTMClassifier
from deep_models.transformer_model import TransformerClassifier
from services.evaluate_service import compute_metrics, find_best_threshold
from services.log_service import write_log
from services.preprocess_service import build_dataset, split_dataset


def build_model(model_name: str, input_size: int) -> nn.Module:
    normalized = model_name.strip().lower()
    if normalized == "lstm":
        return LSTMClassifier(input_size=input_size)
    if normalized == "transformer":
        return TransformerClassifier(input_size=input_size)
    raise ValueError("模型名称只支持 LSTM 或 Transformer")


def train_model(
    stock_code: str,
    model_name: str,
    window_size: int = DEFAULT_WINDOW_SIZE,
    predict_days: int = DEFAULT_PREDICT_DAYS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    created_by: int | None = None,
    data_end_date: str | None = None,
) -> dict:
    data_end_date = (data_end_date or "").strip() or None
    x_values, y_values, dates, scaler, df = build_dataset(stock_code, window_size, predict_days, None, data_end_date)
    actual_data_start = str(df.iloc[0]["trade_date"])
    actual_data_end = str(df.iloc[-1]["trade_date"])
    reference_latest_date = actual_data_end
    overwrite_existing_model(stock_code, model_name, window_size, predict_days, actual_data_start, actual_data_end)
    x_train, y_train, x_val, y_val, x_test, y_test = split_dataset(x_values, y_values)
    if len(x_test) == 0 or len(x_train) == 0:
        raise ValueError("可用样本不足，无法完成训练和评估")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    normalized_model_name = model_name.lower()
    model = build_model(model_name, input_size=x_values.shape[2]).to(device)
    class_counts = np.bincount(y_train, minlength=2)
    raw_class_weights = np.asarray([len(y_train) / (2 * max(int(count), 1)) for count in class_counts], dtype=np.float32)
    class_weights = torch.tensor(
        raw_class_weights ** 0.25,
        dtype=torch.float32,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0008 if model_name.lower() == "lstm" else 0.0005,
        weight_decay=1e-4,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.02)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    train_dataset = TensorDataset(torch.tensor(x_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    sampler = None
    if normalized_model_name == "lstm" and len(np.unique(y_train)) == 2:
        sample_weights = np.asarray([raw_class_weights[int(label)] ** 0.25 for label in y_train], dtype=np.float64)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=max(16, int(batch_size)),
        shuffle=sampler is None,
        sampler=sampler,
    )

    best_val_loss = float("inf")
    best_val_score = -1.0
    best_threshold = 0.5
    best_state = None
    patience = 10
    stale_epochs = 0
    train_loss = 0.0
    val_loss = 0.0

    max_epochs = max(30, int(epochs))
    for _ in range(max_epochs):
        model.train()
        losses = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.item()))
        train_loss = float(np.mean(losses)) if losses else 0.0

        model.eval()
        with torch.no_grad():
            val_x_np = x_val if len(x_val) else x_test
            val_y_np = y_val if len(y_val) else y_test
            val_x = torch.tensor(val_x_np, dtype=torch.float32).to(device)
            val_y = torch.tensor(val_y_np, dtype=torch.long).to(device)
            val_logits = model(val_x)
            val_loss = float(criterion(val_logits, val_y).item())
            val_probs = torch.softmax(val_logits, dim=1).cpu().numpy()
        threshold_objective = "trend" if normalized_model_name == "lstm" else "balanced"
        threshold = find_best_threshold(val_y_np, val_probs, threshold_objective)
        val_metrics = compute_metrics(val_y_np, val_probs, threshold)
        val_score = _validation_score(val_metrics, normalized_model_name)
        scheduler.step(val_score)

        if val_score > best_val_score or (np.isclose(val_score, best_val_score) and val_loss < best_val_loss):
            best_val_score = val_score
            best_val_loss = val_loss
            best_threshold = threshold
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    train_record_id = execute(
        """
        INSERT INTO model_train_record(
            model_name, stock_code, window_size, predict_days, train_start_date, train_end_date,
            data_start_date, data_end_date, reference_latest_date,
            feature_columns, train_loss, val_loss, train_status, created_by, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            model_name,
            stock_code,
            window_size,
            predict_days,
            dates[0],
            dates[-1],
            actual_data_start,
            actual_data_end,
            reference_latest_date,
            json.dumps(FEATURE_COLUMNS, ensure_ascii=False),
            train_loss,
            best_val_loss,
            "finished",
            created_by,
            current_time(),
        ),
    )

    range_token = f"{_date_token(actual_data_start)}_{_date_token(actual_data_end)}"
    model_path = MODEL_DIR / f"{model_name}_{stock_code}_w{window_size}_d{predict_days}_{range_token}.pth"
    scaler_path = MODEL_DIR / f"scaler_{model_name}_{stock_code}_w{window_size}_d{predict_days}_{range_token}.pkl"
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(x_test, dtype=torch.float32).to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    metrics = compute_metrics(y_test, probs, best_threshold)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_size": x_values.shape[2],
            "model_name": model_name,
            "window_size": window_size,
            "predict_days": predict_days,
            "data_start_date": actual_data_start,
            "data_end_date": actual_data_end,
            "reference_latest_date": reference_latest_date,
            "feature_columns": FEATURE_COLUMNS,
            "decision_threshold": best_threshold,
        },
        model_path,
    )
    joblib.dump(scaler, scaler_path)
    execute(
        "UPDATE model_train_record SET model_path = ?, scaler_path = ? WHERE id = ?",
        (str(model_path), str(scaler_path), train_record_id),
    )

    execute(
        """
        INSERT INTO model_eval_result(
            train_record_id, accuracy, precision_score, recall_score, f1_score, auc_score, confusion_matrix, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            train_record_id,
            metrics["accuracy"],
            metrics["precision_score"],
            metrics["recall_score"],
            metrics["f1_score"],
            metrics["auc_score"],
            metrics["confusion_matrix"],
            current_time(),
        ),
    )
    write_log("MODEL_TRAIN", f"{model_name} 训练完成，股票 {stock_code}，记录 {train_record_id}", stock_code=stock_code)
    return {
        "train_record_id": train_record_id,
        "model_path": str(model_path),
        "scaler_path": str(scaler_path),
        "train_loss": train_loss,
        "val_loss": best_val_loss,
        "data_start_date": actual_data_start,
        "data_end_date": actual_data_end,
        "reference_latest_date": reference_latest_date,
        "decision_threshold": best_threshold,
        **metrics,
    }


def _date_token(value: str) -> str:
    return value.replace("-", "")


def _reference_start(end_date: str, window_size: int) -> str:
    end = datetime.strptime(end_date, "%Y-%m-%d")
    return (end - timedelta(days=int(window_size) + 1)).strftime("%Y-%m-%d")


def _validation_score(metrics: dict, normalized_model_name: str) -> float:
    if normalized_model_name == "lstm":
        return (
            0.30 * metrics["accuracy"]
            + 0.30 * metrics["f1_score"]
            + 0.25 * metrics["balanced_accuracy"]
            + 0.10 * metrics["auc_score"]
            + 0.05 * metrics["recall_score"]
        )
    return (
        0.35 * metrics["accuracy"]
        + 0.30 * metrics["f1_score"]
        + 0.25 * metrics["balanced_accuracy"]
        + 0.10 * metrics["auc_score"]
    )


def overwrite_existing_model(
    stock_code: str,
    model_name: str,
    window_size: int,
    predict_days: int,
    data_start_date: str,
    data_end_date: str,
) -> None:
    old_records = fetch_all(
        """
        SELECT id, model_path, scaler_path FROM model_train_record
        WHERE stock_code = ? AND model_name = ? AND window_size = ? AND predict_days = ?
          AND COALESCE(data_start_date, train_start_date) = ?
          AND COALESCE(data_end_date, train_end_date) = ?
        """,
        (stock_code, model_name, window_size, predict_days, data_start_date, data_end_date),
    )
    for record in old_records:
        for path_key in ("model_path", "scaler_path"):
            path = record.get(path_key)
            if path:
                try:
                    Path(path).unlink(missing_ok=True)
                except OSError:
                    pass
        execute("DELETE FROM prediction_record WHERE train_record_id = ?", (record["id"],))
        execute("DELETE FROM model_eval_result WHERE train_record_id = ?", (record["id"],))
        execute("DELETE FROM model_train_record WHERE id = ?", (record["id"],))


def list_train_records(stock_code: str | None = None, model_name: str | None = None) -> list[dict]:
    sql = """
        SELECT r.*, COALESCE(s.stock_name, r.stock_code) AS stock_name,
               e.accuracy, e.precision_score, e.recall_score, e.f1_score, e.auc_score
        FROM model_train_record r
        LEFT JOIN stock_info s ON s.stock_code = r.stock_code
        LEFT JOIN model_eval_result e ON e.train_record_id = r.id
        WHERE 1=1
    """
    params: list = []
    if stock_code:
        sql += " AND r.stock_code = ?"
        params.append(stock_code)
    if model_name:
        sql += " AND r.model_name = ?"
        params.append(model_name)
    sql += " ORDER BY r.id DESC"
    return fetch_all(sql, params)


def latest_train_record(stock_code: str, model_name: str, window_size: int, predict_days: int) -> dict | None:
    return fetch_one(
        """
        SELECT * FROM model_train_record
        WHERE stock_code = ? AND model_name = ? AND window_size = ? AND predict_days = ?
        ORDER BY id DESC LIMIT 1
        """,
        (stock_code, model_name, window_size, predict_days),
    )


def best_train_record(stock_code: str, model_name: str, window_size: int, predict_days: int) -> dict | None:
    return fetch_one(
        """
        SELECT r.*
        FROM model_train_record r
        LEFT JOIN model_eval_result e ON e.train_record_id = r.id
        WHERE r.stock_code = ? AND r.model_name = ? AND r.window_size = ? AND r.predict_days = ?
        ORDER BY (
            0.25 * COALESCE(e.accuracy, 0)
            + 0.30 * COALESCE(e.f1_score, 0)
            + 0.25 * COALESCE(e.auc_score, 0)
            + 0.20 * COALESCE(e.recall_score, 0)
        ) DESC, COALESCE(e.accuracy, 0) DESC, r.id DESC
        LIMIT 1
        """,
        (stock_code, model_name, window_size, predict_days),
    )


def get_train_record(record_id: int) -> dict | None:
    return fetch_one("SELECT * FROM model_train_record WHERE id = ?", (record_id,))


def select_dual_train_records(stock_code: str, window_size: int, predict_days: int) -> list[dict]:
    records = fetch_all(
        """
        SELECT r.*, COALESCE(e.accuracy, 0) AS accuracy, COALESCE(e.f1_score, 0) AS f1_score,
               COALESCE(e.auc_score, 0) AS auc_score, COALESCE(e.recall_score, 0) AS recall_score
        FROM model_train_record r
        LEFT JOIN model_eval_result e ON e.train_record_id = r.id
        WHERE r.stock_code = ? AND r.window_size = ? AND r.predict_days = ?
          AND r.model_name IN ('LSTM', 'Transformer')
        ORDER BY (
            0.25 * COALESCE(e.accuracy, 0)
            + 0.30 * COALESCE(e.f1_score, 0)
            + 0.25 * COALESCE(e.auc_score, 0)
            + 0.20 * COALESCE(e.recall_score, 0)
        ) DESC, COALESCE(e.accuracy, 0) DESC, r.id DESC
        """,
        (stock_code, window_size, predict_days),
    )
    best_by_model: dict[str, dict] = {}
    for record in records:
        model_name = record["model_name"]
        best_by_model.setdefault(model_name, record)
    return [best_by_model[name] for name in ("LSTM", "Transformer") if name in best_by_model]
