async function apiGet(url) {
  const res = await fetch(url);
  return await res.json();
}

async function apiPost(url, data) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  return await res.json();
}

async function apiDelete(url) {
  const res = await fetch(url, { method: "DELETE" });
  return await res.json();
}

function showAlert(message) {
  const el = document.querySelector("#alert");
  if (!el) return;
  el.textContent = message;
  el.style.display = "block";
}

function formData(formId) {
  const form = document.querySelector(formId);
  return Object.fromEntries(new FormData(form).entries());
}

const FIELD_LABELS = {
  id: "编号",
  created_at: "创建日期",
  updated_at: "更新日期",
  stock_code: "股票代码",
  stock_name: "股票名称",
  market: "市场",
  start_date: "起始日期",
  last_trade_date: "最后交易日",
  daily_count: "行情条数",
  trade_date: "交易日期",
  open_price: "开盘价",
  close_price: "收盘价",
  high_price: "最高价",
  low_price: "最低价",
  volume: "成交量",
  amount: "成交额",
  pct_change: "涨跌幅",
  ma5: "5日均线",
  ma10: "10日均线",
  ma20: "20日均线",
  rsi: "相对强弱指标",
  macd: "指数平滑异同平均线",
  macd_signal: "MACD信号线",
  macd_hist: "MACD柱状值",
  volume_ma5: "5日成交量均线",
  return_rate: "收益率",
  model_name: "模型名称",
  window_size: "窗口长度",
  predict_days: "预测周期",
  predict_result: "预测结果",
  predict_label: "预测标签",
  up_probability: "上涨评分",
  down_probability: "下跌评分",
  latest_trade_date: "最新交易日",
  predict_start_date: "预测开始日期",
  predict_end_date: "预测结束日期",
  reference_window_start_date: "参考窗口开始日期",
  reference_window_end_date: "参考窗口结束日期",
  model_data_start_date: "模型数据开始日期",
  model_data_end_date: "模型数据结束日期",
  model_reference_latest_date: "模型参考最新日期",
  compare_status: "对比状态",
  actual_start_date: "实际起始日期",
  actual_end_date: "实际结束日期",
  actual_base_close: "基准收盘价",
  actual_latest_close: "实际结束收盘价",
  actual_change_pct: "实际涨跌幅",
  actual_trading_days: "后续交易日数",
  actual_result: "实际结果",
  is_correct: "是否准确",
  actual_summary: "实际对比说明",
  compared_at: "对比日期",
  train_record_id: "训练记录编号",
  train_start_date: "训练样本开始日期",
  train_end_date: "训练样本结束日期",
  data_start_date: "训练数据开始日期",
  data_end_date: "训练数据结束日期",
  reference_latest_date: "参考最新交易日",
  train_loss: "训练损失",
  val_loss: "验证损失",
  train_status: "训练状态",
  model_path: "模型文件路径",
  scaler_path: "归一化文件路径",
  accuracy: "准确率",
  precision_score: "精确率",
  recall_score: "召回率",
  f1_score: "F1值",
  auc_score: "AUC值",
  log_type: "日志类型",
  log_level: "日志级别",
  related_stock_code: "相关股票代码",
  log_content: "日志内容",
  source_user: "来源用户",
  action: "操作",
};

const DECIMAL_FIELDS = new Set([
  "open_price",
  "close_price",
  "high_price",
  "low_price",
  "amount",
  "pct_change",
  "ma5",
  "ma10",
  "ma20",
  "rsi",
  "macd",
  "macd_signal",
  "macd_hist",
  "volume_ma5",
  "return_rate",
  "train_loss",
  "val_loss",
  "accuracy",
  "precision_score",
  "recall_score",
  "f1_score",
  "auc_score",
  "balanced_accuracy",
  "up_probability",
  "down_probability",
  "actual_base_close",
  "actual_latest_close",
  "actual_change_pct",
]);

function formatCell(col, value) {
  if (value === null || value === undefined || value === "") return "";
  if (DECIMAL_FIELDS.has(col)) {
    const num = Number(value);
    return Number.isFinite(num) ? num.toFixed(2) : value;
  }
  return value;
}

function renderTable(id, rows, columns) {
  const table = document.querySelector(id);
  if (!table) return;
  const body = rows.map((row) => {
    const cells = columns.map((col) => `<td>${formatCell(col, row[col])}</td>`).join("");
    return `<tr>${cells}</tr>`;
  }).join("");
  const head = columns.map((col) => `<th><div>${col}</div><small>${FIELD_LABELS[col] || "指标字段"}</small></th>`).join("");
  table.innerHTML = `<thead><tr>${head}</tr></thead><tbody>${body}</tbody>`;
}

function renderActionTable(id, rows, columns, actionLabel, actionHandler) {
  const table = document.querySelector(id);
  if (!table) return;
  const body = rows.map((row, index) => {
    const cells = columns.map((col) => `<td>${formatCell(col, row[col])}</td>`).join("");
    return `<tr>${cells}<td><button type="button" class="mini danger" data-index="${index}">${actionLabel}</button></td></tr>`;
  }).join("");
  const head = columns.map((col) => `<th><div>${col}</div><small>${FIELD_LABELS[col] || "指标字段"}</small></th>`).join("") +
    `<th><div>action</div><small>操作</small></th>`;
  table.innerHTML = `<thead><tr>${head}</tr></thead><tbody>${body}</tbody>`;
  table.querySelectorAll("button[data-index]").forEach((btn) => {
    btn.onclick = () => actionHandler(rows[Number(btn.dataset.index)]);
  });
}

function renderLineChart(id, rows, valueKey = "close_price") {
  const el = document.querySelector(id);
  if (!el || !window.echarts) return;
  const chart = echarts.init(el);
  chart.setOption({
    color: ["#5b5cf6", "#18b66a", "#ec4aa0"],
    tooltip: { trigger: "axis" },
    grid: { left: 48, right: 22, top: 28, bottom: 36 },
    xAxis: { type: "category", data: rows.map((r) => r.trade_date), axisLine: { lineStyle: { color: "#d9deea" } }, axisLabel: { color: "#7b8497" } },
    yAxis: { type: "value", scale: true, splitLine: { lineStyle: { color: "#edf0f6" } }, axisLabel: { color: "#7b8497" } },
    series: [{ type: "line", smooth: true, symbol: "none", lineStyle: { width: 3 }, areaStyle: { opacity: 0.08 }, data: rows.map((r) => Number(r[valueKey] || 0)), name: valueKey }],
  });
}

function renderBarChart(id, rows) {
  const el = document.querySelector(id);
  if (!el || !window.echarts) return;
  const chart = echarts.init(el);
  chart.setOption({
    color: ["#5b5cf6"],
    tooltip: {},
    grid: { left: 42, right: 18, top: 28, bottom: 52 },
    xAxis: { type: "category", data: rows.map((r) => `${r.model_name}-${r.stock_code}`), axisLabel: { rotate: 25, color: "#7b8497" }, axisLine: { lineStyle: { color: "#d9deea" } } },
    yAxis: { type: "value", max: 1, splitLine: { lineStyle: { color: "#edf0f6" } }, axisLabel: { color: "#7b8497" } },
    series: [{ type: "bar", data: rows.map((r) => Number(r.accuracy || 0)), name: "Accuracy", itemStyle: { borderRadius: [8, 8, 0, 0] } }],
  });
}

function setDefaultThreeYearRange(formId) {
  const form = document.querySelector(formId);
  if (!form) return;
  const end = new Date();
  const start = new Date();
  start.setFullYear(end.getFullYear() - 3);
  const fmt = (d) => d.toISOString().slice(0, 10);
  const startInput = form.querySelector("[name=start_date]");
  const endInput = form.querySelector("[name=end_date]");
  if (startInput) startInput.value = fmt(start);
  if (endInput) endInput.value = fmt(end);
}

function startClock(id) {
  const el = document.querySelector(id);
  if (!el) return;
  const tick = () => {
    const now = new Date();
    el.textContent = now.toLocaleString("zh-CN", { hour12: false });
  };
  tick();
  setInterval(tick, 1000);
}

function renderDualPredictionChart(id, rows) {
  const el = document.querySelector(id);
  if (!el || !window.echarts) return;
  const chart = echarts.init(el);
  chart.setOption({
    color: ["#5b5cf6", "#ec4aa0"],
    tooltip: { trigger: "axis" },
    legend: { data: ["上涨评分", "下跌评分"] },
    grid: { left: 42, right: 18, top: 48, bottom: 36 },
    xAxis: { type: "category", data: rows.map((r) => r.model_name), axisLine: { lineStyle: { color: "#d9deea" } }, axisLabel: { color: "#7b8497" } },
    yAxis: { type: "value", min: 0, max: 1, splitLine: { lineStyle: { color: "#edf0f6" } }, axisLabel: { color: "#7b8497" } },
    series: [
      { name: "上涨评分", type: "line", smooth: true, lineStyle: { width: 3 }, data: rows.map((r) => Number(r.up_probability || 0)) },
      { name: "下跌评分", type: "line", smooth: true, lineStyle: { width: 3 }, data: rows.map((r) => Number(r.down_probability || 0)) },
    ],
  });
}

async function fillStockSelect(selector) {
  const select = document.querySelector(selector);
  if (!select) return [];
  const res = await apiGet("/api/stocks/list");
  if (!res.success) {
    showAlert(res.message);
    return [];
  }
  select.innerHTML = res.data.map((row) => {
    const name = row.stock_name || row.stock_code;
    return `<option value="${row.stock_code}">${row.stock_code} - ${name}</option>`;
  }).join("");
  return res.data;
}

function openModal(id) {
  const el = document.querySelector(id);
  if (el) el.classList.add("open");
}

function closeModal(id) {
  const el = document.querySelector(id);
  if (el) el.classList.remove("open");
}

startClock("#systemClock");
