# A 股涨跌趋势预测系统

## 项目简介

本项目是基于 Flask、SQLite、PyTorch 的 A 股涨跌趋势预测管理系统。系统支持真实 A 股历史行情采集、股票数据管理、LSTM 与 Transformer 模型训练、单模型/双模型趋势预测、预测记录管理、预测与实际行情对比、用户注册登录以及管理员/普通用户权限隔离。

管理员可以管理股票数据、训练模型、删除模型和查看全部用户预测记录；普通用户可以查看已有股票数据、执行预测、查看并删除自己的预测记录。预测记录按用户隔离，管理员端会显示来源用户。

## 技术栈

| 模块 | 技术 |
| --- | --- |
| 后端框架 | Flask |
| 页面模板 | Jinja2 |
| 数据库 | SQLite |
| 深度学习 | PyTorch |
| 模型 | LSTM、Transformer |
| 数据处理 | pandas、numpy、scikit-learn |
| 行情数据 | 东方财富直连、akshare、Sina、Tencent |
| 前端 | HTML、CSS、JavaScript、ECharts |
| 模型文件 | `.pth` 权重文件、`.pkl` 标准化器 |

## 项目结构

```text
stock_prediction_system/
├── app.py                         # Flask 应用入口与页面路由
├── config.py                      # 数据库、模型目录、特征字段配置
├── requirements.txt               # Python 依赖
├── README.md                      # 项目说明
├── database/
│   ├── db.py                      # SQLite 连接、初始化、迁移与默认用户
│   ├── schema_sqlite.sql          # 数据库表结构
│   └── stock_prediction.db        # 本地业务数据库
├── deep_models/
│   ├── lstm_model.py              # LSTM 分类模型
│   ├── transformer_model.py       # Transformer 分类模型
│   └── saved/                     # 训练后的模型与 scaler 文件
├── routes/
│   ├── auth_routes.py             # 登录、注册、退出
│   ├── dashboard_routes.py        # 仪表盘 API
│   ├── log_routes.py              # 系统日志 API
│   ├── model_routes.py            # 模型训练、模型记录 API
│   ├── predict_routes.py          # 预测、预测记录、实际对比 API
│   ├── response.py                # 统一 JSON 响应
│   └── stock_routes.py            # 股票数据 API
├── services/
│   ├── auth_service.py            # 用户认证与权限控制
│   ├── compare_service.py         # 预测结果与实际行情对比
│   ├── data_fetch_service.py      # 真实行情采集、股票名称、行情入库
│   ├── delete_service.py          # 股票、模型、预测记录删除
│   ├── evaluate_service.py        # 模型评估指标计算
│   ├── feature_service.py         # 技术指标计算
│   ├── log_service.py             # 系统日志
│   ├── predict_service.py         # 模型加载与趋势预测
│   ├── preprocess_service.py      # 训练数据集构建
│   └── train_service.py           # 模型训练与训练记录管理
├── static/
│   ├── css/app.css                # 系统界面样式
│   └── js/app.js                  # 页面交互、表格与图表渲染
└── templates/
    ├── dashboard.html             # 首页总览
    ├── layout.html                # 后台统一布局
    ├── login.html                 # 登录页
    ├── logs.html                  # 系统日志页
    ├── model_train.html           # 模型训练页
    ├── prediction.html            # 趋势预测页
    ├── prediction_records.html    # 预测记录页
    ├── register.html              # 注册页
    └── stock_data.html            # 股票数据页
```

## 运行方式

1. 进入项目目录：

```powershell
cd C:\Users\hzz\Desktop\bs\stock_prediction_system
```

2. 安装依赖：

```powershell
python -m pip install -r requirements.txt
```

3. 启动系统：

```powershell
python app.py
```

4. 浏览器访问：

```text
http://127.0.0.1:5000
```

## 默认账号

| 角色 | 用户名 | 密码 | 权限 |
| --- | --- | --- | --- |
| 管理员 | `admin` | `admin123` | 股票数据管理、模型训练、系统日志、全部预测记录 |
| 普通用户 | `user` | `user123` | 查看股票数据、执行预测、管理自己的预测记录 |

新用户可在注册页自行注册，默认角色为普通用户。

## 核心功能

### 股票数据管理

- 管理员可新增采集真实 A 股数据，股票代码使用真实 6 位代码，例如 `000001`、`000002`。
- 未填写起止日期时，系统默认采集近三年数据，结束日期按当前系统日期计算。
- 股票数据列表显示股票代码、股票名称、起始日期、最后交易日和行情条数。
- 查询行情后显示收盘价曲线，并在曲线下方展示最近一个月行情数据。
- 采集重复数据时会优先判断本地数据覆盖范围，避免重复联网导致接口或代理异常。
- 当东方财富接口不可用时，系统会继续尝试 akshare、Sina、Tencent 等真实数据源；若仍失败，会返回明确原因。

### 模型训练

- 支持 LSTM 与 Transformer 两类模型。
- 训练时选择已有股票、模型类型、窗口长度、预测周期、训练截止日期和训练轮数。
- 训练开始日期不由用户输入，系统按训练截止日期和窗口长度自动推导参考窗口。
- 同一股票、同一模型、同一窗口长度、同一预测周期、同一训练截止日期再次训练时，会覆盖原模型文件和训练记录。
- 同一模型的不同训练截止日期会保留为不同训练记录，页面中通过不同颜色区分。
- 模型训练页同时展示训练记录和准确率、精确率、召回率、F1、AUC 等评估指标。

### 趋势预测

- 支持单模型预测和双模型预测。
- 单模型预测由用户下拉选择具体训练记录执行，不显示双模型概率曲线。
- 双模型预测优先匹配同一股票、同一窗口长度、同一预测周期、同一截止日期的 LSTM 与 Transformer。
- 预测结果保存股票代码、股票名称、模型名称、涨跌概率、预测方向、参考窗口、模型数据区间和预测周期。
- 同一用户、同一股票、同一模型、同一预测起止日期再次预测时，会覆盖原预测记录。

### 预测与实际对比

- 用户可在预测记录页选择某条预测记录进行实际行情对比。
- 系统会自动采集预测基准日之后到当前日期的真实行情数据。
- 对比结果包含基准收盘价、实际结束收盘价、实际涨跌幅、后续交易日数量、实际方向和模型是否准确。
- 若后续交易日不足预测周期，系统会标记为交易日不足，暂不判定准确性。

### 权限与界面

- 管理员和普通用户登录后看到的菜单和数据范围不同。
- 管理员可查看全部用户预测记录，普通用户只能查看自己的预测记录。
- 所有主要表格表头固定，并在字段名下方显示中文解释。
- 登录页使用股票曲线虚化背景，后台采用固定左侧导航和 16:9 风格的管理系统界面。

## 主要页面

| 路径 | 页面 | 权限 |
| --- | --- | --- |
| `/login` | 登录 | 公开 |
| `/register` | 注册 | 公开 |
| `/dashboard` | 首页总览 | 登录用户 |
| `/stocks` | 股票数据 | 登录用户，采集/删除需管理员 |
| `/models/train` | 模型训练 | 管理员 |
| `/predict` | 趋势预测 | 登录用户 |
| `/predictions` | 预测记录 | 登录用户 |
| `/logs` | 系统日志 | 管理员 |

## 主要 API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/dashboard/summary` | 仪表盘统计 |
| `GET` | `/api/stocks/list` | 已有股票数据 |
| `POST` | `/api/stocks/fetch` | 采集真实行情 |
| `GET` | `/api/stocks/daily` | 查询日行情 |
| `GET` | `/api/stocks/indicators` | 查询技术指标 |
| `DELETE` | `/api/stocks/<stock_code>` | 删除股票及关联数据 |
| `POST` | `/api/models/train` | 训练模型 |
| `GET` | `/api/models/train-records` | 查询训练记录 |
| `GET` | `/api/models/available` | 查询可用于预测的模型 |
| `DELETE` | `/api/models/train-records/<id>` | 删除模型记录 |
| `POST` | `/api/predict` | 单模型预测 |
| `POST` | `/api/predict/all` | 双模型预测 |
| `GET` | `/api/predictions` | 查询预测记录 |
| `DELETE` | `/api/predictions/<id>` | 删除预测记录 |
| `POST` | `/api/predictions/<id>/compare` | 预测与实际行情对比 |
| `GET` | `/api/logs` | 查询系统日志 |

## 数据库说明

| 表名 | 用途 |
| --- | --- |
| `users` | 用户、密码哈希、角色、显示名称 |
| `stock_info` | 股票代码、股票名称、市场、创建/更新时间 |
| `stock_daily` | 股票每日真实行情 |
| `stock_indicator` | MA、RSI、MACD 等技术指标 |
| `model_train_record` | 模型训练记录、模型文件路径、窗口与预测周期 |
| `model_eval_result` | 准确率、精确率、召回率、F1、AUC、混淆矩阵 |
| `prediction_record` | 预测记录、用户、模型、预测结果、实际对比结果 |
| `system_log` | 数据采集、训练、预测、删除等日志 |

## 清理与维护说明

- `__pycache__`、临时截图、浏览器测试图片不属于项目源码，可安全删除。
- `database/stock_prediction.db` 是本地业务数据库，删除会清空用户、股票、模型记录和预测记录。
- `deep_models/saved/` 保存训练模型和标准化器，删除后对应模型将无法继续预测。
- `logs/` 当前仅作为运行目录预留，系统日志主要保存在数据库 `system_log` 表中。

## 注意事项

- 本系统使用真实行情接口，联网、代理、接口限流或数据源临时不可用都可能导致采集失败。
- A 股非交易日不会产生当日行情，所以最后交易日可能早于系统日期。
- 模型预测结果仅用于学习和毕业设计演示，不构成投资建议。
