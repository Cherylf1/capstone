# FraudGuard · AI 反诈短信智能拦截系统

**中文 | [English](README.en.md)**

本地部署的短信反诈系统。每条短信在本机完成「规则引擎 → 小型分类模型 → 本地大模型」三级检测，输出风险分与诈骗类型，命中则拦截并上报到本地模拟举报平台。推理、检索和数据落库都不出本机；唯一的对外行为是高危邮件提醒（经 SMTP 中继）。

Ollama 不可用时自动降级为纯规则 + 分类器检测，服务不中断。

## 主要功能

- **三层检测流水线**：L1 关键词/正则规则、L2 BERT 与 TF-IDF+LR 分类器、L3 本地 qwen2.5:7b 裁决，命中判定用 OR 融合
- **抗混淆预处理**：全角归一、同形异体字还原、拆字/插符还原，附发送方风险画像
- **RAG 增强**：把历史举报中最相似的 3 条注入 L3 提示词，embedding 结果落盘缓存
- **智能体编排**：LangGraph 状态机串起 检测 → 拦截/上报 → 放行
- **多租户隔离**：SQLite 按 `user_id` 隔离举报记录、日志与样本；账号体系走 MySQL
- **可视化与导出**：Dashboard 统计、趋势分布、Excel 导出、主动学习待标注队列
- **多种评估模式**：`full` / `rule_only` / `llm_only` / `no_rag` / `no_robust` 消融对比

## 技术栈

| 层次 | 选型 |
| --- | --- |
| Web 服务 | FastAPI + Uvicorn，前端为原生 HTML/JS + 本地 Chart.js |
| 编排 | LangGraph + LangChain |
| L2 模型 | 微调中文 BERT（PyTorch / Transformers），TF-IDF + LogisticRegression 兜底 |
| L3 模型 | Ollama `qwen2.5:7b`，`nomic-embed-text` 做向量化 |
| 存储 | SQLite（WAL 模式，业务数据）、MySQL 8（账户体系） |
| 认证 | bcrypt 密码哈希 + JWT + 登录失败锁定 |

## 检测流程

```mermaid
flowchart TD
    A["POST /api/detect"] --> B["sms_agent.process_sms<br/>LangGraph 状态机"]
    B --> C["预处理<br/>全角归一 / 同形字还原 / 发送方画像"]
    C --> D{"L1 规则引擎<br/>10 类关键词 + 10 条正则"}
    D -->|"加权分 ≥10（无正常词时 ≥8）<br/>且命中 ≥2 条"| G["判定：诈骗"]
    D -->|未能定论| E{"L2 ML 分类器<br/>BERT → TF-IDF+LR"}
    E -->|"P ≥ 0.95"| G
    E -->|"P ≤ 0.05"| H["判定：正常"]
    E -->|"其余区间，升级裁决"| F{"L3 本地 LLM<br/>qwen2.5:7b + RAG Top3"}
    F -->|"置信度 ≥ 0.75"| G
    F -->|低于阈值| H
    G --> I["intercept 节点<br/>上报 mock 平台 :8000"]
    I --> J["高危 → 邮件提醒"]
    H --> K["pass 节点"]
```

**风险分（0–100）**：关键词强度（≤30）+ 语义置信度（≤25）+ 历史匹配（当前关闭）+ 发送方风险（−5 ~ +18）。`≥67` 高危，`≥34` 中危，`<34` 低危。

> L3 调用失败或 JSON 解析失败时，会退回关键词判定，并把 `detect_layer` 标记为 `rule_engine (offline)`。

## 快速开始

### 1. 环境与依赖

```powershell
cd D:\capstone\Project
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121   # 仅 GPU 需要
pip install -r requirements-dev.txt
```

`requirements-dev.txt` 里同时包含运行依赖和测试依赖，必须整份安装。测试环境为 Python 3.12.8 / Windows。

### 2. 本地模型（L3 与 RAG，建议装）

```powershell
ollama serve
ollama pull qwen2.5:7b
ollama pull nomic-embed-text     # 可省略，缺失时回退到 qwen2.5
```

### 3. MySQL（账户库，可选）

配置环境变量 `MYSQL_HOST` / `MYSQL_PORT` / `MYSQL_USER` / `MYSQL_PASSWORD` / `MYSQL_DATABASE`（默认库名 `fraud_system`），首次连接会自动建库建表。不配 MySQL 时检测照常可用，只有注册和登录不可用。

```powershell
$env:MYSQL_PASSWORD="你的MySQL密码"
$env:JWT_SECRET="一串足够长的随机字符串"
```

`JWT_SECRET` 不设也不会崩，但服务每次重启都会生成新的临时密钥，之前发出的 Token 会全部失效，所以正式使用前务必显式设置。

### 4. 启动（两个终端）

```powershell
.\venv\Scripts\python.exe mock_report_server.py   # 模拟举报平台 127.0.0.1:8000
.\venv\Scripts\python.exe app.py                  # 主应用 0.0.0.0:8080，自动开浏览器
```

`start_server.bat` 只启动主应用，不启动上报平台，且里面写死了项目路径和内网 IP，换机器前需要改。

### 5. 首次使用

先调用 `POST /api/normal_sms/init_default` 灌入 20 条正常样本，否则 `/api/evaluate` 会返回 "No samples in database"。

### 6. 邮件提醒（可选）

发件账号、收件人和授权码全部通过环境变量传入，代码里不含任何真实账号：

```powershell
$env:SENDER_EMAIL="你的QQ邮箱@qq.com"
$env:SENDER_PASSWORD="你的QQ邮箱SMTP授权码"
$env:RECEIVER_EMAIL="接收提醒的邮箱"      # 可省略，留空则发给发件人自己

setx SENDER_EMAIL "你的QQ邮箱@qq.com"     # 永久生效，需重开终端
setx SENDER_PASSWORD "你的QQ邮箱SMTP授权码"
```

`SMTP_SERVER` 和 `SMTP_PORT` 可选，默认 `smtp.qq.com:465`。未配置 `SENDER_EMAIL` 或 `SENDER_PASSWORD` 时会打印 `SMTP account or credential not configured` 并跳过发信，不影响检测。

## 模型权重

**本仓库不含模型权重**（`model.safetensors` 约 390 MB，超过 GitHub 单文件 100 MB 上限），`models/` 已在 `.gitignore` 中排除。三种获取方式：

1. 用 `train_bert_v2.py` 自行训练，产物写到 `models/bert-sms-fraud-v2/`
2. 从本仓库 Release 页面下载附件（如有）
3. 缺权重时系统仍可运行：`ml_classifier.py` 找不到 BERT 会自动降级到 `sms_lr.joblib`（TF-IDF+LR），再退到 L3

目录层级需要对齐 `ml_classifier.py` 里的 `models/bert-sms-fraud-v2/`，即：

```
models/
├── bert-sms-fraud-v2/          # BERT 权重 + tokenizer + config
│   ├── model.safetensors
│   ├── config.json
│   ├── tokenizer.json
│   └── tokenizer_config.json
├── fraud_type_clf_v2.joblib    # 四分类诈骗类型模型
└── sms_lr.joblib               # TF-IDF + LR 兜底模型
```

## 项目结构

```
app.py                     FastAPI 主应用（约 2800 行，含内嵌前端）
auth.py                    MySQL 认证：bcrypt + JWT + 登录限流
database.py                SQLite 访问层（举报、日志、类型、标注、样本）
fraud_detector.py          三层检测引擎、鲁棒归一化、风险打分
ml_classifier.py           L2：BERT → TF-IDF+LR → 升级到 L3
text_normalizer.py         文本归一化与反混淆
rag_engine.py              RAG 检索（Ollama embedding、余弦相似、磁盘缓存）
sms_agent.py               LangGraph 状态机：检测 → 拦截/上报/放行
sms_parser.py              短信解析
email_notifier.py          高危邮件提醒
mock_report_server.py      模拟举报平台（:8000，多租户按 X-User-ID 区分）
train_bert_v2.py           二分类 BERT 重训脚本
train_fraud_type_v2.py     四分类类型模型重训脚本
fraud_detector.py          三层引擎
sample/                    CCL2023 短信数据集（5 个 CSV）
static/chart.min.js        本地 Chart.js
tests/                     pytest 用例
models/                    模型权重（不随仓库分发）
fraud_system.db            SQLite 主库（含 .db-wal / .db-shm，WAL 模式备份时三件一起拷）
```

## 主要接口

**主应用（:8080）**

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/detect` | 单条检测 |
| POST | `/api/batch_detect` | 批量检测 |
| POST | `/api/parse_sms_file` | 上传文件解析 |
| POST | `/api/register` `/api/login` | 注册 / 登录 |
| GET | `/api/reports` `/api/export/excel` | 举报记录 / 导出 |
| GET | `/api/logs` `/api/dashboard/stats` | 操作日志 / 看板统计 |
| GET·POST·DELETE | `/api/fraud_types` | 自定义诈骗类型 |
| POST | `/api/evaluate` | 评估，支持 5 种模式 |
| GET·POST | `/api/pending_labels` | 主动学习待标注队列 |
| GET·POST·DELETE | `/api/normal_sms` | 正常样本管理 |

**模拟举报平台（:8000）**：`POST /api/report`、`/api/batch_report`，`GET /api/reports`、`/api/stats/distribution`、`/api/stats/trends`、`/api/export/excel`。

## 配置项

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `MYSQL_HOST` `MYSQL_PORT` `MYSQL_USER` `MYSQL_PASSWORD` `MYSQL_DATABASE` | — | 账户库连接 |
| `JWT_SECRET` | 未设置时启动随机生成 | **部署前必须显式设置**，否则服务重启后 token 全部失效 |
| `JWT_EXPIRE_HOURS` | 24 | Token 有效期 |
| `MAX_LOGIN_ATTEMPTS` / `LOCKOUT_MINUTES` | 5 / 15 | 登录失败锁定策略 |
| `OLLAMA_URL` | `http://localhost:11434` | 本地模型地址 |
| `SENDER_EMAIL` / `SENDER_PASSWORD` | 空 | 发件邮箱与 SMTP 授权码 |
| `RECEIVER_EMAIL` | 同 `SENDER_EMAIL` | 提醒邮件收件人 |
| `SMTP_SERVER` / `SMTP_PORT` | `smtp.qq.com` / `465` | SMTP 服务地址与 SSL 端口 |

端口占用：8080 主应用、8000 举报平台、11434 Ollama、3306 MySQL。

## 训练与测试

```powershell
.\venv\Scripts\python.exe train_bert_v2.py          # 重训二分类模型
.\venv\Scripts\python.exe train_fraud_type_v2.py    # 重训四分类类型模型
.\venv\Scripts\python.exe -m pytest tests -q        # 单元测试
```

两个训练脚本都使用 60/20/20 分层切分、`seed=42`，产物写入 `models/` 和 `reports/`。

**当前测试状态：79 个用例中 63 个通过，16 个失败**。失败原因是用例里的函数签名和断言没跟上代码改动，不是运行时崩溃。

## 数据说明

`sample/` 为 CCL2023 短信数据集，**仅限研究用途、非商业使用**，引用信息见 `sample/README.md`。类别分布：正常约 7.8k，冒充公检法 / 贷款 / 冒充客服 / 冒充熟人各约 1k。

## 安全与部署注意

1. 数据库密码、`JWT_SECRET`、SMTP 授权码均已改为环境变量读取，仓库内不含真实凭证；克隆后需自行配置（见「快速开始」）
2. `fraud_system.db` 以明文存储短信内容与举报记录，演示、截图、提交前请清空真实数据
3. `app.py` 绑定 `0.0.0.0:8080`，公网部署前应改为回环地址，并加反向代理与 HTTPS
4. 仓库目前没有 LICENSE 文件，`sample/` 数据的版权限制以数据集原始协议为准

## 已知问题

- 16 个 pytest 用例的签名与断言未同步（见上）
- 主动学习与正常样本管理只有后端接口，前端缺对应面板容器
- 关于页面仍写「数据存于本地 JSON」，实际已改为 SQLite；其中的 93% 召回率、0.3 s 耗时是历史数据，当前环境未复现
- `fraud_detector.py` 中风险打分的注释仍是旧的 40/35/25 权重，实际代码用 30/25/0 + 发送方风险
- L3 调用未传 `user_id`，RAG 检索固定使用租户 0
- 离线回退路径忽略发送方风险
- `start_server.bat` 硬编码了项目路径和内网 IP，且不启动上报平台

## 许可

代码部分未声明许可证。`sample/` 数据集版权归 CCL2023 组织方所有，仅限研究用途。