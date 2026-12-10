# FraudGuard · AI Anti-Fraud SMS Interception System

**[中文](README.md) | English**

A locally deployed SMS anti-fraud system. Every incoming message goes through a three-layer pipeline — rule engine, small classifier, local LLM — that returns a risk score and fraud type, intercepts fraudulent messages, and reports them to a local mock reporting platform. Inference, retrieval and the system-of-record storage stay on the machine. The one outbound exception is high-risk email alerting, which sends the SMS text and verdict through an external SMTP relay.

When Ollama is unavailable the system degrades gracefully to rules plus classifiers, without the LLM layer.

## Features

- **Three-layer pipeline**: L1 keyword/regex rules, L2 BERT and TF-IDF+LR classifiers, L3 local `qwen2.5:7b` adjudication, fused with OR
- **Robust normalisation**: full-width folding, homoglyph recovery, character-splitting removal, plus sender risk profiling
- **RAG augmentation**: the top 3 most similar historical reports are injected into the L3 prompt; embeddings are cached on disk
- **Agent orchestration**: a LangGraph state machine drives detect → intercept/report → pass
- **Multi-tenant isolation**: SQLite scopes reports, logs and samples by `user_id`; accounts live in MySQL
- **Dashboard and export**: statistics, trends, Excel export, and an active-learning labelling queue
- **Ablation evaluation**: `full` / `rule_only` / `llm_only` / `no_rag` / `no_robust` modes

## Stack

| Layer | Choice |
| --- | --- |
| Web | FastAPI + Uvicorn, vanilla HTML/JS frontend with a local Chart.js build |
| Orchestration | LangGraph + LangChain |
| L2 models | Fine-tuned Chinese BERT (PyTorch / Transformers), TF-IDF + LogisticRegression fallback |
| L3 model | Ollama `qwen2.5:7b`, `nomic-embed-text` for embeddings |
| Storage | SQLite (WAL mode, business data), MySQL 8 (accounts) |
| Auth | bcrypt hashing + JWT + login attempt lockout |

## Detection pipeline

```mermaid
flowchart TD
    A["POST /api/detect"] --> B["sms_agent.process_sms<br/>LangGraph state machine"]
    B --> C["Preprocessing<br/>full-width folding / homoglyph recovery / sender profiling"]
    C --> D{"L1 rule engine<br/>10 keyword categories + 10 regex rules"}
    D -->|"weighted score >= 10 (>= 8 with no benign keyword)<br/>and at least 2 hits"| G["Verdict: fraud"]
    D -->|undecided| E{"L2 ML classifier<br/>BERT then TF-IDF+LR"}
    E -->|"P >= 0.95"| G
    E -->|"P <= 0.05"| H["Verdict: benign"]
    E -->|"in between, escalate"| F{"L3 local LLM<br/>qwen2.5:7b + RAG top 3"}
    F -->|"confidence >= 0.75"| G
    F -->|below threshold| H
    G --> I["intercept node<br/>report to mock platform :8000"]
    I --> J["high risk to email alert"]
    H --> K["pass node"]
```

**Risk score (0–100)**: keyword strength (max 30) + semantic confidence (max 25) + historical match (currently disabled) + sender risk (−5 to +18). `>= 67` high, `>= 34` medium, `< 34` low.

> If the L3 call or its JSON parsing fails, the system falls back to keyword rules and marks `detect_layer` as `rule_engine (offline)`.

## Quick start

### 1. Environment

```powershell
cd D:\capstone\Project
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121   # GPU only
pip install -r requirements-dev.txt
```

`requirements-dev.txt` bundles both runtime and test dependencies; install the whole file. Tested on Python 3.12.8 / Windows.

### 2. Local models (L3 and RAG, recommended)

```powershell
ollama serve
ollama pull qwen2.5:7b
ollama pull nomic-embed-text     # optional, falls back to qwen2.5
```

### 3. MySQL (accounts, optional)

Set `MYSQL_HOST` / `MYSQL_PORT` / `MYSQL_USER` / `MYSQL_PASSWORD` / `MYSQL_DATABASE` (default database `fraud_system`); the database and tables are created on first connection. Without MySQL, detection still works — only registration and login are unavailable.

```powershell
$env:MYSQL_PASSWORD="your-mysql-password"
$env:JWT_SECRET="a-long-random-string"
```

Leaving `JWT_SECRET` unset will not crash the app, but a fresh ephemeral key is generated on every start, invalidating all previously issued tokens. Set it explicitly before real use.

### 4. Run (two terminals)

```powershell
.\venv\Scripts\python.exe mock_report_server.py   # mock reporting platform 127.0.0.1:8000
.\venv\Scripts\python.exe app.py                  # main app 0.0.0.0:8080, opens a browser
```

`start_server.bat` starts the main app only (not the reporting platform) and hardcodes the project path and an intranet IP, so it needs editing on another machine.

### 5. First run

Call `POST /api/normal_sms/init_default` to seed 20 benign samples, otherwise `/api/evaluate` returns "No samples in database".

### 6. Email alerts (optional)

Sender account, recipient and credential all come from environment variables; no real account is stored in the code.

```powershell
$env:SENDER_EMAIL="your-qq-mail@qq.com"
$env:SENDER_PASSWORD="your-qq-smtp-auth-code"
$env:RECEIVER_EMAIL="where-to-send-alerts"      # optional, defaults to the sender

setx SENDER_EMAIL "your-qq-mail@qq.com"         # persistent, takes effect in a new terminal
setx SENDER_PASSWORD "your-qq-smtp-auth-code"
```

`SMTP_SERVER` and `SMTP_PORT` are optional and default to `smtp.qq.com:465`. If `SENDER_EMAIL` or `SENDER_PASSWORD` is missing, the module prints `SMTP account or credential not configured` and skips sending — detection is unaffected.

## Model weights

**This repository does not ship model weights.** `model.safetensors` is about 390 MB, over GitHub's 100 MB per-file limit, and `models/` is listed in `.gitignore`. Three ways to get them:

1. Train them yourself with `train_bert_v2.py`; output lands in `models/bert-sms-fraud-v2/`
2. Download them from this repository's Releases page, if attached
3. Run without them: `ml_classifier.py` falls back to `sms_lr.joblib` (TF-IDF+LR), then to L3

The directory layout must match the `models/bert-sms-fraud-v2/` path expected by `ml_classifier.py`:

```
models/
├── bert-sms-fraud-v2/          # BERT weights + tokenizer + config
│   ├── model.safetensors
│   ├── config.json
│   ├── tokenizer.json
│   └── tokenizer_config.json
├── fraud_type_clf_v2.joblib    # 4-class fraud type model
└── sms_lr.joblib               # TF-IDF + LR fallback
```

## Project layout

```
app.py                     FastAPI application (~2800 lines, frontend embedded)
auth.py                    MySQL auth: bcrypt + JWT + login rate limiting
database.py                SQLite access layer (reports, logs, types, labels, samples)
fraud_detector.py          Three-layer engine, robust normalisation, risk scoring
ml_classifier.py           L2: BERT then TF-IDF+LR then escalate to L3
text_normalizer.py         Text normalisation and de-obfuscation
rag_engine.py              RAG retrieval (Ollama embeddings, cosine, disk cache)
sms_agent.py               LangGraph state machine: detect, intercept/report/pass
sms_parser.py              SMS parsing
email_notifier.py          High-risk email alerts
mock_report_server.py      Mock reporting platform (:8000, tenant via X-User-ID)
train_bert_v2.py           Binary BERT retraining script
train_fraud_type_v2.py     4-class type model retraining script
sample/                    CCL2023 SMS dataset (5 CSVs)
static/chart.min.js        Local Chart.js
tests/                     pytest suite
models/                    Model weights (not distributed with the repo)
fraud_system.db            Main SQLite database (plus .db-wal / .db-shm, copy all three in WAL mode)
```

## Endpoints

**Main app (:8080)**

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/api/detect` | Detect a single message |
| POST | `/api/batch_detect` | Batch detection |
| POST | `/api/parse_sms_file` | Parse an uploaded file |
| POST | `/api/register` `/api/login` | Register / log in |
| GET | `/api/reports` `/api/export/excel` | Reports / export |
| GET | `/api/logs` `/api/dashboard/stats` | Operation logs / dashboard stats |
| GET·POST·DELETE | `/api/fraud_types` | Custom fraud types |
| POST | `/api/evaluate` | Evaluation, 5 modes |
| GET·POST | `/api/pending_labels` | Active-learning labelling queue |
| GET·POST·DELETE | `/api/normal_sms` | Benign sample management |

**Mock reporting platform (:8000)**: `POST /api/report`, `/api/batch_report`, `GET /api/reports`, `/api/stats/distribution`, `/api/stats/trends`, `/api/export/excel`.

## Configuration

| Variable | Default | Notes |
| --- | --- | --- |
| `MYSQL_HOST` `MYSQL_PORT` `MYSQL_USER` `MYSQL_PASSWORD` `MYSQL_DATABASE` | — | Accounts database |
| `JWT_SECRET` | random per start | **Must be set explicitly** in deployment |
| `JWT_EXPIRE_HOURS` | 24 | Token lifetime |
| `MAX_LOGIN_ATTEMPTS` / `LOCKOUT_MINUTES` | 5 / 15 | Login lockout policy |
| `OLLAMA_URL` | `http://localhost:11434` | Local model endpoint |
| `SENDER_EMAIL` / `SENDER_PASSWORD` | empty | Sender account and SMTP auth code |
| `RECEIVER_EMAIL` | same as `SENDER_EMAIL` | Alert recipient |
| `SMTP_SERVER` / `SMTP_PORT` | `smtp.qq.com` / `465` | SMTP endpoint |

Ports: 8080 main app, 8000 reporting platform, 11434 Ollama, 3306 MySQL.

## Training and tests

```powershell
.\venv\Scripts\python.exe train_bert_v2.py          # retrain the binary model
.\venv\Scripts\python.exe train_fraud_type_v2.py    # retrain the 4-class type model
.\venv\Scripts\python.exe -m pytest tests -q        # unit tests
```

Both training scripts use a 60/20/20 stratified split with `seed=42` and write to `models/` and `reports/`.

**Current test status: 63 of 79 passing, 16 failing.** The failures come from test signatures and assertions that have not kept up with code changes, not from runtime crashes.

## Data

`sample/` is the CCL2023 SMS dataset, **research use only, non-commercial**; see `sample/README.md` for citation. Distribution: roughly 7.8k benign, and about 1k each for impersonating law enforcement / loan / fake customer service / fake acquaintance.

## Security and deployment notes

1. Database password, `JWT_SECRET` and SMTP credentials are all read from environment variables; no real credentials are in the repo. Configure them after cloning (see Quick start)
2. `fraud_system.db` stores SMS text and report records in plaintext — clear real data before demos, screenshots or submission
3. `app.py` binds to `0.0.0.0:8080`; bind to loopback and add a reverse proxy with HTTPS before any public deployment
4. There is no LICENSE file. Copyright of `sample/` follows the original dataset terms

## Known issues

- 16 pytest cases out of sync with current signatures and assertions
- Active learning and benign-sample management exist as APIs only; the frontend lacks the corresponding panel containers
- The About page still claims data is stored in local JSON; it now uses SQLite. The quoted 93% recall and 0.3 s figures are historical and not reproduced here
- Risk-scoring comments in `fraud_detector.py` still describe the old 40/35/25 weights; the code uses 30/25/0 plus sender risk
- The L3 call does not pass `user_id`, so RAG retrieval always uses tenant 0
- The offline fallback path ignores sender risk
- `start_server.bat` hardcodes the project path and an intranet IP, and does not start the reporting platform

## License

No license is declared for the code. The `sample/` dataset remains the property of the CCL2023 organisers and is limited to research use.