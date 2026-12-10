================================================================================
FraudGuard - AI Anti-Fraud SMS Interception System
Project Documentation
================================================================================
Last updated: 2026-11-23
Environment: Windows 10/11 + Python 3.12 + MySQL 8 (accounts) + Ollama (optional)

--------------------------------------------------------------------------------
1. Overview
--------------------------------------------------------------------------------
FraudGuard is a locally deployed SMS anti-fraud system. Each incoming message is
checked on-device by a three-layer pipeline (rules, small model, local LLM), which
returns a risk score and a fraud type, intercepts fraudulent messages, and reports
them to a local mock reporting platform by default. Inference, retrieval and the
system-of-record storage stay on the local machine. High-risk email alerts are an
explicit exception: the SMS text and verdict are sent through an external SMTP relay.
If Ollama is unavailable the system degrades gracefully to local rules and classifiers
without the LLM adjudication layer.

Components:
  app.py                Web application (FastAPI): backend routes + embedded frontend
  sms_agent.py          LangGraph state machine: detect -> intercept / report / pass
  mock_report_server.py Mock reporting platform (:8000) for the report/audit loop

Stack: FastAPI, LangGraph, vanilla HTML/JS with local Chart.js, Ollama (qwen2.5:7b),
       scikit-learn TF-IDF + Logistic Regression, Chinese BERT (PyTorch/Transformers),
       SQLite (WAL) for business data, MySQL for accounts.

--------------------------------------------------------------------------------
2. Quick Start
--------------------------------------------------------------------------------
1) Environment and dependencies
     cd D:\capstone\Project
     py -3.12 -m venv venv
     .\venv\Scripts\Activate.ps1
     pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121   # GPU only
     pip install -r requirements-dev.txt

2) MySQL (accounts database, optional)
     Set the environment variables MYSQL_HOST / MYSQL_PORT / MYSQL_USER /
     MYSQL_PASSWORD / MYSQL_DATABASE (default database: fraud_system). The database
     and tables are created on first connection. Without MySQL, detection still works;
     only registration and login are unavailable.

3) Local models (recommended)
     ollama serve
     ollama pull qwen2.5:7b
     ollama pull nomic-embed-text        # for RAG; falls back to qwen2.5 if missing

4) Run (two terminals)
     venv\Scripts\python.exe mock_report_server.py    # 127.0.0.1:8000
     venv\Scripts\python.exe app.py                   # 0.0.0.0:8080, opens a browser
     (start_server.bat starts app.py only, not the reporting platform)

5) First run
     POST /api/normal_sms/init_default to load 20 normal samples; the evaluation
     endpoint needs existing samples to compute metrics.

--------------------------------------------------------------------------------
3. Project Layout
--------------------------------------------------------------------------------
  app.py                     Main application (~2500 lines, frontend included)
  auth.py                    MySQL auth: bcrypt + JWT + login rate limiting
  database.py                SQLite layer (reports, logs, types, labels, samples)
  fraud_detector.py          Three-layer engine, robust normalization, risk scoring
  ml_classifier.py           ML layer: BERT -> TF-IDF+LR -> escalate to LLM
  rag_engine.py              RAG retrieval (Ollama embeddings, cosine, disk cache)
  sms_agent.py / sms_parser.py / email_notifier.py / mock_report_server.py
  train_bert_v2.py           Binary BERT retraining script
  train_fraud_type_v2.py     Four-class type model retraining script
  models\                    bert-sms-fraud-v2\ (391 MB), fraud_type_clf_v2.joblib,
                             sms_lr.joblib
  sample\                    CCL2023 SMS dataset (5 CSV files)
  static\chart.min.js        Local Chart.js
  tests\                     pytest suite
  fraud_system.db            SQLite main database (plus .db-wal / .db-shm)
  rag_embeddings_cache.json  RAG embedding cache (safe to delete, slow to rebuild)

Note: the database uses WAL mode. When backing it up, copy .db-wal and .db-shm as
well, or checkpoint after stopping the service.

--------------------------------------------------------------------------------
4. Detection Pipeline
--------------------------------------------------------------------------------
Flow: /api/detect -> sms_agent.process_sms -> fraud_detector.detect_fraud
        -> preprocessing (full-width/homoglyph/de-obfuscation normalization and
           sender risk profiling)
        -> L1 rule engine -> L2 ML classifier -> L3 local LLM (with RAG)
        -> fraud: intercept node -> report to :8000; normal: pass node
Returns: is_fraud / fraud_type / risk_score / risk_level / detect_layer / logs

L1 rules: 10 keyword categories (impersonating police, prize scam, brushing job,
          fake customer service, loan, investment, phishing link, fake acquaintance,
          medical insurance, points redemption) plus 10 regex rules. A message is
          flagged directly only if the weighted score is at least 10 (or 8 when no
          normal keyword matches) and at least 2 rules match; otherwise it escalates.

L2 ML:    P(fraud) >= 0.95 -> fraud; <= 0.05 -> normal; otherwise escalate to L3.
          L2 and L3 are fused with OR: ML leaning fraud, or LLM confidence >= 0.75,
          yields a fraud verdict.

L3 LLM:  qwen2.5:7b, temperature 0, JSON-only output (is_fraud / fraud_type /
         reason / risk_level / confidence). RAG injects the top 3 similar historical
         reports into the prompt. Keyword fallback if parsing or the call fails.

Offline: when Ollama is unreachable, rule-only detection is used and detect_layer
         is marked as rule_engine (offline).

Risk score (0-100): keyword strength (<=30) + semantic confidence (<=25) +
                    historical match (0, currently disabled) + sender risk (-5 to +18).
                    >= 67 high, >= 34 medium, < 34 low.

--------------------------------------------------------------------------------
5. Main Endpoints
--------------------------------------------------------------------------------
Main application (:8080)
  POST  /api/detect | /api/batch_detect | /api/parse_sms_file
  POST  /api/register | /api/login      GET /api/auth/check | /api/mysql/status
  GET   /api/reports | /api/export/excel | /api/logs | /api/dashboard/stats
  GET/POST/DELETE  /api/fraud_types
  POST  /api/evaluate                   # full / rule_only / llm_only /
                                        # no_rag / no_robust / no_historical
  GET   /api/pending_labels             POST /api/pending_labels/{id}/label
  GET/POST/DELETE  /api/normal_sms      POST /api/normal_sms/init_default
  GET   /api/status

Reporting platform (:8000, tenant identified by the X-User-ID header)
  POST /api/report | /api/batch_report  GET/DELETE /api/reports
  GET  /api/export/excel | /api/logs | /api/stats/distribution | /api/stats/trends

--------------------------------------------------------------------------------
6. Configuration
--------------------------------------------------------------------------------
  MySQL      MYSQL_HOST / MYSQL_PORT / MYSQL_USER / MYSQL_PASSWORD / MYSQL_DATABASE
             JWT_SECRET, JWT_EXPIRE_HOURS=24, MAX_LOGIN_ATTEMPTS=5,
             LOCKOUT_MINUTES=15 (defaults are hardcoded; change before deployment)
  Ollama     OLLAMA_URL=http://localhost:11434, model qwen2.5:7b, embedding
             nomic-embed-text
  Email      email_notifier.py hardcodes smtp.qq.com:465 and an SMTP password
             (replace with your own before any demo)
  Ports      8080 main app / 8000 reporting platform / 11434 Ollama / 3306 MySQL

--------------------------------------------------------------------------------
7. Data and Models
--------------------------------------------------------------------------------
SQLite (multi-tenant isolation by user_id; anonymous requests use user_id=0):
  report_records  operation_logs  custom_fraud_types  pending_labels  normal_sms
MySQL:
  users (bcrypt hashes, avatar, last login)  login_logs
sample\ (CCL2023; research use only, non-commercial; citation in sample/README.md):
  label00 normal ~7.8k, label01 police impersonation / 02 loan / 03 fake customer
  service / 04 fake acquaintance ~1k each
models\:
  bert-sms-fraud-v2\ (BERT weights, preferred), fraud_type_clf_v2.joblib
  (four-class type model), sms_lr.joblib (TF-IDF+LR fallback)

--------------------------------------------------------------------------------
8. Training and Tests
--------------------------------------------------------------------------------
  Retrain binary model:   venv\Scripts\python.exe train_bert_v2.py
  Retrain type model:     venv\Scripts\python.exe train_fraud_type_v2.py
  (Both use a 60/20/20 stratified split with seed 42 and write to models\ and
  reports\.)

  Unit tests:             venv\Scripts\python.exe -m pytest tests -q
  Current status: 63 of 79 tests pass, 16 fail (tests not yet updated to the current
  function signatures; not runtime crashes).

  Evaluation: POST /api/evaluate uses the current user's report records and normal
              samples. A new environment must seed samples first, otherwise the
              endpoint returns "No samples in database".

--------------------------------------------------------------------------------
9. Security Notes (read before delivery or demo)
--------------------------------------------------------------------------------
1) auth.py (MySQL password, JWT_SECRET) and email_notifier.py (SMTP password) contain
   hardcoded credentials. Move them to environment variables and rotate the exposed
   values before sharing or submitting.
2) fraud_system.db stores SMS text and report records in plaintext. Clear real data
   before demos, screenshots, or submission.
3) app.py binds to 0.0.0.0:8080. Before any public deployment, bind to loopback,
   add a reverse proxy and HTTPS.
4) sample\ data is for research use only and non-commercial. The project currently
   has no LICENSE file.

--------------------------------------------------------------------------------
10. Known Issues
--------------------------------------------------------------------------------
  - 16 tests fail in tests\: signatures and assertions are out of sync (see section 8).
  - Active learning and normal-sample management exist only as APIs; the frontend
    lacks the corresponding panel containers.
  - The About page still says data is stored in local JSON; it now uses SQLite.
    The quoted 93% recall / 0.3 s figures are historical, not reproduced here.
  - Risk scoring comments still describe the old 40/35/25 weights; the code uses
    30/25/0 plus sender risk.
  - L3 does not pass user_id, so RAG retrieval uses the shared tenant 0.
  - Offline fallback ignores sender risk.
  - SENDER_RISK["port"]=6 conflicts with the function returning 2 for 106 numbers;
    the function value is authoritative.
  - start_server.bat starts only the main app and hardcodes the project path and an
    intranet IP.
  - No requirements.txt (dependencies are in requirements-dev.txt) and no LICENSE.

--------------------------------------------------------------------------------
11. Changelog
--------------------------------------------------------------------------------
2026-11-06  Initial version based on a full code walkthrough.
2026-11-23  Condensed to installation, architecture, endpoints, configuration,
            and security essentials. English version added.
================================================================================
