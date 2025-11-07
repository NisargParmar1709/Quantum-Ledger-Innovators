# Finvela Invoice Intelligence Platform

## Overview
Finvela is a Flask-based platform that automates invoice ingestion, extraction, and risk assessment for finance teams. The application combines local multimodal models, compliance checks, benchmarking, and conversational copilots to surface anomalies across uploaded invoices. It also provides organization management, billing workflows, and optional filesystem or email ingestion so teams can operate end-to-end without leaving the dashboard.

## Core Capabilities
- Invoice upload via UI, watched folders, or ingestion tasks with background parsing and structured persistence.
- Local multimodal extraction powered by Hugging Face vision and text models with configurable accuracy, retry, and rate-limit handling.
- Compliance modules for GST validation, HSN rate checks, arithmetic verification, and duplicate detection with audit logging.
- Risk scoring engine that benchmarks market prices, aggregates contributor weights, and records explainable summaries per invoice.
- Conversational copilots (web and WhatsApp) that answer invoice questions, summarize anomalies, and continue chat sessions using retained history.
- Organization administration, membership approvals, Razorpay-based seat upgrades, and billing audit trails.
- Web UI built with Flask templates, vanilla ES modules, and localization support (English and Hindi) via Flask-Babel.

## Repository Layout
| Path | Description |
| --- | --- |
| `app.py`, `wsgi.py` | Entrypoints for development (`python app.py`) and WSGI servers. |
| `config.py` | Environment-driven configuration defaults for Flask, Celery, AI models, risk weights, billing, and integrations. |
| `expenseai_ext/` | Application factory, logging, auth, security, caching, middleware, and i18n setup. |
| `expenseai_ai/` | Local Finvela client, chat helpers, parser service, embeddings, and schema normalisation. |
| `expenseai_ingest/` | Folder/email ingestion settings, Celery tasks, and watchdog-based directory watcher. |
| `expenseai_invoices/` | Invoice upload routes, forms, and supporting logic. |
| `expenseai_compliance/` | GST provider integration, arithmetic checks, compliance admin views. |
| `expenseai_risk/` | Risk orchestration pipeline, contributor engine, and composite scoring. |
| `expenseai_benchmark/` | Price benchmarking models, admin views, and services for market comparisons. |
| `expenseai_auth/` | Authentication routes, OTP service, registration flows, and billing helpers. |
| `expenseai_chat/` | Chat session models, views, and SSE endpoints for AI copilots. |
| `expenseai_web/` | Public and authenticated pages, templates, static JS/CSS assets, and forms. |
| `expenseai_cli/manage.py` | `flask manage` commands for migrations, admin bootstrap, parsing, and risk runs. |
| `expenseai_models/` | SQLAlchemy models for invoices, organizations, risk, chat, benchmarking, and audit logs. |
| `translations/` | Flask-Babel locale files (English default, Hindi sample). |

## Technology Stack
- Python 3.11+ with Flask, Flask-Login, Flask-WTF, Flask-Babel, Flask-Limiter, and Flask-Migrate.
- SQLAlchemy ORM with Alembic migrations (SQLite default, any SQLAlchemy URI supported).
- Celery for asynchronous parsing, ingestion, and notification jobs (Redis broker/result backend by default).
- Torch, Transformers, and Sentence-Transformers for local multimodal inference and embeddings.
- Watchdog for filesystem ingestion, Razorpay SDK for payments, Twilio for WhatsApp notifications, and Flask-Talisman for security headers.
- Vanilla ES modules, Stimulus-style controllers, and SCSS-like tokenised CSS for the front-end dashboard.

## Prerequisites
- Python ≥ 3.11.
- Redis (for Celery broker and result backend).
- A SQL database URI; SQLite is enabled automatically for local work but Postgres/MySQL are recommended for production.
- Hugging Face model access (downloads occur at runtime) and enough disk/GPU/CPU resources to host `llava-phi-3` and `Phi-3` models. GPU acceleration is optional but speeds up inference considerably.
- Optional: IMAP inbox for email ingestion, Razorpay keys for billing, Twilio/WhatsApp credentials for messaging.

## Initial Setup
1. **Clone and create an environment**
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
2. **Create an `.env` file** (values here are illustrative; replace secrets immediately):
   ```env
   FLASK_ENV=development
   SECRET_KEY=change-me
   DATABASE_URL=sqlite:///instance/finvela.db
   REDIS_URL=redis://localhost:6379/0
   CELERY_BROKER_URL=redis://localhost:6379/0
   CELERY_RESULT_BACKEND=redis://localhost:6379/0
   FINVELA_MODEL=llava-hf/llava-phi-3-mini-v1.1
   AI_TEXT_MODEL=microsoft/Phi-3-mini-128k-instruct
   AI_DEVICE=cpu
   HUGGINGFACE_HUB_TOKEN=<hf_token>
   AUTO_PARSE_ON_UPLOAD=true
   ALLOW_SELF_REGISTRATION=true
   RAZORPAY_KEY_ID=<your-key>
   RAZORPAY_KEY_SECRET=<your-secret>
   TWILIO_ACCOUNT_SID=<sid>
   TWILIO_AUTH_TOKEN=<token>
   MAIL_SERVER=smtp.example.com
   MAIL_USERNAME=<smtp-user>
   MAIL_PASSWORD=<smtp-pass>
   ```
   Additional toggles such as `INGEST_WATCH_PATHS`, `GST_PROVIDER`, or `BABEL_SUPPORTED_LOCALES` can be set as needed. Never ship the sample secrets from `config.py`.
3. **Authenticate with Hugging Face** (required for gated models such as `llava-phi-3`):
   ```powershell
   py -m huggingface_hub login
   ```
   Accept the [model license](https://huggingface.co/llava-hf/llava-phi-3-mini-v1.1) in your browser if prompted, then paste the generated token. For non-interactive environments, either add `HUGGINGFACE_HUB_TOKEN=<hf_token>` to your `.env` (recommended) or set a persistent Windows environment variable, e.g.:
   ```powershell
   setx HUGGINGFACE_HUB_TOKEN "<hf_token>"
   ```
4. **Initialise the database**
   ```powershell
   flask --app app db upgrade
   flask --app app manage init-db
   ```
5. **Seed an administrator**
   ```powershell
   flask --app app manage create-admin
   ```

## Running Locally
### Web Application
```powershell
flask --app app run
```
The development server serves `/` (dashboard), `/auth/*`, `/invoices/*`, `/organization/chat`, admin panels, and static assets. Running the app also starts the background parser thread and folder watcher (if enabled).

### Celery Worker
Start Celery to execute parsing, ingestion, and email tasks:
```powershell
celery -A expenseai.celery_app:celery worker --loglevel=info
```
Set `CELERY_TASK_ALWAYS_EAGER=true` in `.env` if you prefer synchronous execution during prototyping.

### Optional Watcher & Email Ingestion
- Configure `INGEST_WATCH_PATHS` with one or more absolute paths (separated by `:`). The watcher runs automatically when the Flask app boots and enqueues files through Celery.
- Configure `INGEST_EMAIL_*` settings and run the relevant Celery beat/scheduled task (see `expenseai_ingest/emailer.py`) if email ingestion is required.

## CLI Utilities
All project-specific commands live under `flask manage`:
- `flask --app app manage list-users`
- `flask --app app manage parse-invoice --id <invoice_id>`
- `flask --app app manage risk-run --id <invoice_id>`
- `flask --app app manage backfill-history --days 365`

These commands reuse the application factory so environment variables and database connections remain consistent.

## Background Services
- **Parser Service**: `expenseai_ai.parser_service` runs inside the web process or Celery worker, uploads documents to local models, normalises output, and writes `ExtractedField` and `LineItem` records.
- **Risk Orchestrator**: `expenseai_risk.orchestrator` benchmarks against historical price data, computes contributor weights, and stores aggregated risk scores.
- **Ingestion Watcher**: `expenseai_ingest.watcher` monitors shared folders, validates MIME types, and enqueues parsing jobs via Celery.
- **Chat Services**: `expenseai_chat.views` expose SSE endpoints and REST APIs that call `expenseai_ai.chat_service` for invoice Q&A and WhatsApp-friendly responses.

## Front-End Notes
- Templates live in `expenseai_web/templates` and cover dashboards, admin flows, authentication, emails, and vendor views.
- JavaScript modules in `expenseai_web/static/js` manage invoice detail interactions, SSE streams, AI chat session handling, OTP resend UX, Razorpay checkout, and contextual chat.
- CSS tokens and themes under `expenseai_web/static/css` define color palettes, layout primitives, and animations.
- Localization strings are maintained with Flask-Babel; compile updates via `pybabel compile -d translations` after editing `.po` files.

## Production Deployment
- Use `wsgi.py` with Gunicorn, Waitress, or another WSGI/ASGI server.
- Set `FLASK_ENV=production`, `SESSION_COOKIE_SECURE=true`, rotate all secrets, and supply a production database/Redis instance.
- Front proxies should terminate TLS and forward appropriate headers; Flask-Talisman enforces CSP and security headers that can be customized through config.
- Run at least one Celery worker alongside the web dyno; consider a dedicated beat process if you schedule ingestion or compliance jobs.
- Ensure the Hugging Face models are pre-downloaded and cached on the deployment target to avoid cold-start delays.

## Testing & Quality
The repository does not yet include automated tests. Add unit tests around parsing, compliance checks, and risk orchestration using pytest or Flask testing utilities. For integration tests, seed sample invoices and simulate uploads via the Flask test client. Static type hints target Python 3.11; running `mypy` and `ruff` (or `flake8`) is recommended before deploying.

## Troubleshooting
- **Model loading errors**: Confirm GPU/CPU resources and that `transformers`, `sentence-transformers`, and required models are installed. Set `AI_DEVICE=cpu` for CPU-only hosts.
- **401 from Hugging Face downloads**: Ensure the environment has `HUGGINGFACE_HUB_TOKEN` configured (or run `py -m huggingface_hub login`) and that your Hugging Face account has accepted the gated model's license. Tokens set in `.env` are picked up automatically by the Flask config.
- **Celery tasks not executing**: Verify Redis connectivity, broker URL, and that `celery worker` is running. Use `CELERY_TASK_ALWAYS_EAGER=true` for quick debugging.
- **Invoice parsing stuck in QUEUED**: The background parser thread may be disabled (`APP_DISABLE_BG_PARSER=true`). Trigger `flask --app app manage parse-invoice --id ...` to inspect inline results.
- **Billing checkout failures**: Double-check Razorpay keys and webhook secret. The UI exposes detailed error flashes via `OrganizationBillingService` exceptions.
- **Localization missing**: Ensure `BABEL_SUPPORTED_LOCALES` includes the desired language and that compiled `.mo` files exist under `translations/<locale>/LC_MESSAGES`.

## Security Checklist
- Replace every default credential in `config.py` using environment variables before exposing the app publicly.
- Configure HTTPS termination and set `SECURE_COOKIES=true` so cookies are marked secure.
- Review `CONTENT_SECURITY_POLICY` entries if serving additional static assets or third-party scripts.
- Rotate AI, email, Twilio, and Razorpay credentials regularly; audit `expenseai_ext/logging.py` redaction settings for sensitive fields.