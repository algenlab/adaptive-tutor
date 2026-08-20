# Windows runbook and project isolation

## Recommended isolation: Docker Desktop with WSL 2

For AdaptiveTutor, Docker Desktop is the preferred Windows isolation layer because OpenTutor already provides `docker-compose.yml`. It isolates the API, web app, Redis, SQLite volume, uploads, and optional code-sandbox container from the rest of Windows.

After installing Docker Desktop with its WSL 2 backend, use the repository root:

```powershell
Copy-Item .env.example .env
docker compose up -d --build
```

Open `http://localhost:3001`. Keep `AUTH_ENABLED=false` only for this local, single-user environment; never expose that configuration to a network.

## Current local-development fallback

This machine currently uses the host-local fallback because Docker is not installed:

- API: Python 3.12 virtual environment at `apps/api/.venv312`.
- Web: `apps/web/node_modules`.
- Runtime data: `.data/`, ignored by Git.
- Code sandbox: `process` mode is selected in the local `.env` because there is no Docker runtime.

The fallback is suitable for Phase 0 inspection and development, but Docker Desktop should be installed before reproducible demos or later agent-skill/code-execution work.

## LLM setup

The committed `.env.example` defaults to Ollama. Keep any cloud credential only in the ignored local `.env` or process environment. Choose one provider:

```dotenv
# Local Ollama
LLM_PROVIDER=ollama
LLM_MODEL=llama3.2:3b
OLLAMA_BASE_URL=http://localhost:11434
```

```dotenv
# DeepSeek cloud API
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-v4-flash
LLM_REQUIRED=true
DEEPSEEK_API_KEY=your_key_here
```

Never commit `.env` or paste its key into source, traces, screenshots, or chat. For stable concurrent or long-lived sessions, use the Docker setup with PostgreSQL rather than the local SQLite fallback.

## Shutdown

For Docker, use `docker compose down` from the repository root. For the host-local fallback, stop the two terminal processes with `Ctrl+C`; the `.data/` directory preserves the baseline database and uploaded fixtures.
