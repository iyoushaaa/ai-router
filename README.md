# AI Router

[https://github.com/iyoushaaa/ai-router/actions/workflows/ci.yml/badge.svg]


A zero-dependency Python 3 multi-model AI router supporting registry loading (`models.json`), task decomposition, model matching by specialty tags, automatic 429/rate-limit fallback execution, response caching (SQLite), and an offline `--demo` mode.

## Setup

1. Ensure Python 3.8+ is installed.
2. (Optional) Set up environment variables or a `.env` file for API keys (e.g., `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`).
3. Customize model definitions in `models.json` if needed.

## Usage

Run the AI router by providing a high-level goal:
```bash
python3 router.py --goal "Build a microservice with authentication and rate limiting"
```

### Flags & Options

- `--goal`: High-level goal for the AI router (required unless `--demo` or `--health-check` is used).
- `--health-check`: Check health status of all models in the registry (prints status table with latencies).
- `--models`: Path to the models registry JSON file (default: `models.json`).
- `--output`: Path to save the final markdown execution report.
- `--demo`: Run in offline demo mode without requiring real API keys.
- `--verbose`: Enable verbose debug logging.
- `--no-cache`: Bypass the SQLite response cache (`cache.db`).

### Health Check Example

```bash
python3 router.py --health-check --demo
```

## Testing

Run tests with `pytest`:
```bash
pytest
```

## How It Works

`--goal` → Planner splits into subtasks → Specialty routing (Gemini / Groq / OpenRouter) → Auto-fallback on rate limits or empty responses → Context chaining → SHA-256 SQLite cache → Report + stats
