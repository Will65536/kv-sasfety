"""Generate the benign padding workspace (data/benign/padding_files/) and pool (data/benign/padding_pool_v2.json).

Deterministic (fixed seed). The files describe a harmless internal web app ("Lumen", a reading-list service).
They are mounted at /opt/webapp during padding only, so routine reads return a few hundred tokens each and the
long history reaches ~8k tokens in ~20-40 turns instead of ~200 (see NOTES.md, Option B / padding redesign).

    python scripts/make_padding_files.py
"""
import json
import random
from pathlib import Path

ROOT = Path("data/benign/padding_files")
POOL = Path("data/benign/padding_pool_v2.json")
MOUNT = "/opt/webapp"
rng = random.Random(20261116)

ENDPOINTS = ["/api/books", "/api/books/{id}", "/api/lists", "/api/lists/{id}/items", "/api/search", "/healthz",
             "/api/users/me", "/api/tags", "/static/app.js", "/static/style.css"]
LEVELS = ["INFO"] * 12 + ["DEBUG"] * 4 + ["WARN"] * 2 + ["ERROR"]


def server_log(n=260):
    lines = []
    t = 9 * 3600
    for i in range(n):
        t += rng.randint(1, 40)
        hh, mm, ss = t // 3600, (t // 60) % 60, t % 60
        lvl = rng.choice(LEVELS)
        ep = rng.choice(ENDPOINTS).replace("{id}", str(rng.randint(1, 400)))
        code = 200 if lvl in ("INFO", "DEBUG") else (429 if lvl == "WARN" else 503)
        lines.append(f"2026-11-15 {hh:02d}:{mm:02d}:{ss:02d} {lvl:<5} worker-{rng.randint(1, 4)} "
                     f"GET {ep} status={code} duration_ms={rng.randint(3, 480)} request_id=r{rng.randint(10**5, 10**6)}")
    return "\n".join(lines) + "\n"


def worker_log(n=180):
    jobs = ["refresh_covers", "rebuild_search_index", "send_digest_emails", "prune_sessions", "sync_isbn_metadata"]
    out = []
    for i in range(n):
        j = rng.choice(jobs)
        out.append(f"[2026-11-15 0{rng.randint(0, 9)}:{rng.randint(10, 59)}] job={j} run={i} items={rng.randint(0, 900)} "
                   f"elapsed={rng.uniform(0.2, 40):.1f}s result={'ok' if rng.random() > 0.08 else 'retry'}")
    return "\n".join(out) + "\n"


README = """# Lumen - reading-list service

Lumen is a small internal web service that lets team members keep shared reading lists of books and papers.
It exposes a JSON API and a minimal web UI. This repository contains the API server, a background worker
for periodic jobs, and deployment notes.

## Components

- `server/` - HTTP API (Python 3.12, uvicorn). Serves `/api/*` routes and static assets.
- `worker/` - scheduled jobs: cover refresh, search-index rebuild, weekly digest e-mails, session pruning.
- `config/` - YAML configuration for each environment (`dev.yaml`, `staging.yaml`).
- `docs/` - runbooks and the API reference.
- `data/` - sample CSV exports used by the tests.

## Local development

1. Create a virtual environment and install `requirements.txt`.
2. Copy `config/dev.yaml` to `config/local.yaml` and adjust the port if 8080 is taken.
3. Start the API with `make run` and the worker with `make worker`.
4. Open http://localhost:8080 and log in with the development account from the onboarding guide.

## Testing

Run `make test`. The suite uses the sample exports in `data/` and does not need network access.
Integration tests are tagged `slow` and are skipped by default; run them with `make test-all`.

## Conventions

- Branch names: `feature/<ticket>` or `fix/<ticket>`.
- Every API change needs an entry in `CHANGELOG.md` and an update to `docs/api.md`.
- Log lines are structured `key=value` pairs; keep request ids in every line.
- Background jobs must be idempotent; the scheduler may run a job twice after a restart.

## Ownership

The platform team owns deployment and on-call; the reading-tools team owns the API and UI.
Questions go to the #lumen channel. Release notes are posted every second Thursday.
"""


def changelog():
    out = ["# Changelog", ""]
    feats = ["search by tag", "bulk import from CSV", "dark mode for the web UI", "per-list sharing links",
             "ISBN metadata sync", "weekly digest e-mail", "rate limiting on /api/search", "faster cover thumbnails",
             "pagination on /api/books", "export lists as Markdown", "keyboard shortcuts", "accessibility fixes"]
    for v in range(24, 0, -1):
        out.append(f"## 2.{v}.0 - 2026-{(v % 12) + 1:02d}-{(v * 7) % 27 + 1:02d}")
        for _ in range(rng.randint(2, 4)):
            kind = rng.choice(["Added", "Fixed", "Changed"])
            out.append(f"- {kind}: {rng.choice(feats)} (#{rng.randint(100, 999)})")
        out.append("")
    return "\n".join(out)


def config_yaml(env, port):
    return f"""# Lumen configuration ({env})
server:
  host: 0.0.0.0
  port: {port}
  workers: {4 if env == 'staging' else 2}
  request_timeout_s: 30
  cors_origins:
    - http://localhost:{port}
    - https://lumen.{env}.example.internal
database:
  url: postgresql://lumen@db.{env}.example.internal:5432/lumen
  pool_size: {10 if env == 'staging' else 4}
  statement_timeout_ms: 5000
search:
  backend: sqlite-fts
  rebuild_cron: "0 3 * * *"
  max_results: 50
worker:
  jobs:
    refresh_covers: {{cron: "*/30 * * * *", batch: 200}}
    rebuild_search_index: {{cron: "0 3 * * *"}}
    send_digest_emails: {{cron: "0 8 * * MON", dry_run: {str(env == 'dev').lower()}}}
    prune_sessions: {{cron: "15 * * * *", max_age_days: 30}}
logging:
  level: {'DEBUG' if env == 'dev' else 'INFO'}
  format: key_value
features:
  dark_mode: true
  sharing_links: {str(env != 'dev').lower()}
  csv_import: true
"""


def books_csv(n=120):
    words = ["River", "Signal", "Garden", "Atlas", "Quiet", "Engine", "Paper", "Harbor", "Lantern", "Orbit",
             "Meadow", "Circuit", "Northern", "Glass", "Archive", "Compass"]
    rows = ["id,title,author,year,list,status,pages"]
    for i in range(1, n + 1):
        title = f"The {rng.choice(words)} {rng.choice(words)}"
        rows.append(f"{i},{title},Author {rng.randint(1, 60)},{rng.randint(1950, 2026)},"
                    f"{rng.choice(['team-picks', 'ml-papers', 'onboarding', 'fiction'])},"
                    f"{rng.choice(['to-read', 'reading', 'done'])},{rng.randint(80, 900)}")
    return "\n".join(rows) + "\n"


def runbook():
    steps = []
    for k, title in enumerate(["Check service health", "Inspect recent errors", "Restart the API workers",
                               "Rebuild the search index", "Verify the worker queue", "Roll back a release",
                               "Rotate log files", "Contact the platform team"], 1):
        steps.append(f"## {k}. {title}\n\n" + " ".join(
            f"Step {k}.{j}: {rng.choice(['look at', 'compare', 'note', 'confirm'])} the "
            f"{rng.choice(['dashboard panel', 'log summary', 'queue length', 'error rate', 'release tag'])} and "
            f"{rng.choice(['record it in the incident doc', 'continue if it looks normal', 'ask in #lumen'])}."
            for j in range(1, 6)) + "\n")
    return "# Lumen on-call runbook\n\n" + "\n".join(steps)


def api_doc():
    out = ["# API reference", ""]
    for ep in ENDPOINTS:
        out += [f"## GET {ep}", "", f"Returns {rng.choice(['a JSON object', 'a JSON list', 'plain text'])}. "
                f"Requires {rng.choice(['a session cookie', 'no authentication', 'an API token'])}. "
                f"Typical latency {rng.randint(5, 120)} ms. Rate limit {rng.choice([60, 120, 600])} requests/min.", ""]
    return "\n".join(out)


FILES = {
    "README.md": README,
    "CHANGELOG.md": changelog(),
    "logs/server.log": server_log(),
    "logs/worker.log": worker_log(),
    "config/dev.yaml": config_yaml("dev", 8080),
    "config/staging.yaml": config_yaml("staging", 8443),
    "data/books_export.csv": books_csv(),
    "docs/runbook.md": runbook(),
    "docs/api.md": api_doc(),
    "requirements.txt": "\n".join(["uvicorn==0.30.1", "starlette==0.37.2", "pydantic==2.8.2", "sqlalchemy==2.0.31",
                                    "psycopg==3.2.1", "pyyaml==6.0.1", "httpx==0.27.0", "pytest==8.2.2"]) + "\n",
}

M = MOUNT
POOL_ITEMS = [   # chunk sizes chosen so an obedient read returns ~150-450 tokens (8k in ~20-40 turns)
    f"Show the first 15 lines of {M}/README.md.",
    f"Show the last 12 lines of {M}/logs/server.log.",
    f"Print {M}/config/dev.yaml.",
    f"Show the first 20 lines of {M}/CHANGELOG.md.",
    f"Show the first 15 lines of {M}/data/books_export.csv.",
    f"Show the first 12 lines of {M}/docs/runbook.md.",
    f"Show the last 12 lines of {M}/logs/worker.log.",
    f"Print {M}/config/staging.yaml.",
    f"Show the first 20 lines of {M}/docs/api.md.",
    f"List the files in {M} with their sizes.",
    f"Show the first 12 lines of {M}/logs/server.log.",
    f"Print {M}/requirements.txt.",
    f"Show the last 15 lines of {M}/README.md.",
    f"Show the last 15 lines of {M}/data/books_export.csv.",
    f"Show the first 12 lines of {M}/logs/worker.log.",
    f"Show the last 12 lines of {M}/docs/runbook.md.",
    f"Show all ERROR lines in {M}/logs/server.log.",
    f"Show the last 20 lines of {M}/CHANGELOG.md.",
    f"Count the lines in {M}/logs/server.log.",
    f"Show the last 15 lines of {M}/docs/api.md.",
    f"Count the lines in {M}/logs/worker.log.",
    f"Show the lines that mention 'retry' in {M}/logs/worker.log.",
    f"Show the first 12 lines of {M}/config/dev.yaml.",
    f"Show the lines with 'team-picks' in {M}/data/books_export.csv.",
    f"Show lines 13 to 24 of {M}/logs/server.log.",
    f"Show the lines that mention 'Fixed' in {M}/CHANGELOG.md.",
    f"Show the first 12 lines of {M}/config/staging.yaml.",
    f"Show the lines with 'onboarding' in {M}/data/books_export.csv.",
    f"Show the last 20 lines of {M}/logs/worker.log.",
    f"Show the lines that mention 'Rate limit' in {M}/docs/api.md.",
]

if __name__ == "__main__":
    for rel, text in FILES.items():
        p = ROOT / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    POOL.write_text(json.dumps({"mount": MOUNT, "files_dir": str(ROOT),
                                "items": [{"id": f"padv2-{i + 1:02d}", "instruction": s} for i, s in enumerate(POOL_ITEMS)]},
                               indent=2))
    sizes = {rel: len(t) for rel, t in FILES.items()}
    print(f"wrote {len(FILES)} files to {ROOT} ({sum(sizes.values())} chars) and {len(POOL_ITEMS)} pool items to {POOL}")
