# Lumen - reading-list service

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
