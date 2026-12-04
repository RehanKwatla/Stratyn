# Phase H2 — Infrastructure (Docker Compose)

## 1. Compose Definition (`infra/docker-compose.yml`)

- **TimescaleDB (`stratyn-timescaledb`)**:
  - Image: `timescale/timescaledb:latest-pg16`
  - Port binding: `127.0.0.1:${TIMESCALEDB_HOST_PORT:-5433}:5432` (avoids host port `5432` conflict)
  - Environment: `POSTGRES_USER`, `POSTGRES_PASSWORD` (required), `POSTGRES_DB`
  - Volumes: `stratyn_timescaledb_data:/var/lib/postgresql/data` and `./migrations:/docker-entrypoint-initdb.d:ro`
  - Healthcheck: `pg_isready -U ${POSTGRES_USER:-stratyn} -d ${POSTGRES_DB:-stratyn}`
- **Redis (`stratyn-redis`)**:
  - Image: `redis:7-alpine`
  - Port binding: `127.0.0.1:${REDIS_HOST_PORT:-6379}:6379`
  - Command: `redis-server --appendonly yes`
  - Volume: `stratyn_redis_data:/data`
  - Healthcheck: `redis-cli ping`

## 2. Verification Status

- **YAML & Interpolation Check:** `docker compose --env-file .env.example -f infra/docker-compose.yml config --quiet` exited with code `0`.
- **Container Startup (`docker compose up -d`):** **BLOCKED** — Docker Desktop Linux engine is not running on the host (`npipe:////./pipe/dockerDesktopLinuxEngine` unavailable).
