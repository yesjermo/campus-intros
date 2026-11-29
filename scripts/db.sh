#!/usr/bin/env bash
# Local PostgreSQL for the prototype (port 5433, data in var/pgdata). Usage: scripts/db.sh start|stop|init
set -euo pipefail
PG=${PG_BIN:-/opt/homebrew/opt/postgresql@16/bin}
cd "$(dirname "$0")/.."
export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8
case "${1:-start}" in
  init)  "$PG/initdb" -D var/pgdata -U postgres --auth=trust -E UTF8 --locale=en_US.UTF-8
         "$PG/pg_ctl" -D var/pgdata -o "-p 5433 -k /tmp" -l var/postgres.log start
         sleep 2; "$PG/createdb" -h localhost -p 5433 -U postgres campus_intros ;;
  start) "$PG/pg_ctl" -D var/pgdata -o "-p 5433 -k /tmp" -l var/postgres.log start ;;
  stop)  "$PG/pg_ctl" -D var/pgdata stop ;;
esac
