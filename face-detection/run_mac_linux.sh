#!/usr/bin/env bash
set -e
script_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
exec "${PYTHON:-python3}" "$script_dir/app.py" "$@"
