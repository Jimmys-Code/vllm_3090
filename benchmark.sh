#!/usr/bin/env bash
# Wrapper — runs the Python benchmark
exec python3 "$(dirname "$0")/bench.py" "$@"
