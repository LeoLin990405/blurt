#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec python3 "${HOME}/.agents/skills/verification-first/scripts/vf.py" run "$ROOT"
