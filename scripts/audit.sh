#!/usr/bin/env bash
# Audit the full lockfile, including every extra and dependency group.
set -euo pipefail
uv audit --locked

# Keep the scanner's own version in scope even outside the project environment.
tool=$(mktemp --suffix=.py)
trap 'rm -f "$tool"' EXIT
version=$(uv --version | cut -d ' ' -f2)
printf '# /// script\n# requires-python = ">=3.12"\n# dependencies = ["uv==%s"]\n# ///\n' "$version" > "$tool"
uv audit --script "$tool"
