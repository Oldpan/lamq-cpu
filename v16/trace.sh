#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash v16/build.sh base-trace
bash v16/build.sh trace
node v16/trace.mjs
