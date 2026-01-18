#!/usr/bin/env bash
set -euo pipefail

mkdir -p mlruns
mlflow ui --backend-store-uri file:./mlruns --host 0.0.0.0 --port 5000
