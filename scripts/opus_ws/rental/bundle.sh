#!/usr/bin/env bash
# Pack everything the rented box needs (code, harness tool schemas, traces). ~few MB.
set -euo pipefail
cd "$(dirname "$0")/../../.."
tar czf outputs/opus_ws/rental_bundle.tgz scripts/opus_ws outputs/opus_ws/pylib outputs/opus_ws/tool_schemas.json \
  outputs/opus_ws/astra_calib_v2/weight_space_e2b/inference $(ls -d outputs/opus_ws/kaggle_v*/opus_ws/inference 2>/dev/null || true)
ls -la outputs/opus_ws/rental_bundle.tgz
