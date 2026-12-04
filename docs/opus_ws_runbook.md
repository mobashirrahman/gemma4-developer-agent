# Opus weight-space edit — runbook (E2B done locally; E4B / 31B on a rented GPU)

## Hardware
| Model | Diagnostics (bf16, exact hooks) | Card |
|---|---|---|
| E2B | ~17 GB fp32 on CPU (works locally, 3–5 min/forward) | none |
| E4B | ~15 GB bf16 | 1× 24 GB (4090 / L4 / A10) |
| 31B | ~62 GB bf16 + activations | 1× 80 GB (H100 / A100-80G) |

## Rented box
```bash
# local
bash scripts/opus_ws/rental/bundle.sh
scp outputs/opus_ws/rental_bundle.tgz ~/.kaggle/kaggle.json box:~
# box
mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
MODEL=gemma-4-e4b-it-qat-w4a16-ct bash setup.sh      # setup.sh from scripts/opus_ws/rental/
cd ~/opus_ws && tar xzf ~/rental_bundle.tgz && . venv/bin/activate && . env.sh
python scripts/opus_ws/load_e2b.py                      # smoke: loads + short generation
python scripts/opus_ws/probe_escape.py --trace <E4B trace> --step <failing step>
python scripts/opus_ws/build_edit_bc.py                 # gated rank-1 sweep (last layer by default)
python scripts/opus_ws/export_edit_b.py --beta <chosen>
```
Bring back `outputs/opus_ws/edit_bc/*.json` and `outputs/opus_ws/adapters/*`; run the paired
eval on Kaggle with `scripts/opus_ws/make_paired_notebook.py` (free L4×4 quota), then stop the box.

## Notes
- Prerequisite for E4B/31B: a real failing trace of *that* model (escape probe needs the exact call).
- 31B: no concentrated pathology that moves resolution (delimiter-close failure in 10.5% of runs,
  but resolved 45% vs 47% clean, n=163). Not worth renting for unless new evidence appears.
