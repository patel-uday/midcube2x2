# Historical analysis launch scripts

Recovered after the initial upload. These record how particular archived analysis jobs were launched. Private workspace/upload-root paths were generalized. They were inspected, not executed, during this update.

| Driver | Related tracker entry |
|---|---|
| `blank_work_run.sh` | [T066: blank start](../../../experiments/entries/T066.md) |
| `ceil_run.sh` | [T057: ceiling labels](../../../experiments/entries/T057.md) |
| `ceil1_run.sh` | [T065: ceiling labels, second seed](../../../experiments/entries/T065.md) |
| `f12_run.sh` | [T031: 12 passes](../../../experiments/entries/T031.md) |
| `n25_run.sh` | [T052: no curriculum](../../../experiments/entries/T052.md), [T058: no distance loss](../../../experiments/entries/T058.md) |
| `n25_run2.sh` | [T058: stronger-probe follow-up](../../../experiments/entries/T058.md) |
| `w512s1_run.sh` | [T061: second width-512 run](../../../experiments/entries/T061.md) |
| `x1024_run_all.sh` | [T067: width 1024](../../../experiments/entries/T067.md) |

They retain historical filenames/layout assumptions. Configure paths, modules and output directories before reuse; they are not portable one-command entry points. In particular, `n25_run2.sh` references a `scripts/strong_probe.py` helper not found in the retained exact release-folder inventory. Do not assume that driver is independently reproducible from this snapshot. The `proj_h.py` file is a short/incomplete fragment, not a complete analysis program.

Use the main reproduction guide and experiment pages for supported entry points and available evidence. No additional experiments are scheduled by including these scripts.
