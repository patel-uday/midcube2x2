> Historical version documentation. See the root README and code/KNOWN_ISSUES.md for current claim scope and corrections. Account setup examples require your own credentials.

# Running a midcube2x2 experiment on your own Windows PC (NVIDIA GPU)

Free, no Colab credits, and it can run while Colab runs something else. Tested target: the
small model (`frontier8_small`, about 0.4M parameters) on an RTX 2050 laptop GPU (4 GB).

Every command below is typed in **PowerShell**, one line at a time. The folder name `$HOME`
in your path is literal, so always keep the path in **single quotes**.

## 1. Check the GPU (once)

```
nvidia-smi
```
It should list "NVIDIA GeForce RTX 2050". If the command is not found, update the NVIDIA driver first.

## 2. Python and PyTorch (once, about 10 minutes, ~3 GB download)

```
winget install -e --id Python.Python.3.12
```
Close PowerShell and open a new one, then:
```
cd '<LOCAL_WORKSPACE>'
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install numpy
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
The last line must print `True NVIDIA GeForce RTX 2050`.

## 3. Keep the laptop awake

Plug it in, then:
```
powercfg /change standby-timeout-ac 0
```
(Undo later with `powercfg /change standby-timeout-ac 30`.) Do not close the lid unless Windows
is set to "do nothing" when the lid closes on power.

## 4. Speed test (2-4 minutes)

```
cd '<LOCAL_WORKSPACE>'
.\.venv\Scripts\python.exe run_experiment.py --preset frontier8_small --base ..\runs --speed-test
```
It prints `SPEED TEST ... s/step -> 60,000 steps = about N h`. Testing adds about 1 hour.

## 5. The real run

Optional phone messages: put your ntfy URL (on the server: `cat ~/.midcube_notify_url`) into a
file `<LOCAL_WORKSPACE>`, then add `--slack-webhook-file <LOCAL_WORKSPACE>`.

```
.\.venv\Scripts\python.exe run_experiment.py --preset frontier8_small --base ..\runs
```
Leave the window open. Results land in `<LOCAL_WORKSPACE>`
(summary.txt, results.json, history.json, checkpoints\best.pt). The run is finished when it prints
`RUN COMPLETE`.

**If it stops** (window closed, Windows update, crash): run the same command again. It resumes from
the last checkpoint (saved every 2,000 steps, so at most ~2,000 steps are repeated).

**If the GPU runs out of memory**, the code splits each batch in parts automatically and carries on
with the same results; you will see a line saying so.
