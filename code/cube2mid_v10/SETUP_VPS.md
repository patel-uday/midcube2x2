> Historical version documentation. See the root README and code/KNOWN_ISSUES.md for current claim scope and corrections. Account setup examples require your own credentials.

# Running midcube2x2 from a Fedora server (no laptop needed)

```
your laptop ──ssh──> Fedora VPS  (tmux keeps it running after you log out)
                       └─ watchdog.sh ──Colab CLI──> Colab GPU runtime
                                                       └─ run_experiment.py (trains, tests)
                                                            ├─ saves to Google Drive
                                                            └─ posts progress to Slack
```

The training runs **on the Colab runtime in the background**, not over the SSH link, so
closing the laptop or losing the connection does not stop it. The watchdog checks every
5 minutes, copies results to the server, restarts a lost runtime (the run resumes from its
last checkpoint) and **stops the runtime when the run is finished** so it stops using credits.

Commands below are for Fedora 43 (`dnf`, not `apt`). Run them as your normal user; `sudo`
asks for your password.

---

## 1. Basic tools (2 min)

```bash
sudo dnf install -y tmux git unzip curl python3 pipx uv openssh-clients
pipx ensurepath && source ~/.bashrc
python3 --version            # Fedora 43 ships 3.14; the Colab CLI needs 3.12 or newer
```

## 2. Keep it running when you log out: tmux

```bash
tmux new -s cube             # start a session called "cube"
# ... run things inside it ...
# detach (leave it running):  press Ctrl+b, release, then d
tmux attach -t cube          # come back later (after a new ssh login)
tmux ls                      # list sessions
```

Everything in steps 3–8 is best done inside `tmux attach -t cube`.

## 3. Claude Code (optional but useful for setup and analysis)

Either the official installer:

```bash
curl -fsSL https://claude.ai/install.sh | bash
```

or the dnf repository (gets updates with `sudo dnf upgrade`):

```bash
sudo tee /etc/yum.repos.d/claude-code.repo <<'EOF'
[claude-code]
name=Claude Code
baseurl=https://downloads.claude.ai/claude-code/rpm/stable
enabled=1
gpgcheck=1
gpgkey=https://downloads.claude.ai/keys/claude-code.asc
EOF
sudo dnf install -y claude-code
```

Then:

```bash
claude --version
claude                       # first start: choose to log in; it prints a link --
                             # open it on your laptop, approve, paste the code back
claude doctor                # checks the install
```

Needs a Claude Pro, Max, Team or Enterprise plan (or an API key in `ANTHROPIC_API_KEY`).

## 4. The code

From your **laptop** (where you downloaded `midcube2x2.zip`):

```bash
scp midcube2x2.zip YOURUSER@YOUR_VPS_IP:~
```

On the **server**:

```bash
mkdir -p ~/midcube2x2 && cd ~/midcube2x2
unzip -o ~/midcube2x2.zip -d code
cd code && chmod +x watchdog.sh && ls
```

## 5. Colab CLI

```bash
pipx install google-colab-cli
# if that fails because of the Python version:
#   uv tool install --python 3.12 google-colab-cli
colab --help
```

### Signing in to Colab (once)

The Colab CLI signs in with Google credentials (default mode `adc` = Google
"application default credentials"). On a server with no browser:

```bash
sudo tee /etc/yum.repos.d/google-cloud-sdk.repo <<'EOF'
[google-cloud-cli]
name=Google Cloud CLI
baseurl=https://packages.cloud.google.com/yum/repos/cloud-sdk-el9-x86_64
enabled=1
gpgcheck=1
repo_gpgcheck=0
gpgkey=https://packages.cloud.google.com/yum/doc/rpm-package-key.gpg
EOF
sudo dnf install -y google-cloud-cli
gcloud auth application-default login --no-launch-browser
#  -> prints a link: open it on your laptop, sign in with the SAME Google account that
#     has your Colab credits, copy the code back into the server
colab sessions               # should print an (empty) list, not an error
colab usage                  # should show your credit balance
```

If `colab sessions` complains about sign-in, read its message — it says what it wants
(for example `colab --auth oauth2 sessions`, which also prints a link to open on the laptop).
This is the one step I could not test from here; the Claude Code prompt in step 9 handles it.

### Check the GPU path once by hand (2 min, ~0.1 credit)

```bash
colab new -s test --gpu T4
echo 'import torch; print(torch.cuda.get_device_name(0))' | colab exec -s test
colab drivemount -s test     # may print a link to approve Drive access: approve it
echo 'import os; print(os.listdir("/content/drive/MyDrive"))' | colab exec -s test
colab stop -s test           # ALWAYS stop test runtimes -- they use credits while alive
```

If Drive mounting does not work from the CLI, the setup still works: results are kept on
the runtime and copied to the server every 5 minutes (checkpoints every ~30 minutes), and
a new runtime is given the server's checkpoint. You then copy the result files to Drive
yourself (or just send them to me from the server).

## 6. Slack messages (5 min)

1. Go to <https://api.slack.com/apps> → **Create New App** → *From scratch* → name it
   `midcube`, pick your workspace.
2. **Incoming Webhooks** → turn on → **Add New Webhook to Workspace** → pick a channel
   (e.g. a private `#midcube`) → **Allow**.
3. Copy the URL (`<SLACK_WEBHOOK_URL>) and on the server:

```bash
echo '<SLACK_WEBHOOK_URL>' > ~/.midcube_slack_webhook
chmod 600 ~/.midcube_slack_webhook
curl -s -X POST -H 'Content-Type: application/json' \
     -d '{"text":"midcube test message"}' "$(cat ~/.midcube_slack_webhook)"
```

You should see the test message in the channel (install the Slack app on your phone for
notifications). Keep the URL private: anyone with it can post to that channel.

You will get: start, every evaluation (every 2,000 steps, ~25 min on a T4), every curriculum
unlock ("distance 8 LEARNED at 96% → unlocking 9"), runtime lost/restarted, errors, and the
final per-distance result.

## 7. Quick test of the whole chain (~10–15 min, < 0.5 credit)

```bash
tmux attach -t cube          # or: tmux new -s cube
cd ~/midcube2x2/code
QUICK=1 ./watchdog.sh frontier8
```

It should post "watchdog started", "starting on Tesla T4", then "RUN COMPLETE" and
"runtime stopped". Files land in `~/midcube2x2/runs/frontier8_seed0_quick/`.

## 8. The real run 3a

```bash
cd ~/midcube2x2/code
GPU=T4 ./watchdog.sh frontier8     # ~10 h on a T4, about 18 credits
# Ctrl+b then d to detach; log out; close the laptop.
```

Check from anywhere:

```bash
ssh YOURUSER@YOUR_VPS_IP
tmux attach -t cube                                 # live view
tail -20 ~/midcube2x2/runs/frontier8_seed0/watchdog.log
colab sessions; colab usage
```

To stop everything early: in tmux press Ctrl+c, then `colab stop -s mc-frontier8-0`.
Running `./watchdog.sh frontier8` again later resumes the same run from its checkpoint.

Next runs (one at a time, each in its own tmux window `Ctrl+b c`, or one after another):

```bash
./watchdog.sh frontier5            # 3c: 5 passes + patience
./watchdog.sh frontier8_wide       # 3b: 4x wider, ~6.3M params (L4 is cheaper per run: GPU=L4)
SEED=1 ./watchdog.sh frontier8     # repeat seed
```

Focused distance-8 run (starts from run 3a's model, which the watchdog uploads for you from
`~/midcube2x2/runs/frontier8_seed0/checkpoints/best.pt`):

```bash
./watchdog.sh long_d8              # ~8.5-9 h on a T4, about 10 credits
```

When a run finishes, send me `summary.txt`, `results.json` and `history.json` from
`~/midcube2x2/runs/<run>/` (or from Drive `midcube2x2/<run>/`).

## 9. Prompt for Claude Code on the server

Start `claude` inside `~/midcube2x2/code` and paste:

```
You are on my Fedora 43 server (dnf, not apt). In this folder is a research project
(midcube2x2: a Transformer learning exact 2x2x2 Rubik's cube midpoints). Read
SETUP_VPS.md, watchdog.sh and run_experiment.py first. Do not change the training or
evaluation code (cube2.py, midpoint_*.py, experiments.py, run_experiment.py) -- those
results go into a paper and must match the notebooks.

Goal: get `QUICK=1 ./watchdog.sh frontier8` to finish with RUN COMPLETE, then start the
real run with `./watchdog.sh frontier8` inside the tmux session "cube".

Work through SETUP_VPS.md steps 1-7 and check each one:
1. Check which of tmux, pipx/uv, colab, gcloud are installed; install what is missing
   with dnf/pipx. Ask me before using sudo.
2. Get the Colab CLI signed in to my Google account. This is a headless server: any
   sign-in must use a link I open on my laptop. Show me the link and wait for my code.
   Confirm with `colab sessions` and `colab usage`.
3. Test the GPU path by hand (colab new -s test --gpu T4, an exec printing the GPU name,
   drivemount, then ALWAYS colab stop -s test). If a Colab CLI command's flags differ
   from what watchdog.sh uses (`colab exec -s NAME` reading Python from stdin,
   `colab upload/download -s NAME LOCAL REMOTE`, `colab drivemount -s NAME`), fix ONLY
   watchdog.sh and tell me exactly what you changed and why.
4. Check that ~/.midcube_slack_webhook exists and a test message arrives (ask me).
5. Run the quick test in tmux. Never leave a Colab runtime running when you are done
   testing: finish with `colab sessions` and stop anything left over.
Report at the end: what worked, anything you changed, the credit balance before/after.
```

## What I could not test from here

- **Colab CLI sign-in on a server without a browser.** The documentation does not describe
  it. The `gcloud ... --no-launch-browser` route above is the standard one for Google
  credentials; the CLI's own error message is the fallback.
- **`colab drivemount` without a browser** may need you to approve a link once. Without
  Drive the watchdog keeps copies on the server instead (see step 5).
- **Whether `colab exec` waits or streams** is not documented, so the watchdog does not
  rely on it: each `exec` call is short (start the run in the background, or ask for its
  status), and the training itself runs detached on the runtime.
- I tested `run_experiment.py` end to end on a CPU and the watchdog against a local
  stand-in for the `colab` command (same command shapes), not against real Colab.
