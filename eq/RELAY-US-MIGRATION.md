# Moving the EQ call relay to a US instance

**For:** the agent with AWS access that builds the new box. When you're done, hand back the
items in step 10.

## What the relay is

`https://eq.sbx.cekura.ai` is the EQ benchmark's caller service. Human callers open it in a
browser, sign in with an access key, and make scripted calls to voice agents. Today it runs on a
dev EC2 instance in ap-south-1. It moves to **us-west-1**, behind the existing US sandbox ALB and
certificate.

There are two processes. The ALB terminates TLS, and the instance serves plain HTTP on :8000.

| Process | Port | Runtime | Job |
|---|---|---|---|
| `relay.py` | 8000 (behind the ALB) | Python 3.12 venv with `aiohttp==3.14.5`, `numpy==2.5.5`, `daily-python==0.38.0` | Browser websocket ↔ voice agent (ElevenLabs websocket, or a Daily room for Pipecat Cloud). Records each call as 48 kHz stereo WAV. Serves `/mock/<secret>/<definition>/<tool>` for the ElevenLabs agents' webhook tools. Proxies everything else to serve.py. |
| `serve.py` | 8002 (localhost only) | system `python3` 3.12, standard library only | Sign-in, caller pages, access keys, attempt log, and starting Pipecat Cloud sessions. |

**Design goal: the box is an appliance.** All agent and scenario work stays on the dev box.
The relay box only pulls the published code and serves calls, and people log in to it only to
create or revoke access keys.

## The code (ready)

- **Repo:** `https://github.com/cekura-ai/cekura-bench.git` (private), branch `atul/eq-bench-deploy`,
  commit `eac461f` or later. It's pushed.
- **Contents:** the caller kit is in `eq/caller-kit/`. `mock_tools/` (imported by the relay) and
  `agent-definitions/` (the prompts and mock tools, the same files Pipecat deploys) are at the
  repo root.
- **Not in git:** `eq/caller-kit/service-data/` and `eq/caller-kit/out/` are gitignored and
  never committed.
- **Two changes already made:**
  - `relay.py` reads `EQ_HARNESS_REPO` and `EQ_DEFINITIONS` from the environment, and `serve.py`
    reads `EQ_ENV_FILE`. Each falls back to the dev-box path when unset.
  - `serve.py key add` writes new callers to `service-data/callers.json`, not to the batch files,
    so `git pull` never meets a local change.

## Target

- **Region:** us-west-1, reusing the existing US sandbox ALB and certificate for
  `eq.sbx.cekura.ai`.
- **Instance:** c7i.xlarge (4 vCPU, 8 GB). The relay resamples and records audio in Python for
  every live call, and up to ~30 calls can run at once.
- **OS and disk:** Ubuntu 24.04 LTS, 100 GB gp3. Recordings are about 11.5 MB per minute of
  call.

## Steps

### 1. Network

- Security group for the instance:
  - inbound TCP 8000 from the ALB's security group only, plus SSH from the admin range;
  - outbound: everything. Daily WebRTC needs outbound UDP, and the agents need outbound 443.
- ALB:
  - a new target group, HTTP :8000, health check `GET /` expecting 200, no stickiness;
  - a host rule for `eq.sbx.cekura.ai` on the existing HTTPS listener;
  - **idle timeout:** calls are websockets that last up to 16 minutes, but the browser streams
    mic audio for the whole call, so the connection is never idle. The ALB's current idle
    timeout is fine as long as it's at least 60 s. Don't change this ALB-wide setting for us.
- DNS: point `eq.sbx.cekura.ai` at this ALB at cutover (step 8). Keep the hostname: the
  ElevenLabs agents' webhook tools call it, so they need no change.

### 2. Packages

```bash
sudo apt-get update && sudo apt-get install -y git python3 python3-venv ffmpeg build-essential
sudo useradd -m -s /bin/bash eq
sudo -iu eq sh -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'   # uv in /home/eq/.local/bin
```

### 3. GitHub access for `eq` (Atul's token, over HTTPS)

The box clones over HTTPS with Atul's GitHub token, stored in git's credential file for `eq`.
**Never ask for the token in a message, never print it, and never commit it.** Set up the
helper and an empty, private credential file:

```bash
sudo -iu eq git config --global credential.helper store
sudo -iu eq sh -c 'install -m 600 /dev/null /home/eq/.git-credentials'
```

Then **ask Atul to add the token on the box himself.** He pastes it into
`/home/eq/.git-credentials` as a single line, `https://x-access-token:<token>@github.com`, keeping
the file mode 600. Wait until he confirms, then:

```bash
sudo -iu eq git clone --branch atul/eq-bench-deploy https://github.com/cekura-ai/cekura-bench.git /home/eq/cekura-bench-eq
sudo -iu eq /home/eq/.local/bin/uv venv /home/eq/relay-venv --python 3.12
sudo -iu eq /home/eq/.local/bin/uv pip install --python /home/eq/relay-venv/bin/python \
  aiohttp==3.14.5 numpy==2.5.5 daily-python==0.38.0
```

### 4. Secrets

`serve.py` reads the ElevenLabs key from `EQ_ENV_FILE`. When that's unset, it falls back to
`~/cekura-bench/.env`, which for user `eq` is `/home/eq/cekura-bench/.env`. Use an explicit path:
create `/home/eq/eq-relay.env` (owner `eq`, mode 600) with **only** this line, copied from the
old box's `~/cekura-bench/.env`:

```
ELEVENLABS_BENCH_API_KEY=...
```

Step 6 sets `EQ_ENV_FILE=/home/eq/eq-relay.env`. No other API key is needed on this box.

### 5. State: what lives in `service-data/`

Path on the old box: `/home/ubuntu/cekura-bench-eq/eq/caller-kit/service-data/`. Path on the new
box: `/home/eq/cekura-bench-eq/eq/caller-kit/service-data/`. Owner `eq`, files mode 600.

| File | Migrate? | What it is |
|---|---|---|
| `session-secret` | yes, once | signs the session cookie |
| `mock-token` | yes, once | the secret in the ElevenLabs webhook URLs. Must be identical, or every ElevenLabs tool call fails. |
| `pipecat-public-key` | yes, once | starts Pipecat Cloud sessions |
| `access.json` | yes, in the final copy | access keys (hashed) |
| `callers.json` | yes, in the final copy | callers created by `key add`; keys point at these |
| `events.jsonl` | yes, in the final copy | attempt log (sign-ins, starts, ends, completion codes) |
| `mock-calls.jsonl` | yes, in the final copy | ElevenLabs tool-call log |
| `recordings/` | yes, in the final copy (`rsync`) | call WAVs and their metadata |
| `relay-jobs/` | no | single-use job files, only valid for seconds |
| `server.log`, `relay.log` | no | process logs |

### 6. Services (systemd)

`/etc/systemd/system/eq-serve.service`:
```ini
[Unit]
Description=EQ caller service (serve.py)
After=network-online.target
[Service]
User=eq
WorkingDirectory=/home/eq/cekura-bench-eq/eq/caller-kit
Environment=EQ_ENV_FILE=/home/eq/eq-relay.env
ExecStart=/usr/bin/python3 serve.py run --host 127.0.0.1 --port 8002
Restart=always
[Install]
WantedBy=multi-user.target
```

`/etc/systemd/system/eq-relay.service`:
```ini
[Unit]
Description=EQ relay (relay.py)
After=eq-serve.service
[Service]
User=eq
WorkingDirectory=/home/eq/cekura-bench-eq/eq/caller-kit
Environment=EQ_HARNESS_REPO=/home/eq/cekura-bench-eq
Environment=EQ_DEFINITIONS=/home/eq/cekura-bench-eq/agent-definitions
ExecStart=/home/eq/relay-venv/bin/python relay.py --port 8000 --upstream 8002
Restart=always
[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now eq-serve eq-relay
```

**Updating later:**
```bash
sudo -iu eq git -C /home/eq/cekura-bench-eq pull --ff-only
```

**What needs no restart.** These are read from disk on every request:
- caller pages (`template.html`), batches (`batches/*.json`) and scenarios (`scenarios/*.json`);
- callers (`service-data/callers.json`) and access keys;
- definitions and mock tools under `agent-definitions/`, which the relay reloads when a
  definition's files change.

**What needs a restart.** Changes to `relay.py`, `serve.py` or `build.py` themselves:
`sudo systemctl restart eq-serve eq-relay`. Restart only when no call is live (step 8 shows how
to check).

### 7. Check before cutover (against the instance directly)

Copy the three "once" files from step 5 first, then:

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://<instance-ip>:8000/          # 200, the sign-in page
curl -s -X POST -H 'Content-Type: application/json' \
  --data '{"patient_name":"Jamie Collins","conversation_id":"migration-check"}' \
  http://<instance-ip>:8000/mock/$(sudo cat /home/eq/cekura-bench-eq/eq/caller-kit/service-data/mock-token)/riverside-medical/cancel_appointment
# {"status": "done", "cancelled": "Wednesday, December 2, 10:30 AM, with Dr. Patel"}
```

### 8. Cutover: freeze, final copy, switch

Do this in a quiet window, agreed with the owner, when no caller session is planned.

1. **Check that no call is live on the old box:**
   `ss -tnH state established '( sport = :8000 )' | wc -l` should print 0, and the last line of
   `service-data/relay.log` should be an "ended" line.
2. **Freeze writes:** stop the old box's service. This stops sign-ins, new keys, new calls and
   all writes to `service-data/`.
   ```bash
   /home/ubuntu/cekura-bench-eq/eq/caller-kit/service.sh stop
   ```
3. **Final copy:** from the old box to the new one, with
   `rsync -a --chmod=F600` of `access.json callers.json events.jsonl mock-calls.jsonl recordings/`,
   then `chown -R eq:eq` on the new side.
4. **Switch:** point `eq.sbx.cekura.ai` at the us-west-1 ALB rule. Wait for the health check to
   pass and DNS to resolve to the new ALB.
5. **Check:** see step 9.

**Rollback (if step 9 fails, or a later problem forces it):**
1. Stop the new box's services: `sudo systemctl stop eq-relay eq-serve`.
2. Copy back from new to old: `rsync -a access.json callers.json events.jsonl mock-calls.jsonl`
   (these overwrite, since the new box's copies are a superset) and
   `rsync -a --ignore-existing recordings/`. Anything created on the new box (keys, calls,
   recordings) is kept.
3. Point DNS back, then start the old box: `service.sh start`.

### 9. Check after cutover (with real calls)

The owner (Claude, after hand-back) creates a test key on the new box, makes one ElevenLabs call
and one Pipecat call through `https://eq.sbx.cekura.ai`, and checks that:
- each call has a 48 kHz stereo WAV and a metadata JSON under
  `service-data/recordings/<batch>/<code>/`;
- the ElevenLabs tool calls appear in `service-data/mock-calls.jsonl`;
- the Pipecat call shows up as a Cekura call log with its tool calls.

### 10. Hand back

- Instance ID, private and public IP, and SSH access for user `eq` (key name or how to get in).
- ALB name, target group and listener rule.
- Confirmation that the clone and `git pull` work (no token in the message).
- Confirmation that the secrets in steps 4 and 5 were copied, with no values in the message.
- Anything that differs from this document.

## What never needs the relay box

| Change | Where it happens |
|---|---|
| Agent prompts, ElevenLabs agent config | dev box: `el_sync.py --apply` |
| Pipecat agent prompts or tools | dev box: commit to `atul/eq-bench-deploy`, Pipecat redeploy, push; relay box `git pull` for the matching ElevenLabs mock tools |
| Scenarios, batches, caller page text | dev box: commit and push; relay box `git pull` |
| Cekura simulation scenarios and runs | dev box only |
| Access keys | relay box: `python3 serve.py key add|list|revoke` (they live in its `access.json`) |

## 11. Recordings to S3 (added 4 Dec, after cutover)

Recordings are not copied between boxes. `eq/caller-kit/s3_sync.py` uploads
`service-data/recordings/<batch>/<code>/*` to
`s3://cet-sbx-usw1-workspaces-shared-s3-bucket/eq-bench-runs/<batch>/relay/<code>/`. It uploads only
files that are new or changed, and skips files written in the last 30 s. India's recordings were
uploaded on 4 Dec: 30 files, 374 MB.

- **Instance role:** `s3:PutObject` and `s3:GetObject` on
  `arn:aws:s3:::cet-sbx-usw1-workspaces-shared-s3-bucket/eq-bench-runs/*`, and `s3:ListBucket` on
  the bucket, limited to prefix `eq-bench-runs/`. Add KMS permissions if the bucket uses SSE-KMS.
- **boto3:** `sudo -iu eq /home/eq/.local/bin/uv pip install --python /home/eq/relay-venv/bin/python boto3`
- **Timer:** `eq-s3-sync.service`, a oneshot running as `User=eq` with
  `WorkingDirectory=/home/eq/cekura-bench-eq/eq/caller-kit` and
  `ExecStart=/home/eq/relay-venv/bin/python s3_sync.py`. `eq-s3-sync.timer` has
  `OnBootSec=2min` and `OnUnitActiveSec=5min`.
