# EQ annotation site

Annotators judge clips of the EQ full-set calls; vendor reviewers QC their answers; the admin sees
everything and exports. One stdlib-only Python service (`annotate.py`), served at the site root.

## Pieces

| Path | What it is |
|---|---|
| `annotate.py` | The service and its CLI: keys, assignment, status. |
| `pages/login.html` | Sign-in (name + access key). |
| `pages/annotator.html` | The annotation cards. Generated from the approved sample page by `make_annotator_page.py`; regenerate it whenever the sample changes, never edit the text here. |
| `pages/reviewer.html` | Reviewer (vendor QC): annotators tagged to them, each answer with the clip, Approve / Reject with a note, per-annotator stats. Plain sections, easy to restyle. |
| `pages/admin.html` | Admin: progress per person, agreement per clip, CSV / JSON export. |
| `make_annotator_page.py` | Sample page -> `pages/annotator.html` (swaps only data loading and saving). |

The clip set is built outside this repo, from the recordings and the AI pre-filter, by
`vocera.backend/dev_docs/eq-benchmark/full-set/annotation/fullset/build.py` (clips, baselines, LLM check,
optional S3 upload). A set is a directory: `clips.json` (card data, blind ids only), `key.json` (PRIVATE:
blind id -> call code, model; only the admin export reads it), `audio/*.mp3`.

## Run (this dev VM)

```bash
D=/home/ubuntu/eq-annotate          # annotate-v1 (the clip set, a symlink) + state/ + annotate.log + annotate.pid
cd /home/ubuntu/cekura-bench-eq/eq/annotate
nohup python3 annotate.py --set $D/annotate-v1 --state $D/state run --host 0.0.0.0 --port 8100 \
    >> $D/annotate.log 2>&1 < /dev/null & echo $! > $D/annotate.pid
curl -s localhost:8100/healthz                    # ok
kill "$(cat $D/annotate.pid)"                      # stop: by PID, never pkill by pattern
```

`--prefix /annotate` mounts it under a path instead of the root (pages use relative URLs).
The session cookie is `Secure`: use https, or `http://localhost` (browsers allow it there).

## Keys and assignment

```bash
O="--set $D/annotate-v1 --state $D/state"
python3 annotate.py $O key add --role reviewer  --label "Spire QC 1"                    # prints the key once
python3 annotate.py $O key add --role annotator --label "Name" --reviewer <reviewer-key-id>
python3 annotate.py $O key add --role admin     --label "Atul"
python3 annotate.py $O key tag <annotator-key-id> <reviewer-key-id>                    # move an annotator
python3 annotate.py $O assign --per-clip 3        # every clip to 3 annotators, balanced, own random order
python3 annotate.py $O status
python3 annotate.py $O key revoke <key-id>
```

Run `assign` again after adding annotators; clips someone has already answered stay with them.
Keys are stored hashed and shown once. No restart is needed after key or assignment changes.

## Storage

All under `--state`: `access.json` (hashed keys), `assign.json`, `answers.jsonl` and `reviews.jsonl`
(append-only; the latest record per annotator and clip wins), `session-secret`. Back up that directory.

## Review flow

An answer is *submitted* once it's complete. The reviewer approves it (final; the annotator can no
longer change it) or rejects it with a note; it then comes back to the annotator at the top of their list,
with the note, and their new answer goes back to the reviewer.
