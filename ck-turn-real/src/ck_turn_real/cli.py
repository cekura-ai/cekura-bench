"""ck-turn-real run | score | models"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ck_turn_real import run as runner


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ck-turn-real", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="Run a model on the public split and score it (live provider sessions)")
    p.add_argument("--model", required=True, help="a published model id (see `models`) or <provider>:<model id>")
    p.add_argument("--data", type=Path, help="the public split, downloaded; default: fetch it from Hugging Face")
    p.add_argument("--out", type=Path, help="new run directory; default runs/<model>-<UTC time>")
    p.add_argument("--workers", type=int, default=6, help="live sessions at once (default 6)")
    p.add_argument("--env", help="dotenv file with the provider key; values never enter reports")
    p.add_argument("--calls", help="only these calls, e.g. call-14 or call-02,call-14: a quick check of the setup")

    p = sub.add_parser("score", help="Score saved runs offline (no provider contact)")
    p.add_argument("--t1", type=Path, required=True, help="a `turn-taking-bench run --realtime` output directory")
    p.add_argument("--t2", type=Path, required=True, help="a `turn-taking-bench s2s t2-run` output directory")
    p.add_argument("--data", type=Path, help="the split the runs used; default: fetch the public split")
    p.add_argument("--model", help="a published model id to compare with")

    sub.add_parser("models", help="List the published models and the harness provider each one runs on")

    args = parser.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)  # progress shows up when piped to a file
    if args.command == "run":
        if args.workers < 1:
            parser.error("--workers must be at least 1")
        calls = [c.strip() for c in args.calls.split(",") if c.strip()] if args.calls else None
        return runner.run(args.model, args.data, args.out, args.workers, args.env, calls)
    if args.command == "score":
        row = runner.resolve_model(args.model)[2] if args.model else None
        return runner.score(args.t1, args.t2, runner.dataset(args.data), row)
    for row in runner.published()["models"]:
        print(f"{row['id']:24} {row['name']:26} {row['run']['provider']}:{row['run']['model']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
