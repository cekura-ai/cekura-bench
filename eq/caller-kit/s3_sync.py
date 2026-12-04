"""Copy relay recordings to S3: service-data/recordings/<batch>/<code>/<file>
-> s3://<bucket>/eq-bench-runs/<batch>/relay/<code>/<file>.

    python3 s3_sync.py            # needs boto3 and an AWS role/credentials that can write the prefix

Uploads only files that are missing in S3 or differ in size, and skips files changed in the last
30 s (a recording still being written). Safe to run repeatedly, e.g. from a 5-minute timer.
Bucket and region: EQ_S3_BUCKET / EQ_S3_REGION, default the us-west-1 shared workspace bucket.
"""
import os
import sys
import time
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parent
RECORDINGS = ROOT / "service-data" / "recordings"
BUCKET = os.environ.get("EQ_S3_BUCKET", "cet-sbx-usw1-workspaces-shared-s3-bucket")
REGION = os.environ.get("EQ_S3_REGION", "us-west-1")
TYPES = {".wav": "audio/wav", ".json": "application/json", ".mp3": "audio/mpeg"}


def main() -> int:
    s3 = boto3.client("s3", region_name=REGION)
    sent = skipped = failed = 0
    now = time.time()
    for f in sorted(RECORDINGS.glob("*/*/*")):
        if not f.is_file() or now - f.stat().st_mtime < 30:
            continue
        batch, code = f.parent.parent.name, f.parent.name
        key = f"eq-bench-runs/{batch}/relay/{code}/{f.name}"
        try:
            if s3.head_object(Bucket=BUCKET, Key=key)["ContentLength"] == f.stat().st_size:
                skipped += 1
                continue
        except ClientError:
            pass
        try:
            s3.upload_file(str(f), BUCKET, key, ExtraArgs={"ContentType": TYPES.get(f.suffix, "application/octet-stream")})
            sent += 1
        except ClientError as exc:
            failed += 1
            print(f"FAILED {key}: {exc}", file=sys.stderr)
    print(f"s3_sync {time.strftime('%Y-%m-%dT%H:%M:%S')} s3://{BUCKET}/eq-bench-runs/ sent {sent}, already there {skipped}, failed {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
