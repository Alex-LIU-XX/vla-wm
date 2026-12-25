#!/usr/bin/env python3
"""Print PAI-DLC job status and recent pod logs.

Run with:
  uv run --no-project --with alibabacloud_pai_dlc20201203 \
    python scripts/dlc/dlc_status.py <job-id> [--logs 80]

Credentials come from ALIBABA_CLOUD_ACCESS_KEY_ID/SECRET if set, otherwise
from the DSW-provided endpoint http://localhost:7002/api/v1/credentials/0.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request

REGION = os.environ.get("DLC_REGION", "cn-beijing")


def credentials():
    ak = os.environ.get("ALIBABA_CLOUD_ACCESS_KEY_ID") or os.environ.get("ALIYUN_ACCESS_KEY_ID")
    sk = os.environ.get("ALIBABA_CLOUD_ACCESS_KEY_SECRET") or os.environ.get("ALIYUN_ACCESS_KEY_SECRET")
    tok = os.environ.get("ALIBABA_CLOUD_SECURITY_TOKEN") or None
    if not (ak and sk):
        d = json.load(urllib.request.urlopen("http://localhost:7002/api/v1/credentials/0", timeout=5))
        ak, sk, tok = d["AccessKeyId"], d["AccessKeySecret"], d.get("SecurityToken")
    return ak, sk, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--logs", type=int, default=60)
    ap.add_argument("--no-logs", action="store_true")
    args = ap.parse_args()

    from alibabacloud_pai_dlc20201203.client import Client
    from alibabacloud_pai_dlc20201203 import models as m
    from alibabacloud_tea_openapi import models as oa

    ak, sk, tok = credentials()
    c = Client(oa.Config(access_key_id=ak, access_key_secret=sk, security_token=tok,
                         endpoint=f"pai-dlc.{REGION}.aliyuncs.com", region_id=REGION))
    j = c.get_job(args.job, m.GetJobRequest(need_detail=True)).body
    print(f"job      : {args.job}")
    print(f"display  : {j.display_name}")
    print(f"status   : {j.status} ({j.sub_status})")
    print(f"resource : {j.resource_id}")
    print(f"pods     : {[(getattr(p, 'pod_id', ''), getattr(p, 'status', '')) for p in (j.pods or [])]}")
    if not args.no_logs:
        _pod = next((getattr(p, "pod_id", "") for p in (j.pods or []) if getattr(p, "pod_id", "")), f"{args.job}-master-0")
        b = c.get_pod_logs(args.job, _pod, m.GetPodLogsRequest(max_lines=args.logs)).body
        print("--- logs ---")
        if isinstance(b.logs, list):
            print("\n".join(b.logs[-args.logs:]))
        else:
            print(b.logs or "(empty)")


if __name__ == "__main__":
    main()
