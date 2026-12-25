#!/usr/bin/env python3
# Copyright 2026 Mingyu Jeong (rathmango)
# Licensed under the Apache License, Version 2.0.
# Adapted from MASIHA's and Hyper Grey's Apache-2.0 update_submission.py.
"""Copy session affine read-out constants from affine.json into submission.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def update_submission_affine(submission_path: Path, session: str, affine_path: Path) -> None:
    with submission_path.open("r", encoding="utf-8") as f:
        submission = json.load(f)
    with affine_path.open("r", encoding="utf-8") as f:
        affine = json.load(f)["affine"]
    submission.setdefault("sessions", {}).setdefault(session, {})["affine"] = affine
    with submission_path.open("w", encoding="utf-8") as f:
        json.dump(submission, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"[SUBM] {submission_path}: sessions.{session}.affine = {affine}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("submission", type=Path, help="Path to submission.json")
    ap.add_argument("session", help="Session identifier")
    ap.add_argument("affine", type=Path, help="Path to generated affine.json")
    args = ap.parse_args()
    update_submission_affine(args.submission, args.session, args.affine)


if __name__ == "__main__":
    main()
