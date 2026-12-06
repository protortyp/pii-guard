from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from pii_guard.redactor import DEFAULT_REPO_ID, PIIRedactor


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect or redact PII & secrets with pii-guard-32m."
    )
    parser.add_argument("text", nargs="?", help="Input text (reads stdin if omitted)")
    parser.add_argument("--repo", default=DEFAULT_REPO_ID, help="Hugging Face model repo")
    parser.add_argument("--variant", default="fp32", choices=["int8", "fp16", "fp32"])
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--json", action="store_true", help="Emit detected spans as JSON")
    args = parser.parse_args()

    text = args.text if args.text is not None else sys.stdin.read()
    redactor = PIIRedactor(repo_id=args.repo, variant=args.variant)
    if args.json:
        spans = redactor.detect(text, min_score=args.min_score)
        print(json.dumps([asdict(s) for s in spans], indent=2))
    else:
        print(redactor.redact(text, min_score=args.min_score))


if __name__ == "__main__":
    main()
