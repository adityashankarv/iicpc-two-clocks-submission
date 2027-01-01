"""Tokenize the public practice workloads into the judge request format.

This follows the conversion rule in the participant brief. For each topic, rotate the record list so it
starts at that index, join it under the common header, tokenize without special tokens, then repeat and
truncate to the requested length. Checked against the kit's `prepare_inputs.py` output (see README).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import TARGET, TARGET_REVISION
from .kit import require_file


def tokenize_workloads(manifest: dict, tokenizer) -> dict:
    recs = manifest["records"]
    texts = [manifest["common"] + "\n".join(recs[i:] + recs[:i]) + "\nNext entry:" for i in range(len(recs))]
    enc = [tokenizer.encode(t, add_special_tokens=False) for t in texts]
    out = {}
    for name in ("burst", "pressure"):
        rows = []
        for row in manifest[name]:
            ids, n = enc[row["topic"]], row["prompt_tokens"]
            rows.append(dict(request_id=row["request_id"], arrival_ms=row["arrival_ms"],
                             prompt_ids=(ids * (-(-n // len(ids))))[:n], output_tokens=row["output_tokens"],
                             steady=row.get("steady", False)))
        out[name] = rows
    return out


def main():
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workloads", type=Path, default=Path("data/public-workloads.json"))
    ap.add_argument("--out", type=Path, default=Path("data/public-inputs.json"))
    a = ap.parse_args()
    require_file(a.workloads)
    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    a.out.write_text(json.dumps(tokenize_workloads(json.loads(a.workloads.read_text()), tok), indent=2) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
