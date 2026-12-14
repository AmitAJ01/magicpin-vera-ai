"""Generate submission.jsonl for the 30 canonical test pairs in dataset/expanded/test_pairs.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bot import compose  # noqa: E402


def main() -> None:
    expanded_dir = ROOT / "dataset" / "expanded"
    if not (expanded_dir / "test_pairs.json").exists():
        raise FileNotFoundError("Run dataset/generate_dataset.py --seed-dir dataset --out dataset/expanded first.")

    categories = {}
    for p in (expanded_dir / "categories").glob("*.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        categories[data["slug"]] = data

    merchants = {}
    for p in (expanded_dir / "merchants").glob("*.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        merchants[data["merchant_id"]] = data

    customers = {}
    for p in (expanded_dir / "customers").glob("*.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        customers[data["customer_id"]] = data

    triggers = {}
    for p in (expanded_dir / "triggers").glob("*.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        triggers[data["id"]] = data

    pairs = json.loads((expanded_dir / "test_pairs.json").read_text(encoding="utf-8"))["pairs"]

    out_path = ROOT / "submission.jsonl"
    lines: list[str] = []
    for pair in pairs:
        tid = pair["trigger_id"]
        mid = pair["merchant_id"]
        cid = pair.get("customer_id")

        trigger = triggers[tid]
        merchant = merchants[mid]
        category = categories[merchant["category_slug"]]
        customer = customers.get(cid) if cid else None

        res = compose(category=category, merchant=merchant, trigger=trigger, customer=customer)
        row = {
            "test_id": pair["test_id"],
            "body": res["body"],
            "cta": res["cta"],
            "send_as": res["send_as"],
            "suppression_key": res["suppression_key"],
            "rationale": res["rationale"],
        }
        lines.append(json.dumps(row, ensure_ascii=False))

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} lines to {out_path}")


if __name__ == "__main__":
    main()
