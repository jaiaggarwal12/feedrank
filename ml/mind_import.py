"""Convert user-supplied MIND-small TSVs to FeedRank evaluation JSON.

This script never downloads data or article text. MIND access is gated on the
user affirming that they accepted Microsoft's non-commercial research terms.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path


def _mind_time(value: str) -> str:
    for fmt in ("%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %I:%M %p"):
        try:
            return datetime.strptime(value, fmt).isoformat()
        except ValueError:
            pass
    raise ValueError(f"unsupported MIND timestamp: {value!r}")


def convert_mind_small(
    news_path: Path,
    behaviors_path: Path,
    limit: int = 10000,
    split: str = "train",
) -> dict:
    if limit < 1:
        raise ValueError("limit must be positive")
    if split not in {"train", "validation"}:
        raise ValueError("split must be 'train' or 'validation'")
    # The official news.tsv section says seven columns, but enumerates eight;
    # accept either documented shape because this importer only needs field 1.
    item_ids: set[str] = set()
    with news_path.open(encoding="utf-8-sig", newline="") as handle:
        for line_number, row in enumerate(csv.reader(handle, delimiter="\t"), start=1):
            if not row:
                continue
            if len(row) < 7 or not row[0]:
                raise ValueError(f"news.tsv line {line_number} must contain at least seven documented fields")
            if row[0] in item_ids:
                raise ValueError(f"duplicate news ID {row[0]!r} on line {line_number}")
            item_ids.add(row[0])

    impressions = []
    seen_impressions: set[str] = set()
    with behaviors_path.open(encoding="utf-8-sig", newline="") as handle:
        for line_number, row in enumerate(csv.reader(handle, delimiter="\t"), start=1):
            if not row:
                continue
            if len(row) != 5:
                raise ValueError(f"behaviors.tsv line {line_number} must contain exactly five fields")
            impression_id, user_id, time_value, _history, displayed = row[:5]
            if not impression_id or not user_id:
                raise ValueError(f"behaviors.tsv line {line_number} is missing impression or user ID")
            if impression_id in seen_impressions:
                raise ValueError(f"duplicate impression ID {impression_id!r} on line {line_number}")
            seen_impressions.add(impression_id)
            candidates = []
            for token in displayed.split():
                try:
                    item_id, label = token.rsplit("-", 1)
                except ValueError as exc:
                    raise ValueError(f"malformed MIND candidate token: {token!r}") from exc
                if item_id not in item_ids:
                    raise ValueError(f"candidate {item_id!r} is absent from the supplied news file")
                if label not in {"0", "1"}:
                    raise ValueError(f"invalid click label in candidate token {token!r}")
                candidates.append({"item_id": item_id, "clicked": label == "1"})
            if not candidates:
                continue
            impressions.append({
                "impression_id": str(impression_id),
                "user_id": str(user_id),
                "timestamp": _mind_time(time_value),
                "candidates": candidates,
            })
            if len(impressions) >= limit:
                break

    return {
        "dataset_id": f"mind_small_user_supplied_{split}_subset",
        "cohort_source": f"mind_small_{split}_user_supplied",
        "data_notice": f"User-supplied MIND-small {split} behaviors, capped by the importer. Microsoft's non-commercial research terms apply and grant no article IP rights. The supplied history column is not used because it contains no event timestamps. MIND labels are clicks on displayed candidates, not a randomized experiment.",
        "items": [{"item_id": item_id, "category": "news", "created_at": None} for item_id in sorted(item_ids)],
        "impressions": impressions,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import local MIND-small TSVs; no download is performed.")
    parser.add_argument("--news", type=Path, required=True, help="MIND train/news.tsv")
    parser.add_argument("--behaviors", type=Path, required=True, help="MIND train/behaviors.tsv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit-impressions", type=int, default=10000)
    parser.add_argument("--split", choices=("train", "validation"), default="train",
                        help="label the provenance of the supplied MIND-small file")
    parser.add_argument("--confirm-research-license", action="store_true",
                        help="affirm that you personally read and accepted Microsoft's non-commercial research terms")
    args = parser.parse_args(argv)
    if not args.confirm_research_license:
        parser.error("read and accept the official non-commercial research terms yourself before importing; pass --confirm-research-license")
    try:
        data = convert_mind_small(args.news, args.behaviors, args.limit_impressions, args.split)
        args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote {len(data['impressions'])} impression slates to {args.output}; no article text was exported.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
