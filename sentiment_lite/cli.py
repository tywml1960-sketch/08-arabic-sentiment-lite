"""CLI: train on the bundled data (or your own), then classify text."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .model import NaiveBayes, cross_validate

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data" / "reviews.tsv"


def load_dataset(path: str | Path) -> list[tuple[str, str]]:
    samples: list[tuple[str, str]] = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 2:
            raise ValueError(f"سطر {number}: المتوقع «نص<TAB>تصنيف»")
        samples.append((parts[0], parts[1]))
    if not samples:
        raise ValueError("ملف البيانات فاضي")
    return samples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sentiment", description="تحليل مشاعر عربي")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--model", default="model.json")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", help="درّب واطبع دقة التحقق المتقاطع")
    classify = sub.add_parser("predict", help="صنّف نص")
    classify.add_argument("text")
    args = parser.parse_args(argv)

    if args.command == "train":
        samples = load_dataset(args.data)
        report = cross_validate(samples)
        model = NaiveBayes().train(samples)
        model.save(args.model)
        print(json.dumps(report, ensure_ascii=False))
        print(f"اتحفظ الموديل في {args.model}")
        return 0

    path = Path(args.model)
    if not path.exists():
        print("مفيش موديل متدرب. شغّل train الأول.", file=sys.stderr)
        return 2
    model = NaiveBayes.load(path)
    label, confidence = model.predict_with_confidence(args.text)
    print(f"{label} (ثقة {confidence})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
