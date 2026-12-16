"""Generate a patient-level ACDC manifest CSV with zero split leakage."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from cardioquant.io.acdc import discover_acdc_patients
from cardioquant.io.manifests import write_manifest_csv


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("ACDC database"))
    parser.add_argument("--output", type=Path, default=Path("outputs/acdc_manifest.csv"))
    args = parser.parse_args()

    records = discover_acdc_patients(args.dataset_root)
    out = write_manifest_csv(records, args.output)
    counts = Counter((r.split, r.group) for r in records)
    print(f"Wrote {len(records)} patient records to {out}")
    for (split, grp), n in sorted(counts.items()):
        print(f"  {split}/{grp}: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
