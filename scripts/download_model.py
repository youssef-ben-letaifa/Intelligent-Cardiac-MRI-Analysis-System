"""Reproducible acquisition and SHA-256 verification for the MONAI cardiac bundle."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

BUNDLE_NAME = "ventricular_short_axis_3label"
BUNDLE_VERSION = "0.3.5"
EXPECTED_SHA256 = {
    "models/model.pt": "464ca796028831f6c9e2b1cdaebe9af002fc1d7f494f7a89a63f2079e38837a1",
    "models/model.ts": "27d5532401fa6c1883872fa21635adbb7615981e7f385d0c58dd75b355e340b3",
}


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_bundle(bundle_root: Path) -> dict[str, str]:
    """Verify required bundle files exist and match pinned SHA-256 checksums."""
    required = [
        "LICENSE",
        "configs/metadata.json",
        "configs/inference.json",
        "models/model.pt",
    ]
    for rel in required:
        target = bundle_root / rel
        if not target.is_file():
            raise FileNotFoundError(f"Missing required bundle file: {target}")

    recorded: dict[str, str] = {}
    for rel, expected in EXPECTED_SHA256.items():
        target = bundle_root / rel
        if not target.is_file():
            continue
        actual = sha256_file(target)
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {target}: expected {expected}, got {actual}")
        recorded[rel] = actual
    return recorded


def download_bundle(bundle_dir: Path, verify_only: bool = False) -> Path:
    """Download the pinned MONAI bundle if needed and verify its integrity."""
    bundle_root = bundle_dir / BUNDLE_NAME
    if not verify_only:
        bundle_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "monai.bundle",
            "download",
            "--name",
            BUNDLE_NAME,
            "--version",
            BUNDLE_VERSION,
            "--bundle_dir",
            str(bundle_dir),
        ]
        subprocess.run(cmd, check=True)

    checksums = verify_bundle(bundle_root)
    print(f"Verified {BUNDLE_NAME} v{BUNDLE_VERSION} at {bundle_root}")
    for rel, digest in checksums.items():
        print(f"  {rel}: sha256={digest}")
    return bundle_root


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path("artifacts/pretrained"),
        help="Target directory containing pretrained bundles.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing local bundle files without downloading.",
    )
    args = parser.parse_args()
    download_bundle(args.bundle_dir, verify_only=args.verify_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
