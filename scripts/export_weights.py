"""Export pinned MONAI model.pt weights to SHA-256-verified safetensors for Rust."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch

EXPECTED_MODEL_PT_SHA256 = (
    "464ca796028831f6c9e2b1cdaebe9af002fc1d7f494f7a89a63f2079e38837a1"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def write_safetensors(tensors: dict[str, np.ndarray], output_path: Path) -> None:
    """Write float32 tensors in standard Hugging Face safetensors format."""
    header: dict[str, object] = {
        "__metadata__": {
            "source_bundle": "ventricular_short_axis_3label",
            "source_version": "0.3.5",
            "source_sha256": EXPECTED_MODEL_PT_SHA256,
        }
    }
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name], dtype="<f4")
        raw = arr.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes = header_bytes + (b" " * pad)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path("artifacts/pretrained"),
    )
    args = parser.parse_args()

    models_dir = args.bundle_dir / "ventricular_short_axis_3label" / "models"
    pt_path = models_dir / "model.pt"
    out_path = models_dir / "model.safetensors"
    if not pt_path.is_file():
        raise FileNotFoundError(
            f"Missing {pt_path}. Run `python scripts/download_model.py` first."
        )

    actual = sha256_file(pt_path)
    if actual != EXPECTED_MODEL_PT_SHA256:
        raise ValueError(
            f"SHA-256 mismatch for {pt_path}: expected {EXPECTED_MODEL_PT_SHA256}, got {actual}"
        )

    sd = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    tensors = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in sd.items()}
    write_safetensors(tensors, out_path)
    st_sha = sha256_file(out_path)
    print(f"Exported {len(tensors)} tensors to {out_path} (sha256={st_sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
