"""MONAI ventricular_short_axis_3label v0.3.5 loader with SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from monai.bundle import ConfigParser

PINNED_MODEL_PT_SHA256 = "464ca796028831f6c9e2b1cdaebe9af002fc1d7f494f7a89a63f2079e38837a1"


@dataclass(frozen=True)
class LoadedBundle:
    """Loaded MONAI model instance plus verified provenance metadata."""

    network: torch.nn.Module
    bundle_root: Path
    bundle_name: str
    bundle_version: str
    model_sha256: str
    metadata: dict[str, Any]
    device: torch.device


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def load_monai_bundle_model(
    bundle_dir: Path = Path("artifacts/pretrained"),
    bundle_name: str = "ventricular_short_axis_3label",
    verify_checksum: bool = True,
    device: str | None = None,
) -> LoadedBundle:
    """Load the pinned MONAI cardiac segmentation bundle and verify weights."""
    bundle_root = Path(bundle_dir) / bundle_name
    if not bundle_root.is_dir():
        raise FileNotFoundError(
            f"MONAI bundle directory not found at {bundle_root}. "
            "Run `python scripts/download_model.py` first."
        )

    ckpt_path = bundle_root / "models" / "model.pt"
    inf_cfg_path = bundle_root / "configs" / "inference.json"
    meta_path = bundle_root / "configs" / "metadata.json"

    for required in (ckpt_path, inf_cfg_path, meta_path):
        if not required.is_file():
            raise FileNotFoundError(f"Missing bundle file: {required}")

    actual_sha256 = _sha256_file(ckpt_path)
    if verify_checksum and actual_sha256 != PINNED_MODEL_PT_SHA256:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch at {ckpt_path}: "
            f"expected {PINNED_MODEL_PT_SHA256}, got {actual_sha256}."
        )

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    target_device = torch.device(
        device if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu")
    )

    parser = ConfigParser()
    parser.read_config(str(inf_cfg_path))
    network = parser.get_parsed_content("network_def")
    state_dict = torch.load(str(ckpt_path), map_location=target_device, weights_only=True)
    network.load_state_dict(state_dict)
    network.to(target_device)
    network.eval()

    return LoadedBundle(
        network=network,
        bundle_root=bundle_root,
        bundle_name=bundle_name,
        bundle_version=str(metadata.get("version", "unknown")),
        model_sha256=actual_sha256,
        metadata=metadata,
        device=target_device,
    )
