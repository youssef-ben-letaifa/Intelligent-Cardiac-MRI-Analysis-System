"""MA-QC risk scoring: zero-shot physics/TTA score and dev-calibrated classifier."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from cardioquant.quality_control.rules import evaluate_qc_checks, extract_qc_features
from cardioquant.types import (
    InferenceOutput,
    QualityReport,
    QualityStatus,
    StudyQuantification,
)

CALIBRATED_FEATURE_NAMES: tuple[str, ...] = (
    "max_fragment_fraction",
    "internal_slice_gaps",
    "max_slice_area_jump",
    "min_lv_myo_contact",
    "myo_mass_rel_diff",
    "lv_ef_invalid",
    "rv_ef_invalid",
    "max_fg_entropy",
    "mean_margin_uncertainty",
    "tta_disagreement_mean",
    "tta_disagreement_max",
)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))


def compute_rule_based_risk(features: dict[str, float]) -> float:
    """Compute an unsupervised, physics- and TTA-grounded risk score in [0, 1]."""
    if features["min_struct_voxels"] <= 0.0:
        return 1.0
    score = (
        1.8 * min(1.0, features["myo_mass_rel_diff"] / 0.30)
        + 1.6 * min(1.0, max(0.0, 0.70 - features["min_lv_myo_contact"]) / 0.35)
        + 1.6 * min(1.0, features["tta_disagreement_max"] / 0.30)
        + 1.2 * min(1.0, features["max_fragment_fraction"] / 0.20)
        + 1.0 * min(1.0, features["internal_slice_gaps"] / 2.0)
        + 1.0 * min(1.0, features["max_fg_entropy"] / 0.25)
        + 1.5 * features["lv_ef_invalid"]
        + 0.8 * features["rv_ef_invalid"]
        - 3.0
    )
    return _sigmoid(score)


@dataclass
class CalibratedMAQCModel:
    """Portable JSON-serializable logistic MA-QC risk calibrator fitted on dev only."""

    feature_names: tuple[str, ...]
    scaler_mean: list[float]
    scaler_scale: list[float]
    weights: list[float]
    intercept: float
    review_threshold: float = 0.40
    reject_threshold: float = 0.65

    @classmethod
    def fit(
        cls,
        feature_dicts: list[dict[str, float]],
        failure_labels: list[int],
        review_threshold: float = 0.40,
        reject_threshold: float = 0.65,
    ) -> CalibratedMAQCModel:
        """Fit standardized logistic regression on dev-split QC features."""
        x = np.array(
            [[f[name] for name in CALIBRATED_FEATURE_NAMES] for f in feature_dicts],
            dtype=np.float64,
        )
        y = np.asarray(failure_labels, dtype=np.int32)
        if len(np.unique(y)) < 2:
            raise ValueError("CalibratedMAQCModel.fit requires both positive and negative cases.")

        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x)
        clf = LogisticRegression(class_weight="balanced", C=0.5, max_iter=1000, random_state=42)
        clf.fit(x_scaled, y)

        return cls(
            feature_names=CALIBRATED_FEATURE_NAMES,
            scaler_mean=scaler.mean_.tolist(),
            scaler_scale=np.where(scaler.scale_ < 1e-8, 1.0, scaler.scale_).tolist(),
            weights=clf.coef_[0].tolist(),
            intercept=float(clf.intercept_[0]),
            review_threshold=review_threshold,
            reject_threshold=reject_threshold,
        )

    def predict_risk(self, features: dict[str, float]) -> float:
        """Predict failure probability in [0, 1] from extracted QC features."""
        vec = np.array([features[name] for name in self.feature_names], dtype=np.float64)
        mean = np.asarray(self.scaler_mean, dtype=np.float64)
        scale = np.asarray(self.scaler_scale, dtype=np.float64)
        w = np.asarray(self.weights, dtype=np.float64)
        z = float(np.dot((vec - mean) / scale, w) + self.intercept)
        return _sigmoid(z)

    def to_json(self, path: Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_names": list(self.feature_names),
            "scaler_mean": self.scaler_mean,
            "scaler_scale": self.scaler_scale,
            "weights": self.weights,
            "intercept": self.intercept,
            "review_threshold": self.review_threshold,
            "reject_threshold": self.reject_threshold,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def from_json(cls, path: Path) -> CalibratedMAQCModel:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            feature_names=tuple(payload["feature_names"]),
            scaler_mean=list(payload["scaler_mean"]),
            scaler_scale=list(payload["scaler_scale"]),
            weights=list(payload["weights"]),
            intercept=float(payload["intercept"]),
            review_threshold=float(payload.get("review_threshold", 0.40)),
            reject_threshold=float(payload.get("reject_threshold", 0.65)),
        )


def score_study_qc(
    ed_out: InferenceOutput,
    es_out: InferenceOutput,
    quant: StudyQuantification,
    calibrator: CalibratedMAQCModel | None = None,
    thresholds: dict[str, float] | None = None,
) -> QualityReport:
    """Compute full MA-QC report combining rule checks and calibrated/unsupervised risk."""
    features = extract_qc_features(ed_out, es_out, quant)
    checks = evaluate_qc_checks(features, thresholds=thresholds)

    rule_risk = compute_rule_based_risk(features)
    risk_score = calibrator.predict_risk(features) if calibrator is not None else rule_risk
    review_thr = calibrator.review_threshold if calibrator is not None else 0.40
    reject_thr = calibrator.reject_threshold if calibrator is not None else 0.65

    fail_reasons = [f"{c.name}: {c.detail}" for c in checks if c.severity == "fail"]
    warn_reasons = [f"{c.name}: {c.detail}" for c in checks if c.severity == "warn"]

    if fail_reasons or risk_score >= reject_thr:
        status: QualityStatus = "REJECT"
    elif warn_reasons or risk_score >= review_thr:
        status = "REVIEW"
    else:
        status = "PASS"

    reasons = fail_reasons + warn_reasons
    return QualityReport(
        patient_id=quant.patient_id,
        status=status,
        ma_qc_risk_score=float(risk_score),
        confidence_risk_score=float(features["confidence_risk_score"]),
        reasons=reasons,
        features=features,
        checks=checks,
        extra={"rule_ma_qc_risk_score": float(rule_risk)},
    )
