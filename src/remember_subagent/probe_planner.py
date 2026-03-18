from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


FEATURE_NAMES = [
    "bias",
    "probe_len",
    "query_len",
    "token_count",
    "token_overlap",
    "query_mode_code",
    "query_mode_memory",
    "query_mode_generic",
    "has_digit",
    "has_version",
    "has_symbol",
    "has_upper",
    "starts_with_question",
    "is_raw_query",
    "contains_pathish",
    "contains_req",
    "contains_config",
    "contains_cache",
    "contains_warning",
    "contains_date",
]


def extract_probe_features(query: str, probe: str, query_mode: str) -> dict[str, float]:
    query_text = (query or "").strip()
    probe_text = (probe or "").strip()
    query_lc = query_text.lower()
    probe_lc = probe_text.lower()
    question_terms = {"who", "what", "where", "when", "how", "many", "which"}
    query_tokens = {token.lower() for token in re.findall(r"[A-Za-z0-9_]+", query_text) if token}
    probe_tokens = [token.lower() for token in re.findall(r"[A-Za-z0-9_]+", probe_text) if token]
    overlap = sum(1 for token in probe_tokens if token in query_tokens and token not in question_terms)

    return {
        "bias": 1.0,
        "probe_len": min(len(probe_text), 80) / 80.0,
        "query_len": min(len(query_text), 120) / 120.0,
        "token_count": min(len(probe_tokens), 12) / 12.0,
        "token_overlap": min(overlap, 8) / 8.0,
        "query_mode_code": 1.0 if query_mode == "code" else 0.0,
        "query_mode_memory": 1.0 if query_mode == "memory" else 0.0,
        "query_mode_generic": 1.0 if query_mode == "generic" else 0.0,
        "has_digit": 1.0 if re.search(r"\d", probe_text) else 0.0,
        "has_version": 1.0 if re.search(r"\b\d+\.\d+\.\d+\b", probe_text) else 0.0,
        "has_symbol": 1.0 if "_" in probe_text or "::" in probe_text else 0.0,
        "has_upper": 1.0 if any(ch.isupper() for ch in probe_text) else 0.0,
        "starts_with_question": 1.0 if probe_tokens[:1] and probe_tokens[0] in question_terms else 0.0,
        "is_raw_query": 1.0 if probe_lc == query_lc else 0.0,
        "contains_pathish": 1.0 if "/" in probe_text or "\\" in probe_text or ".py" in probe_lc else 0.0,
        "contains_req": 1.0 if "req_" in probe_lc or "resp_" in probe_lc else 0.0,
        "contains_config": 1.0 if "config" in probe_lc or "default" in probe_lc else 0.0,
        "contains_cache": 1.0 if "cache" in probe_lc else 0.0,
        "contains_warning": 1.0 if "warning" in probe_lc or "warn" in probe_lc else 0.0,
        "contains_date": 1.0 if re.search(r"\b20\d{2}(?:-\d{2})?(?:-\d{2})?\b", probe_lc) else 0.0,
    }


def feature_vector(query: str, probe: str, query_mode: str) -> np.ndarray:
    feature_map = extract_probe_features(query=query, probe=probe, query_mode=query_mode)
    return np.asarray([float(feature_map[name]) for name in FEATURE_NAMES], dtype=np.float64)


def _sigmoid(value: np.ndarray) -> np.ndarray:
    clipped = np.clip(value, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


@dataclass
class FastProbePlanner:
    weights: np.ndarray
    bias: float

    @classmethod
    def train(
        cls,
        rows: list[dict[str, object]],
        epochs: int = 350,
        lr: float = 0.25,
        l2: float = 1e-3,
    ) -> "FastProbePlanner":
        if not rows:
            raise ValueError("planner training requires at least one row")

        x = np.asarray([feature_vector(str(row["query"]), str(row["probe"]), str(row["query_mode"])) for row in rows])
        y = np.asarray([1.0 if row.get("label") else 0.0 for row in rows], dtype=np.float64)
        weights = np.zeros(x.shape[1], dtype=np.float64)
        bias = 0.0

        positives = max(1.0, float(np.sum(y)))
        negatives = max(1.0, float(len(y) - np.sum(y)))
        pos_weight = negatives / positives
        sample_weights = np.where(y > 0.5, pos_weight, 1.0)

        for _ in range(max(50, epochs)):
            logits = x @ weights + bias
            preds = _sigmoid(logits)
            errors = (preds - y) * sample_weights
            grad_w = (x.T @ errors) / len(rows) + (l2 * weights)
            grad_b = float(np.mean(errors))
            weights -= lr * grad_w
            bias -= lr * grad_b

        return cls(weights=weights, bias=bias)

    def score(self, query: str, probe: str, query_mode: str) -> float:
        logits = float(feature_vector(query=query, probe=probe, query_mode=query_mode) @ self.weights + self.bias)
        return float(_sigmoid(np.asarray([logits], dtype=np.float64))[0])

    def to_payload(self) -> dict[str, object]:
        return {
            "feature_names": FEATURE_NAMES,
            "weights": [float(value) for value in self.weights.tolist()],
            "bias": float(self.bias),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_payload(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "FastProbePlanner":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("feature_names") != FEATURE_NAMES:
            raise ValueError("planner feature schema mismatch")
        return cls(
            weights=np.asarray(payload["weights"], dtype=np.float64),
            bias=float(payload["bias"]),
        )

    def describe(self, top_k: int = 8) -> list[tuple[str, float]]:
        pairs = list(zip(FEATURE_NAMES, self.weights.tolist(), strict=True))
        pairs.sort(key=lambda item: abs(item[1]), reverse=True)
        return [(name, float(weight)) for name, weight in pairs[:top_k]]
