import json
import math
from pathlib import Path


def _clamp_probability(probability: float, eps: float = 1e-6) -> float:
    return max(eps, min(1.0 - eps, probability))


def _logit(probability: float) -> float:
    p = _clamp_probability(probability)
    return math.log(p / (1.0 - p))


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def apply_temperature(probability: float, temperature: float) -> float:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return _sigmoid(_logit(probability) / temperature)


def apply_temperature_to_many(probabilities: list[float], temperature: float) -> list[float]:
    return [apply_temperature(probability=p, temperature=temperature) for p in probabilities]


def _binary_log_loss(probabilities: list[float], labels: list[int]) -> float:
    if len(probabilities) != len(labels):
        raise ValueError("probabilities and labels must have the same length")
    if not probabilities:
        raise ValueError("cannot compute log loss on empty input")

    total = 0.0
    for probability, label in zip(probabilities, labels):
        p = _clamp_probability(probability)
        total += -(label * math.log(p) + (1 - label) * math.log(1 - p))
    return total / len(probabilities)


def fit_temperature(
    probabilities: list[float],
    labels: list[int],
    search_min: float = 0.5,
    search_max: float = 3.0,
    steps: int = 251,
) -> float:
    if search_min <= 0 or search_max <= 0:
        raise ValueError("search bounds must be positive")
    if search_min >= search_max:
        raise ValueError("search_min must be < search_max")
    if steps < 2:
        raise ValueError("steps must be >= 2")

    best_temperature = 1.0
    best_loss = float("inf")

    for idx in range(steps):
        ratio = idx / (steps - 1)
        temperature = search_min + (search_max - search_min) * ratio
        scaled = apply_temperature_to_many(probabilities, temperature)
        loss = _binary_log_loss(scaled, labels)
        if loss < best_loss:
            best_loss = loss
            best_temperature = temperature

    return float(best_temperature)


def find_best_threshold(
    probabilities: list[float],
    labels: list[int],
    min_threshold: float = 0.05,
    max_threshold: float = 0.95,
    step: float = 0.01,
) -> tuple[float, float]:
    if not probabilities:
        raise ValueError("probabilities cannot be empty")
    if len(probabilities) != len(labels):
        raise ValueError("probabilities and labels must have the same length")
    if step <= 0:
        raise ValueError("step must be > 0")
    if min_threshold <= 0 or max_threshold >= 1:
        raise ValueError("threshold range must be in (0,1)")

    metrics = __import__("sklearn.metrics", fromlist=["f1_score"])

    best_threshold = 0.5
    best_macro_f1 = -1.0
    threshold = min_threshold
    while threshold <= max_threshold + 1e-9:
        preds = [1 if p >= threshold else 0 for p in probabilities]
        macro_f1 = float(metrics.f1_score(labels, preds, average="macro"))
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_threshold = threshold
        threshold += step

    return float(best_threshold), float(best_macro_f1)


def save_calibration(
    path: Path,
    temperature: float,
    threshold: float,
    source: str = "validation",
) -> None:
    payload = {
        "version": 1,
        "temperature": float(temperature),
        "threshold": float(threshold),
        "source": source,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_calibration(path: Path) -> dict[str, float]:
    if not path.exists():
        return {"temperature": 1.0, "threshold": 0.5}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "temperature": float(payload.get("temperature", 1.0)),
        "threshold": float(payload.get("threshold", 0.5)),
    }
