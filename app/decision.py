"""Abstention policy, not a learned 31st class or a calibrated OOD detector."""
from collections import Counter
from dataclasses import dataclass
from math import isfinite

MIN_SCORE = 0.60
MIN_GAP = 0.25
SINGLE_SCORE = 0.75
UNKNOWN = "Món khác / chưa xác định"


@dataclass(frozen=True)
class Decision:
    dish: str | None
    reason: str
    votes: int = 0
    total: int = 0


def vote_for(result: dict, threshold: float) -> str | None:
    """Return the model's top class if it clears both confidence and margin thresholds."""
    (name, first), (_, second) = result["top5"][:2]
    if isfinite(first) and isfinite(second) and first >= threshold and first - second >= MIN_GAP:
        return name
    return None


def decide(results: dict) -> Decision:
    """Only strong votes count; a weak third prediction cannot decide a tie."""
    total = len(results)
    if total not in (1, 3):
        raise ValueError("Cần kết quả của một hoặc cả ba mô hình.")
    single = total == 1
    threshold = SINGLE_SCORE if single else MIN_SCORE
    votes = Counter()
    for result in results.values():
        chosen = vote_for(result, threshold)
        if chosen is not None:
            votes[chosen] += 1
    if single:
        if votes:
            return Decision(next(iter(votes)), "Dự đoán đạt ngưỡng từ một mô hình.", votes=1, total=1)
        return Decision(
            None,
            "Điểm cao nhất dưới 75% hoặc khoảng cách với hạng hai dưới 25 điểm %.",
            votes=0,
            total=1,
        )
    if votes:
        dish, count = votes.most_common(1)[0]
        if count >= 2:
            return Decision(
                dish,
                f"{count}/3 mô hình cùng chọn món này với độ tin cậy đạt ngưỡng.",
                votes=count,
                total=3,
            )
    return Decision(
        None,
        "Chưa có ít nhất 2/3 mô hình cùng chọn một món với độ tin cậy đạt ngưỡng.",
        votes=votes.most_common(1)[0][1] if votes else 0,
        total=3,
    )
