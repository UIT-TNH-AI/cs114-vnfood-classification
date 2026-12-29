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


def decide(results: dict) -> Decision:
    """Only strong votes count; a weak third prediction cannot decide a tie."""
    if len(results) not in (1, 3):
        raise ValueError("Cần kết quả của một hoặc cả ba mô hình.")
    single = len(results) == 1
    threshold = SINGLE_SCORE if single else MIN_SCORE
    votes = Counter()
    for result in results.values():
        (name, first), (_, second) = result["top5"][:2]
        if (isfinite(first) and isfinite(second) and first >= threshold
                and first - second >= MIN_GAP):
            votes[name] += 1
    if single:
        if votes:
            return Decision(next(iter(votes)), "Dự đoán từ một mô hình.")
        return Decision(None, "Điểm cao nhất còn thấp hoặc hai món dẫn đầu có điểm quá sát nhau.")
    if votes:
        dish, count = votes.most_common(1)[0]
        if count >= 2:
            return Decision(dish, f"{count}/3 mô hình cùng chọn món này và đủ điểm.")
    return Decision(None, "Chưa có hai mô hình cùng chọn một món với điểm đủ cao.")
