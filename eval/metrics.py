import math


def precision_at_k(grades: list, k: int, min_grade: int = 2) -> float:
    top = grades[:k]
    return sum(g >= min_grade for g in top) / k


def recall_at_k(grades: list, total_relevant: int, k: int, min_grade: int = 2) -> float:
    return sum(g >= min_grade for g in grades[:k]) / total_relevant


def reciprocal_rank(grades: list, min_grade: int = 2) -> float:
    for pos, g in enumerate(grades, start=1):
        if g >= min_grade:
            return 1.0 / pos
    return 0.0


def _dcg(grades: list, k: int) -> float:
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades[:k]))


def ndcg_at_k(ranked_grades: list, all_grades: list, k: int) -> float:
    ideal = _dcg(sorted(all_grades, reverse=True), k)
    return _dcg(ranked_grades, k) / ideal if ideal > 0 else 0.0
