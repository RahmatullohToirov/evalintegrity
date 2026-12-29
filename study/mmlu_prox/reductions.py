"""Compare equal-question and equal-subject scoring on the same frozen answers."""

from fractions import Fraction
from itertools import combinations

from evalintegrity import audit_reduction
from study.reproduce import table

from . import SUBJECTS
from .analysis import panels

SCORES = ("olmo", "llama")


def subject_totals(data):
    return [
        dict(
            subject=name,
            questions=len(data[name]),
            olmo=sum(row["baseline"] for row in data[name]),
            llama=sum(row["candidate"] for row in data[name]),
        )
        for name in SUBJECTS
    ]


def compare(groups):
    # Give each subject one vote. Round only the *reported* values, as a log would.
    reported = tuple(
        float(sum(Fraction(g[s], g["questions"]) for g in groups) / len(groups))
        for s in SCORES
    )
    report = audit_reduction(
        groups,
        key="subject",
        count="questions",
        scores=SCORES,
        sums=True,
        reported=reported,
        atol="1e-15",
    )
    if not report.matches_unweighted:
        raise ValueError("Reported subject averages disagree with the group means")
    return dict(
        subjects="+".join(g["subject"] for g in groups),
        questions=report.total_count,
        pooled_olmo=f"{report.pooled.means[0]:.12f}",
        pooled_llama=f"{report.pooled.means[1]:.12f}",
        equal_olmo=f"{report.unweighted.means[0]:.12f}",
        equal_llama=f"{report.unweighted.means[1]:.12f}",
        pooled_winner=report.pooled.winner or "tie",
        equal_winner=report.unweighted.winner or "tie",
        reversed=int(report.reversed),
    )


def outputs():
    groups = subject_totals(panels())
    results = [compare(pair) for pair in combinations(groups, 2)]
    results.append(compare(groups))
    return {"subjects.csv": table(groups), "reductions.csv": table(results)}
