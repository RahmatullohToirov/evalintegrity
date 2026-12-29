"""Inspect paired evaluation results without importing an ML framework."""

from .audit import AuditReport, audit
from .harness import pair_harness
from .reduction import ReductionReport, audit_reduction
from .risk import PaddingRisk, padding_risk

__all__ = [
    "AuditReport",
    "PaddingRisk",
    "ReductionReport",
    "audit",
    "audit_reduction",
    "padding_risk",
    "pair_harness",
]
__version__ = "0.3.0"
