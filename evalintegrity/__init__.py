"""Inspect paired evaluation results without importing an ML framework."""

from .audit import AuditReport, audit
from .harness import pair_harness
from .risk import PaddingRisk, padding_risk

__all__ = ["AuditReport", "PaddingRisk", "audit", "padding_risk", "pair_harness"]
__version__ = "0.2.1"
