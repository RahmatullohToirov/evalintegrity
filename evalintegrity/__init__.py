"""Inspect paired evaluation results without importing an ML framework."""

from .audit import AuditReport, audit
from .risk import PaddingRisk, padding_risk

__all__ = ["AuditReport", "PaddingRisk", "audit", "padding_risk"]
__version__ = "0.1.0"
