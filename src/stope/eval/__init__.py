"""Evaluation instruments (CHARTER §7). Three of them, and none of them is optional:

* ``golden`` — the symbol-level golden set and its scoring;
* ``coverage`` — what the scanner and chunker actually saw;
* ``incremental`` — the property test that keeps incremental indexing honest.
"""

from .coverage import coverage_report
from .golden import load_golden, rg_baseline, score
from .incremental import equivalence

__all__ = ["coverage_report", "load_golden", "rg_baseline", "score", "equivalence"]
