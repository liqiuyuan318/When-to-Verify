"""Fit the three Table 5 deferral policies using the development budget grid."""

from pathlib import Path
import sys

import numpy as np

# The original fit modules use sibling imports. Keep them callable as scripts.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_matched_budget_posthoc_l2d import (
    BUDGETS,
    C_GRID,
    audit_detector_thresholds,
    fit_posthoc_rejector,
)
from run_matched_budget_classical_l2d_cascade import fit_frozen_ce, frozen_ce_scores
from run_two_stage_l2d import fit_tdef, scores_for
from run_topvenue_additional_experiments import selection_summary, topk_select


def mean_dev_quality(dev, scores):
    return np.mean(
        [
            selection_summary(dev, topk_select(scores, budget))["Macro-F1"]
            for budget in BUDGETS
        ]
    )


def refit_deferral(train, dev, test):
    threshold = audit_detector_thresholds((train, dev, test))["di"]
    posthoc, frozen = [], []
    for c in C_GRID:
        model, cols, _ = fit_posthoc_rejector(train, c)
        posthoc.append(
            (mean_dev_quality(dev, model.decision_function(dev[cols])), model, cols)
        )
        params, pre, cols, _, _ = fit_frozen_ce(train, c, threshold)
        frozen.append(
            (
                mean_dev_quality(
                    dev, frozen_ce_scores(params, pre, cols, dev, threshold)
                ),
                params,
                pre,
                cols,
            )
        )
    _, model, cols = max(posthoc, key=lambda trial: trial[0])
    result = test.copy()
    result["posthoc_l2d_score"] = model.decision_function(test[cols])
    _, params, pre, cols = max(frozen, key=lambda trial: trial[0])
    result["l2d_ce_score"] = frozen_ce_scores(params, pre, cols, test, threshold)
    pre, cols, chosen, _ = fit_tdef(train, dev, threshold)
    result["two_stage_score"] = scores_for(test, pre, cols, chosen["params"], threshold)
    return result
