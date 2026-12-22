"""A six-case, synthetic walkthrough of the unified H2 selection path."""
import json

from safeshift.evaluation.ct2_composite_recalculation import (
    UNIFIED_PRODUCT_ID, UnifiedScore, unified_hnlo_order,
)
from safeshift.evaluation.ct2_m1 import IVL, acquire, rank_review, seal_queue


def example():
    # Every invented focal prediction is Level04. No ground truth enters selection.
    ties = tuple("ABCDEF")
    scores = {key: UnifiedScore(UNIFIED_PRODUCT_ID, value)
              for key, value in zip(ties, (-2.1, -0.7, -1.4, -1.2, -2.7, -0.9))}
    peer = dict(B="Level02", F="Level01", D="Level04")
    order = unified_hnlo_order(ties, scores)
    ledger = acquire(order, len(ties), 9, lambda model, key: peer[key], peer=IVL)
    ranking = rank_review(ties, ledger, "severity")
    queue = seal_queue(ranking, ledger, 2)
    return {"scope": "SYNTHETIC DEMO — NOT RESEARCH RESULT",
            "m_cap": ledger.cap, "m_used": ledger.used,
            "queried": [row.case for row in ledger.entries],
            "k_cap": queue.k_cap, "selected": list(queue.selected),
            "queue_sha256": queue.sha256}


if __name__ == "__main__":
    print(json.dumps(example(), indent=2, ensure_ascii=False))
