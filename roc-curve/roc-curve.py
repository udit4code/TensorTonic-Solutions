import numpy as np


def roc_curve(y_true: list, y_score: list) -> dict:
    """
    Returns a dictionary with fpr, tpr, and thresholds as NumPy arrays.
    """
    # Step 1: Convert y_true and y_score to NumPy arrays
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_score_arr = np.asarray(y_score, dtype=np.float64)

    # Step 2: Sort samples by descending score
    desc_idx = np.argsort(-y_score_arr, kind="mergesort")
    y_true_sorted = y_true_arr[desc_idx] == 1.0
    y_score_sorted = y_score_arr[desc_idx]

    # Step 3: Total positives (P) and negatives (N)
    p = int(np.sum(y_true_sorted))
    n = int(np.sum(~y_true_sorted))

    # Cumulative true positives and false positives as threshold lowers
    tps_sorted = np.cumsum(y_true_sorted)
    fps_sorted = np.cumsum(~y_true_sorted)

    # Find the last index of each tied score group (unique scores in descending order)
    distinct_idx = np.flatnonzero(
        np.r_[np.diff(y_score_sorted) != 0, True]
    )

    thresholds = np.r_[np.inf, y_score_sorted[distinct_idx]]
    tp_vals = np.r_[0, tps_sorted[distinct_idx]]
    fp_vals = np.r_[0, fps_sorted[distinct_idx]]

    tpr = tp_vals / p if p > 0 else np.zeros_like(tp_vals, dtype=np.float64)
    fpr = fp_vals / n if n > 0 else np.zeros_like(fp_vals, dtype=np.float64)

    return {
        "fpr": np.asarray(fpr, dtype=np.float64),
        "tpr": np.asarray(tpr, dtype=np.float64),
        "thresholds": np.asarray(thresholds, dtype=np.float64),
    }