# PATH: metric/eer.py

import numpy as np

def eer(targets: np.ndarray,
        non_targets: np.ndarray) -> float:
    """
    Calculate the equal-error rate.

    :param targets: target scores, shape (n_ss,).
    :param non_targets: non-target scores, shape (n_ds,).
    :return: equal-error rate value.
    """

    targets = np.asarray(targets, dtype=float).ravel()
    non_targets = np.asarray(non_targets, dtype=float).ravel()

    thresholds = np.unique(np.concatenate((targets, non_targets)))

    far = np.array([np.mean(non_targets >= t) for t in thresholds])
    mr = np.array([np.mean(targets < t) for t in thresholds])

    half_min_far = 0.5 * np.min(far[far > 0])
    half_min_mr = 0.5 * np.min(mr[mr > 0])

    far = np.where(far == 0, half_min_far, far)
    mr = np.where(mr == 0, half_min_mr, mr)

    idx = np.where(far < mr)[0][0]

    eer = float(min(
        0.5 * (far[idx] + mr[idx]),
        0.5 * (far[idx - 1] + mr[idx - 1])
    ))

    return eer
