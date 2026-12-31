# PATH: metric/elub.py

import numpy as np

def elub(ss_llr: np.ndarray,
         ds_llr: np.ndarray,
         N_CLMR: float = 1,
         llr_threshold_step: float = 0.01) -> tuple:
    """
    Calculate the Empirical Lower and Upper Boundaries (ELUB) in described in Vergeer et al. (2016).

    reference:
    Vergeer, P., van Es, A., de Jongh, A., Alberink, I., & Stoel, R. (2016).
    Numerical likelihood ratios outputted by LR systems are often based on extrapolation: When to stop extrapolating?
    Science & Justice, 56(6), 482–491.
    https://doi.org/10.1016/j.scijus.2016.06.003

    :param ss_llr: same-source natural-log-likelihood-ratio outputs, with shape (n_ss, 1).
    :param ds_llr: different-source natural-log-likelihood-ratio outputs, with shape (n_ds, 1).
    :param N_CLMR: number of misleading values to add. Default: 1.
    :param llr_threshold_step: step size for thresholds in natural-log scale. Default: 0.01.

    :return elub_values: ELUB values.
    :return llr_thresholds: corresponding thresholds in natural-log scale.
    :return llr_lb: lower bound in natural-log scale.
    :return llr_ub: upper bound in natural-log scale.
    """

    ss_llr = np.sort(np.asarray(ss_llr, dtype=float).ravel())
    ds_llr = np.sort(np.asarray(ds_llr, dtype=float).ravel())

    n_ss = len(ss_llr)
    n_ds = len(ds_llr)

    llr_min = min(ss_llr[0], ds_llr[0])
    llr_max = max(ss_llr[-1], ds_llr[-1])

    n_steps = int(np.floor(
        (llr_max - llr_min) / llr_threshold_step + 1e-12
    ))

    llr_thresholds = (llr_min + llr_threshold_step * np.arange(n_steps + 1))
    lr_thresholds = np.exp(llr_thresholds)

    n_ss_less = np.searchsorted(ss_llr, llr_thresholds, side="right")
    n_ds_greater = n_ds - np.searchsorted(ds_llr, llr_thresholds, side="right")

    numerator = np.minimum(lr_thresholds, 1)

    denominator = (
        (N_CLMR + n_ss_less) / (N_CLMR + n_ss)
        + lr_thresholds * (N_CLMR + n_ds_greater) / (N_CLMR + n_ds)
    )

    elub_values = numerator / denominator

    valid = elub_values > 1

    if np.any(valid):
        llr_lb = llr_thresholds[valid].min()
        llr_ub = llr_thresholds[valid].max()
    else:
        llr_lb = 0.0
        llr_ub = 0.0

    return elub_values, llr_thresholds, llr_lb, llr_ub