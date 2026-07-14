import numpy as np
from scipy.signal import welch

BAND_DEFINITIONS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
}
FEATURE_ORDER = [
    "mean",
    "std",
    "variance",
    "rms",
    "delta_power",
    "theta_power",
    "alpha_power",
    "beta_power",
    "relative_alpha",
    "relative_beta",
    "theta_beta_ratio",
    "alpha_beta_ratio",
    "hjorth_activity",
    "hjorth_mobility",
    "hjorth_complexity",
]

FAST_FEATURE_ORDER = [
    "theta_power",
    "alpha_power",
    "beta_power",
    "relative_alpha",
    "relative_beta",
    "theta_beta_ratio",
    "alpha_beta_ratio",
]

XGB_FEATURE_ORDER = [
    "mean",
    "std",
    "rms",
    "alpha_power",
    "beta_power",
    "theta_power",
    "relative_alpha",
    "relative_beta",
    "theta_beta_ratio",
    "alpha_beta_ratio",
    "hjorth_activity",
    "hjorth_mobility",
    "hjorth_complexity",
]


def compute_band_power(window, sfreq, band):
    """Compute average band power for all channels in the window using Welch's method."""
    if window.size == 0:
        return 0.0

    nperseg = min(256, window.shape[-1])
    freqs, psd = welch(window, fs=sfreq, nperseg=nperseg, axis=-1)
    low, high = band
    band_mask = (freqs >= low) & (freqs <= high)
    if not np.any(band_mask):
        return 0.0

    band_power = np.trapezoid(psd[..., band_mask], freqs[band_mask], axis=-1)
    return float(np.mean(band_power))


def compute_rms(window):
    """Compute root mean square for the EEG window."""
    return float(np.sqrt(np.mean(window ** 2)))


def hjorth_parameters(window):
    """Compute Hjorth parameters for an EEG window."""
    signal = window.flatten()
    if signal.size == 0:
        return 0.0, 0.0, 0.0

    first_deriv = np.diff(signal)
    second_deriv = np.diff(first_deriv)

    activity = float(np.var(signal))
    mobility = float(np.sqrt(np.var(first_deriv) / activity)) if activity > 0 else 0.0
    complexity = (
        float(np.sqrt(np.var(second_deriv) / np.var(first_deriv)) / mobility)
        if mobility > 0 and np.var(first_deriv) > 0
        else 0.0
    )
    return activity, mobility, complexity


def extract_features(window, sfreq, bands=None):
    """Extract a feature dictionary from a single EEG window."""
    if bands is None:
        bands = BAND_DEFINITIONS

    mean_value = float(np.mean(window))
    std_value = float(np.std(window))
    variance_value = float(np.var(window))
    rms_value = compute_rms(window)

    delta_power = compute_band_power(window, sfreq, bands["delta"])
    theta_power = compute_band_power(window, sfreq, bands["theta"])
    alpha_power = compute_band_power(window, sfreq, bands["alpha"])
    beta_power = compute_band_power(window, sfreq, bands["beta"])

    total_power = delta_power + theta_power + alpha_power + beta_power
    relative_alpha = float(alpha_power / total_power) if total_power > 0 else 0.0
    relative_beta = float(beta_power / total_power) if total_power > 0 else 0.0
    theta_beta_ratio = float(theta_power / beta_power) if beta_power > 0 else 0.0
    alpha_beta_ratio = float(alpha_power / beta_power) if beta_power > 0 else 0.0

    hjorth_activity, hjorth_mobility, hjorth_complexity = hjorth_parameters(window)

    return {
        "mean": mean_value,
        "std": std_value,
        "variance": variance_value,
        "rms": rms_value,
        "delta_power": delta_power,
        "theta_power": theta_power,
        "alpha_power": alpha_power,
        "beta_power": beta_power,
        "relative_alpha": relative_alpha,
        "relative_beta": relative_beta,
        "theta_beta_ratio": theta_beta_ratio,
        "alpha_beta_ratio": alpha_beta_ratio,
        "hjorth_activity": hjorth_activity,
        "hjorth_mobility": hjorth_mobility,
        "hjorth_complexity": hjorth_complexity,
    }


def build_feature_vector(window, sfreq, bands=None):
    """Convert a feature dictionary into a fixed-length vector."""
    features = extract_features(window, sfreq, bands=bands)
    return [features[name] for name in FEATURE_ORDER]


def extract_fast_features(window, sfreq):
    """Extract the compact feature set used by the fast DEAP realtime model."""
    mean_value = float(np.mean(window))
    std_value = float(np.std(window))
    rms_value = compute_rms(window)

    theta_power = compute_band_power(window, sfreq, BAND_DEFINITIONS["theta"])
    alpha_power = compute_band_power(window, sfreq, BAND_DEFINITIONS["alpha"])
    beta_power = compute_band_power(window, sfreq, BAND_DEFINITIONS["beta"])
    total_power = theta_power + alpha_power + beta_power

    relative_alpha = float(alpha_power / total_power) if total_power > 0 else 0.0
    relative_beta = float(beta_power / total_power) if total_power > 0 else 0.0
    theta_beta_ratio = float(theta_power / beta_power) if beta_power > 0 else 0.0
    alpha_beta_ratio = float(alpha_power / beta_power) if beta_power > 0 else 0.0

    return {
        "mean": mean_value,
        "std": std_value,
        "rms": rms_value,
        "theta_power": theta_power,
        "alpha_power": alpha_power,
        "beta_power": beta_power,
        "relative_alpha": relative_alpha,
        "relative_beta": relative_beta,
        "theta_beta_ratio": theta_beta_ratio,
        "alpha_beta_ratio": alpha_beta_ratio,
    }


def build_fast_feature_vector(window, sfreq):
    """Convert the compact fast-model feature dictionary into model order."""
    features = extract_fast_features(window, sfreq)
    return [features[name] for name in FAST_FEATURE_ORDER]


def build_xgb_feature_vector(window, sfreq, bands=None):
    """Extract full feature set required by XGBoost stress model."""
    features = extract_features(window, sfreq, bands=bands)
    return [features[name] for name in XGB_FEATURE_ORDER]
