import numpy as np


def preprocess_raw(raw, l_freq=1.0, h_freq=40.0, notch_freqs=(50.0, 60.0)):
    """Apply minimal EEG preprocessing to an MNE Raw object.

    This includes notch filtering and bandpass filtering on all EEG channels.
    """
    raw_eeg = raw.copy().pick_types(eeg=True, meg=False, stim=False)

    # Notch filter to remove line noise at 50 Hz and 60 Hz if present.
    raw_eeg.notch_filter(freqs=notch_freqs, picks="eeg", verbose=False)

    # Bandpass filter between l_freq and h_freq.
    raw_eeg.filter(l_freq, h_freq, picks="eeg", fir_design="firwin", verbose=False)
    return raw_eeg


def normalize_window(window):
    """Optionally normalize a window using channel-wise z-score."""
    mean = np.mean(window, axis=1, keepdims=True)
    std = np.std(window, axis=1, keepdims=True)
    std[std == 0] = 1.0
    return (window - mean) / std
