import mne


def load_edf(file_path, preload=True):
    """Load an EDF file and return an MNE Raw object."""
    raw = mne.io.read_raw_edf(file_path, preload=preload, verbose=False)
    return raw


def inspect_raw(raw):
    """Return basic recording metadata from an EDF raw object."""
    return {
        "channels": raw.ch_names,
        "sampling_rate": raw.info["sfreq"],
        "duration_sec": raw.n_times / raw.info["sfreq"],
    }


def get_eeg_channel_names(raw):
    """Return available EEG channel names in the recording."""
    picks = mne.pick_types(raw.info, eeg=True, meg=False, stim=False, exclude="bads")
    return [raw.ch_names[idx] for idx in picks]
