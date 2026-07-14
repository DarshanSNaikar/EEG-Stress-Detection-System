def cut_segment(data, sfreq, start_sec, stop_sec):
    """Return a data segment from a multi-channel EEG array."""
    start_idx = int(start_sec * sfreq)
    stop_idx = int(stop_sec * sfreq)
    return data[:, start_idx:stop_idx]


def create_labeled_segments(
    raw,
    relax_segment=(0, 120),
    stress_segment=(120, 300),
    equal_duration=True,
):
    """Generate relax and stress segments from a preprocessed Raw object."""
    eeg_data = raw.get_data(picks="eeg")
    sfreq = raw.info["sfreq"]

    segments = []
    labels = []

    relax_data = cut_segment(eeg_data, sfreq, relax_segment[0], relax_segment[1])
    if relax_data.shape[1] > 0:
        segments.append(relax_data)
        labels.append(0)

    stress_start, stress_stop = stress_segment
    if equal_duration:
        relax_duration = relax_segment[1] - relax_segment[0]
        stress_stop = stress_start + relax_duration

    stress_data = cut_segment(eeg_data, sfreq, stress_start, stress_stop)
    if stress_data.shape[1] > 0:
        segments.append(stress_data)
        labels.append(1)

    return segments, labels, sfreq
