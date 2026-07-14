def window_data(data, sfreq, window_sec=4, overlap=0.5):
    """Split a segment into overlapping windows."""
    if data.size == 0:
        return []

    window_size = int(window_sec * sfreq)
    step_size = int(window_size * (1.0 - overlap))
    if window_size <= 0:
        raise ValueError("Window size must be positive.")
    if step_size <= 0:
        step_size = window_size

    windows = []
    start = 0
    total_samples = data.shape[1]

    while start + window_size <= total_samples:
        window = data[:, start : start + window_size]
        windows.append(window)
        start += step_size

    return windows
