"""Mock LSL EEG Stream – simulates frontal EEG data at 128 Hz.

This script broadcasts a realistic mock EEG signal over LSL so that
realtime.py can run and generate predictions without physical hardware.

Channel order matches DEAP frontal channel order used by both models:
  Fp1, Fp2, F3, F4, Fz  (5 channels)

Run alongside realtime.py and web_app/app.py for a full demo.
"""

import math
import random
import time

from pylsl import StreamInfo, StreamOutlet

SFREQ = 128          # Hz – matches DEAP preprocessed rate
N_CHANNELS = 5
CHANNEL_NAMES = ["Fp1", "Fp2", "F3", "F4", "Fz"]

# Phase offsets give each channel a slightly different look
PHASE_OFFSETS = [0.0, 0.3, 0.7, 1.1, 1.5]


def simulate_eeg(t, stress_level=0.5):
    """
    Generate a single EEG sample for 5 frontal channels.

    stress_level: 0.0 = very relaxed, 1.0 = highly stressed.
      - Relaxed: strong alpha (10 Hz), weak beta
      - Stressed: suppressed alpha, elevated beta (20 Hz), elevated theta (6 Hz)
    """
    samples = []
    for i, phase in enumerate(PHASE_OFFSETS):
        # Alpha component (8–12 Hz) – suppressed under stress
        alpha_amp = 25.0 * (1.0 - 0.75 * stress_level)
        alpha = alpha_amp * math.sin(2 * math.pi * 10 * t + phase)

        # Beta component (13–30 Hz) – elevated under stress
        beta_amp = 5.0 + 35.0 * stress_level
        beta = beta_amp * math.sin(2 * math.pi * 20 * t + phase * 1.3)

        # Theta component (4–8 Hz) – elevated under stress
        theta_amp = 8.0 + 18.0 * stress_level
        theta = theta_amp * math.sin(2 * math.pi * 6 * t + phase * 0.8)

        # Delta (baseline drift)
        delta = 10.0 * math.sin(2 * math.pi * 1.5 * t + phase * 0.4)

        # Gaussian noise
        noise = random.gauss(0, 2.5)

        # Combine all bands – values in microvolts
        value = alpha + beta + theta + delta + noise
        samples.append(value)

    return samples


def main():
    print("=== Mock EEG LSL Stream ===")
    print(f"Channels : {CHANNEL_NAMES}")
    print(f"Rate     : {SFREQ} Hz")
    print("Streaming... Press Ctrl+C to stop.\n")

    # Create LSL stream info (type=EEG so realtime.py finds it)
    info = StreamInfo(
        name="MockEEG",
        type="EEG",
        channel_count=N_CHANNELS,
        nominal_srate=SFREQ,
        channel_format="float32",
        source_id="mock_eeg_001",
    )

    # Add channel names to the stream description
    chns = info.desc().append_child("channels")
    for name in CHANNEL_NAMES:
        ch = chns.append_child("channel")
        ch.append_child_value("label", name)
        ch.append_child_value("type", "EEG")
        ch.append_child_value("unit", "microvolts")

    outlet = StreamOutlet(info)
    print("LSL outlet created. Waiting for a consumer (realtime.py)…\n")

    interval = 1.0 / SFREQ
    t = 0.0
    cycle_sec = 40          # seconds per stress cycle
    tick = 0

    try:
        while True:
            # Oscillate stress_level between 0.1 and 0.95 over time
            # so the dashboard shows changing predictions
            stress = 0.5 + 0.45 * math.sin(2 * math.pi * t / cycle_sec)

            sample = simulate_eeg(t, stress_level=stress)
            outlet.push_sample(sample)

            t += interval
            tick += 1
            if tick % (SFREQ * 5) == 0:  # log every 5 s
                print(f"t={t:7.1f}s  stress={stress:.2f}  "
                      f"sample[0]={sample[0]:+7.2f} µV")

            time.sleep(interval)

    except KeyboardInterrupt:
        print("\nMock stream stopped.")


if __name__ == "__main__":
    main()
