import argparse
import os

from preprocessing.edf_loader import load_edf, inspect_raw, get_eeg_channel_names


def inspect_edf_file(file_path):
    """Inspect and print metadata for an EDF file."""
    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' not found.")
        return

    try:
        raw = load_edf(file_path)
        metadata = inspect_raw(raw)
        eeg_channels = get_eeg_channel_names(raw)

        print(f"EDF File: {os.path.basename(file_path)}")
        print("-" * 40)
        print(f"Channels: {metadata['channels']}")
        print(f"EEG Channels: {eeg_channels}")
        print(f"Sampling Rate: {metadata['sampling_rate']} Hz")
        print(f"Duration: {metadata['duration_sec']:.1f} seconds")
        print(f"Total Samples: {int(metadata['duration_sec'] * metadata['sampling_rate'])}")

    except Exception as e:
        print(f"Error inspecting file: {e}")


def main():
    parser = argparse.ArgumentParser(description="Inspect EDF file metadata")
    parser.add_argument("file", help="Path to the EDF file to inspect")
    args = parser.parse_args()

    inspect_edf_file(args.file)


if __name__ == "__main__":
    main()
