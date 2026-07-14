import argparse
import sys
from datetime import datetime

from pylsl import StreamInlet, resolve_streams


def print_header():
    print("===================================")
    print("   EEG LSL STREAM TEST PROGRAM")
    print("===================================\n")


def describe_stream(stream, index):
    print(f"Stream {index + 1}")
    print(f"Name          : {stream.name()}")
    print(f"Type          : {stream.type()}")
    print(f"Channel Count : {stream.channel_count()}")
    print(f"Sampling Rate : {stream.nominal_srate()}")
    print(f"Source ID     : {stream.source_id() or 'Not provided'}")
    print("-----------------------------------")


def get_channel_names(stream):
    names = []
    channel = stream.desc().child("channels").child("channel")
    while not channel.empty():
        label = channel.child_value("label") or channel.child_value("name")
        names.append(label.strip() if label else f"Ch{len(names) + 1}")
        channel = channel.next_sibling()

    if len(names) != stream.channel_count():
        names = [f"Ch{i + 1}" for i in range(stream.channel_count())]
    return names


def resolve_available_streams(wait_time):
    print(f"Searching for available LSL streams for {wait_time:g} second(s)...\n")
    streams = resolve_streams(wait_time=wait_time)
    if streams:
        return streams

    print("No LSL streams found.")
    print("Please check:")
    print("1. EEG Studio is running")
    print("2. LSL streaming is enabled")
    print("3. EEG device is connected")
    return []


def choose_stream(streams, stream_type):
    if stream_type.lower() == "any":
        return streams
    return [stream for stream in streams if stream.type().lower() == stream_type.lower()]


def find_working_stream(streams, timeout):
    print("\nTesting streams for live samples...\n")
    for index, stream in enumerate(streams):
        print(f"Checking Stream {index + 1}: {stream.name()} ({stream.type()})")
        inlet = StreamInlet(stream)
        sample, timestamp = inlet.pull_sample(timeout=timeout)

        if sample is None:
            print(f"No sample received within {timeout:g} second(s).")
            print("-----------------------------------")
            continue

        print("Sample received successfully.")
        print("Timestamp:", timestamp)
        print("Sample:", sample)
        print("-----------------------------------")
        return stream

    print("\nLSL stream was found, but no samples were received.")
    print("Please check:")
    print("1. EEG Studio acquisition/recording is started")
    print("2. LSL streaming is enabled after acquisition starts")
    print("3. The EEG device is actively sending data")
    print("4. If there are duplicate Mitsar streams, stop and restart EEG Studio")
    return None


def print_samples(stream, sample_count, timeout, continuous):
    channel_names = get_channel_names(stream)
    inlet = StreamInlet(stream)
    received = 0

    print("\nConnecting to working stream...\n")
    print("Connection successful.")
    print(f"Channels: {', '.join(channel_names)}")
    print("Receiving live EEG data. Press Ctrl+C to stop.\n")

    try:
        while continuous or received < sample_count:
            sample, timestamp = inlet.pull_sample(timeout=timeout)

            if sample is None:
                print(f"No sample received in the last {timeout:g} second(s).")
                print("Check whether EEG Studio acquisition is still running.")
                print("-----------------------------------")
                continue

            received += 1
            clock = datetime.now().strftime("%H:%M:%S")
            formatted = ", ".join(
                f"{name}={value:.3f}" if isinstance(value, (int, float)) else f"{name}={value}"
                for name, value in zip(channel_names, sample)
            )
            print(f"{clock} | LSL timestamp={timestamp:.6f} | sample {received}")
            print(formatted)
            print("-----------------------------------")

    except KeyboardInterrupt:
        print("\nLSL stream stopped by user.")

    print("Program terminated successfully.")


def parse_args():
    parser = argparse.ArgumentParser(description="Test available LSL streams and print live EEG samples.")
    parser.add_argument("--type", default="EEG", help="Stream type to test, such as EEG, or Any.")
    parser.add_argument("--timeout", type=float, default=3.0, help="Seconds to wait for streams and samples.")
    parser.add_argument("--samples", type=int, default=20, help="Number of samples to print in finite mode.")
    parser.add_argument("--list-only", action="store_true", help="Only list streams; do not pull samples.")
    parser.add_argument("--continuous", action="store_true", help="Keep printing samples until Ctrl+C.")
    return parser.parse_args()


def main():
    args = parse_args()
    print_header()

    streams = resolve_available_streams(args.timeout)
    if not streams:
        return 1

    print("Available Streams:\n")
    for index, stream in enumerate(streams):
        describe_stream(stream, index)

    candidate_streams = choose_stream(streams, args.type)
    if not candidate_streams:
        print(f"\nNo streams matched type '{args.type}'. Use --type Any to test all streams.")
        return 1

    if args.list_only:
        return 0

    working_stream = find_working_stream(candidate_streams, args.timeout)
    if working_stream is None:
        return 1

    print_samples(working_stream, args.samples, args.timeout, args.continuous)
    return 0


if __name__ == "__main__":
    sys.exit(main())
