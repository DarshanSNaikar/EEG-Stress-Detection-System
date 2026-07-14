import csv
import glob
import os

from predict import predict_file

DATASET_DIR = "dataset"
RESULTS_FILE = "batch_predictions.csv"


def batch_predict(dataset_dir=DATASET_DIR, results_file=RESULTS_FILE):
    """Run predictions on all EDF files in the dataset directory."""
    file_paths = sorted(glob.glob(os.path.join(dataset_dir, "stress", "*.edf")))
    if len(file_paths) == 0:
        print(f"No EDF files found in '{dataset_dir}/stress'. Place EDF files there.")
        return

    results = []
    for file_path in file_paths:
        try:
            label, confidence, label_name = predict_file(file_path)
            results.append({
                "file": os.path.basename(file_path),
                "prediction": label_name,
                "label_id": label,
                "confidence": confidence
            })
            print(f"{os.path.basename(file_path)}: {label_name} ({confidence:.3f})")
        except Exception as e:
            print(f"Error predicting {os.path.basename(file_path)}: {e}")
            results.append({
                "file": os.path.basename(file_path),
                "prediction": "Error",
                "label_id": -1,
                "confidence": 0.0
            })

    # Save to CSV
    with open(results_file, "w", newline="") as csvfile:
        fieldnames = ["file", "prediction", "label_id", "confidence"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {results_file}")


if __name__ == "__main__":
    batch_predict()
