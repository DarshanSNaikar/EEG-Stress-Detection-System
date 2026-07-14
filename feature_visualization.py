import os

import matplotlib.pyplot as plt
import numpy as np

from features.extraction import FEATURE_ORDER
from train import build_training_dataset

OUTPUT_DIR = "visualizations"
FEATURES_TO_PLOT = ["mean", "std", "alpha_power", "beta_power", "relative_alpha", "relative_beta"]


def plot_feature_histograms(X, y, title_prefix="All Channels"):
    labels = ["Relax", "Stress"]
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for feature_name in FEATURES_TO_PLOT:
        if feature_name not in FEATURE_ORDER:
            continue

        feature_index = FEATURE_ORDER.index(feature_name)
        plt.figure(figsize=(8, 4))
        for class_label, label_name in enumerate(labels):
            values = X[y == class_label, feature_index]
            plt.hist(
                values,
                bins=30,
                alpha=0.6,
                label=f"{label_name} ({len(values)})",
                density=True,
            )

        plt.title(f"{title_prefix}: {feature_name} distribution")
        plt.xlabel(feature_name)
        plt.ylabel("Density")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"{title_prefix.replace(' ', '_')}_{feature_name}.png"))
        plt.close()


def plot_alpha_beta_scatter(X, y, title_prefix="All Channels"):
    alpha_idx = FEATURE_ORDER.index("alpha_power")
    beta_idx = FEATURE_ORDER.index("beta_power")
    plt.figure(figsize=(8, 6))
    for class_label, label_name in enumerate(["Relax", "Stress"]):
        subset = X[y == class_label]
        plt.scatter(
            subset[:, alpha_idx],
            subset[:, beta_idx],
            alpha=0.4,
            label=label_name,
            s=10,
        )

    plt.title(f"{title_prefix}: Alpha vs Beta power")
    plt.xlabel("Alpha power")
    plt.ylabel("Beta power")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"{title_prefix.replace(' ', '_')}_alpha_beta_scatter.png"))
    plt.close()


def main():
    print("Building feature dataset for visualization...")
    X, y = build_training_dataset(frontal_only=False)
    plot_feature_histograms(X, y, title_prefix="All Channels")
    plot_alpha_beta_scatter(X, y, title_prefix="All Channels")
    print(f"Saved visualizations to {OUTPUT_DIR}")

    X_f, y_f = build_training_dataset(frontal_only=True)
    plot_feature_histograms(X_f, y_f, title_prefix="Frontal Channels")
    plot_alpha_beta_scatter(X_f, y_f, title_prefix="Frontal Channels")
    print(f"Saved frontal visualizations to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
