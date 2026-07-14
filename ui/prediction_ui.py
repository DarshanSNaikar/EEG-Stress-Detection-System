import os
import tkinter as tk
from tkinter import filedialog, messagebox

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from predict import predict_file


def format_confidence(confidence):
    return f"{confidence * 100:.1f}%"


class PredictionApp(tk.Frame):
    def __init__(self, master=None):
        super().__init__(master)
        self.master = master
        self.selected_file = None
        self.raw = None  # Store the loaded raw data for plotting
        self.create_widgets()

    def create_widgets(self):
        self.file_label = tk.Label(self, text="Selected EDF file:")
        self.file_label.pack(pady=(12, 2))

        self.file_path = tk.Label(self, text="No file selected", fg="blue")
        self.file_path.pack(pady=(0, 10))

        self.select_button = tk.Button(self, text="Select EDF File", command=self.select_file)
        self.select_button.pack(padx=10, pady=4, fill="x")

        self.predict_button = tk.Button(self, text="Start Prediction", command=self.run_prediction)
        self.predict_button.pack(padx=10, pady=4, fill="x")

        self.status_label = tk.Label(self, text="Status: Waiting for a file.", fg="gray")
        self.status_label.pack(pady=(10, 4))

        self.result_label = tk.Label(self, text="Prediction: N/A", font=(None, 12, "bold"))
        self.result_label.pack(pady=(8, 2))

        self.confidence_label = tk.Label(self, text="Confidence: N/A")
        self.confidence_label.pack(pady=(0, 10))

        self.plot_button = tk.Button(self, text="Plot EEG Channel", command=self.plot_channel)
        self.plot_button.pack(padx=10, pady=4, fill="x")

        # Matplotlib figure for plotting
        self.figure = plt.Figure(figsize=(5, 3), dpi=100)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def select_file(self):
        from preprocessing.edf_loader import load_edf

        file_path = filedialog.askopenfilename(
            title="Select EDF file",
            filetypes=[("EDF files", "*.edf"), ("All files", "*")],
        )
        if file_path:
            self.selected_file = file_path
            self.file_path.configure(text=file_path)
            self.status_label.configure(text="Status: EDF file selected.", fg="green")
            self.result_label.configure(text="Prediction: N/A")
            self.confidence_label.configure(text="Confidence: N/A")

            # Load raw data for plotting
            try:
                self.raw = load_edf(file_path)
                self.plot_button.config(state="normal")
            except Exception as e:
                messagebox.showerror("Load Error", f"Failed to load EDF: {e}")
                self.raw = None
                self.plot_button.config(state="disabled")

    def plot_channel(self):
        if self.raw is None:
            messagebox.showwarning("No Data", "Please select an EDF file first.")
            return

        # Plot the first EEG channel for the first 10 seconds
        eeg_channels = [ch for ch in self.raw.ch_names if ch.upper().startswith(('F', 'C', 'P', 'O'))]  # Common EEG channels
        if not eeg_channels:
            eeg_channels = self.raw.ch_names[:1]  # Fallback to first channel

        channel = eeg_channels[0]
        data = self.raw.get_data(picks=[channel])[0]
        sfreq = self.raw.info['sfreq']
        time = [i / sfreq for i in range(len(data))]

        # Plot first 10 seconds
        max_samples = int(10 * sfreq)
        self.ax.clear()
        self.ax.plot(time[:max_samples], data[:max_samples])
        self.ax.set_title(f"EEG Channel: {channel} (First 10 sec)")
        self.ax.set_xlabel("Time (s)")
        self.ax.set_ylabel("Amplitude (µV)")
        self.canvas.draw()

    def run_prediction(self):
        if not self.selected_file:
            messagebox.showwarning("No file selected", "Please select an EDF file first.")
            return

        try:
            self.status_label.configure(text="Status: Running prediction...", fg="orange")
            self.master.update_idletasks()

            label_id, confidence, label_name = predict_file(self.selected_file)
            self.result_label.configure(text=f"Prediction: {label_name} ({label_id})")
            self.confidence_label.configure(text=f"Confidence: {format_confidence(confidence)}")
            self.status_label.configure(text="Status: Prediction complete.", fg="green")
        except Exception as exc:
            self.status_label.configure(text="Status: Error during prediction.", fg="red")
            messagebox.showerror("Prediction Error", str(exc))
