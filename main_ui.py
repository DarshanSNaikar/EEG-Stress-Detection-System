import os
import tkinter as tk
from tkinter import filedialog, messagebox

from ui.prediction_ui import PredictionApp


def main():
    root = tk.Tk()
    root.title("EEG Stress Detection")
    root.geometry("420x260")
    root.resizable(False, False)

    app = PredictionApp(root)
    app.pack(fill="both", expand=True)

    root.mainloop()


if __name__ == "__main__":
    main()
