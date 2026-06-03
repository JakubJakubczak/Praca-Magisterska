import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from src.config import setup_logger
logger = setup_logger()


class VisualizationPipeline:
    def __init__(self, output_dir: Path = Path("outputs/plots")):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_pred_vs_true(self, y_true: np.ndarray, y_pred: np.ndarray):
        plt.figure(figsize=(10, 6))
        plt.scatter(y_true[:, 1], y_true[:, 0], c="green", s=8, label="Rzeczywiste")
        plt.scatter(y_pred[:, 1], y_pred[:, 0], c="red", s=8, alpha=0.6, label="Przewidziane")
        plt.xlabel("Dlugosc geograficzna")
        plt.ylabel("Szerokosc geograficzna")
        plt.title("Wspolrzedne przewidziane vs rzeczywiste")
        plt.legend()
        plt.grid(True)

        path = self.output_dir / "pred_vs_true.png"
        plt.savefig(path)
        logger.info(f"Saved scatter plot → {path}")
        plt.close()

    def plot_error_histogram(self, y_true: np.ndarray, y_pred: np.ndarray):
        errors = np.sqrt(((y_true - y_pred) ** 2).sum(axis=1))

        plt.figure(figsize=(10, 6))
        plt.hist(errors, bins=50, color="purple", alpha=0.7)
        plt.title("Rozklad bledu geolokalizacji")
        plt.xlabel("Blad euklidesowy (lat/lon)")
        plt.ylabel("Czestotliwosc")

        path = self.output_dir / "error_histogram.png"
        plt.savefig(path)
        logger.info(f"Saved error histogram → {path}")
        plt.close()

    def plot_training_curves(self, history):
        plt.figure(figsize=(12, 5))

        # Loss
        plt.subplot(1, 2, 1)
        plt.plot(history.history["loss"], label="Strata treningowa")
        plt.plot(history.history["val_loss"], label="Strata walidacyjna")
        plt.title("Krzywa straty")
        plt.xlabel("Epoka")
        plt.ylabel("Strata")
        plt.legend()
        plt.grid(True)

        # MAE
        plt.subplot(1, 2, 2)
        plt.plot(history.history["mean_absolute_error"], label="MAE trening")
        plt.plot(history.history["val_mean_absolute_error"], label="MAE walidacja")
        plt.title("Krzywa MAE")
        plt.xlabel("Epoka")
        plt.ylabel("Sredni blad bezwzgledny")
        plt.legend()
        plt.grid(True)

        path = self.output_dir / "training_curves.png"
        plt.savefig(path)
        logger.info(f"Saved training curves → {path}")
        plt.close()

    def run_all(self, y_true, y_pred, history):
        self.plot_pred_vs_true(y_true, y_pred)
        self.plot_error_histogram(y_true, y_pred)
        self.plot_training_curves(history)
