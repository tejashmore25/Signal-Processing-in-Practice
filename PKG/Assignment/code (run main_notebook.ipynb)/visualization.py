import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
import librosa.display
from pathlib import Path
from scipy import signal as sp_signal

from config import SAMPLE_RATE

PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)


def plot_confusion_heatmap(
    cm, title="Confusion Matrix", accuracy=None,
    class_names=("Dysarthric", "Healthy"), figsize=(5, 4),
    save_path=None,
):
    plt.figure(figsize=figsize)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    display_title = title
    if accuracy is not None:
        display_title += f" (Acc: {accuracy:.2%})"
    plt.title(display_title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_spectrogram(
    wav, sr=SAMPLE_RATE, title="Spectrogram",
    window="hann", win_ms=5, hop_ms=2.5, n_fft=1024,
    figsize=(10, 3), save_path=None,
):
    nperseg = int(win_ms / 1000 * sr)
    noverlap = int(hop_ms / 1000 * sr)
    freqs, times, sxx = sp_signal.spectrogram(
        wav, sr, window=window,
        nperseg=nperseg, noverlap=noverlap,
        nfft=n_fft, return_onesided=True,
    )

    plt.figure(figsize=figsize)
    plt.pcolormesh(times, freqs, np.log(sxx + 1e-10))
    plt.title(title)
    plt.ylabel("Frequency [Hz]")
    plt.xlabel("Time [sec]")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def _compute_log_spectrogram(filepath, sr=SAMPLE_RATE, trim_samples=None):
    wav, _ = librosa.load(str(filepath), sr=sr, mono=True)
    if trim_samples is not None:
        wav = wav[:trim_samples]
    magnitude = np.abs(librosa.stft(wav, n_fft=512, hop_length=128))
    return librosa.amplitude_to_db(magnitude, ref=np.max)


def plot_denoising_comparison(
    clean_path, noise_path, noisy_path,
    denoised_paths, denoised_labels,
    speaker_label="Speaker", sr=SAMPLE_RATE,
    save_path=None,
):
    ref_wav, _ = librosa.load(str(clean_path), sr=sr, mono=True)
    n_samples = len(ref_wav)

    panels = [
        ("Clean Speech", clean_path, None),
        ("Noise Signal", noise_path, n_samples),
        ("Noisy Speech", noisy_path, None),
    ]
    for lbl, dpath in zip(denoised_labels, denoised_paths):
        panels.append((lbl, dpath, None))

    nrows = 2
    ncols = 3
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 7),
                             constrained_layout=True)
    fig.suptitle(
        f"Log-Magnitude Spectrogram — {speaker_label}",
        fontsize=13, fontweight="bold",
    )

    last_img = None
    for idx, (label, path, trim) in enumerate(panels):
        if idx >= nrows * ncols:
            break
        row, col = divmod(idx, ncols)
        ax = axes[row, col]
        try:
            s_db = _compute_log_spectrogram(path, sr, trim)
            last_img = librosa.display.specshow(
                s_db, sr=sr, hop_length=128,
                x_axis="time", y_axis="hz",
                ax=ax, cmap="magma", vmin=-60, vmax=0,
            )
            ax.set_ylim(0, 4000)
        except Exception as exc:
            ax.text(0.5, 0.5, f"Error:\n{exc}",
                    ha="center", va="center",
                    transform=ax.transAxes, fontsize=8, color="red")
        ax.set_title(label, fontsize=10)
        if col > 0:
            ax.set_ylabel("")
        if row == 0:
            ax.set_xlabel("")

    if last_img is not None:
        fig.colorbar(last_img, ax=axes[:, -1], shrink=0.85, pad=0.02, label="dB")

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_reverb_comparison(
    clean_path, rooms_config, speaker_label="Speaker",
    sr=SAMPLE_RATE, save_path=None,
):
    col_titles = ["Clean Speech", "RIR", "Reverberated", "VoiceFixer\nDereverbed"]
    n_rooms = len(rooms_config)

    fig, axes = plt.subplots(n_rooms, 4, figsize=(16, 3.5 * n_rooms),
                             constrained_layout=True)
    if n_rooms == 1:
        axes = axes[np.newaxis, :]
    fig.suptitle(
        f"Reverberation & Dereverberation — {speaker_label}",
        fontsize=13, fontweight="bold",
    )

    last_img = None
    for row_idx, room in enumerate(rooms_config):
        paths = [clean_path, room["rir_path"],
                 room["reverb_path"], room["dereverb_path"]]

        for col_idx, path in enumerate(paths):
            ax = axes[row_idx, col_idx]
            try:
                s_db = _compute_log_spectrogram(path, sr)
                last_img = librosa.display.specshow(
                    s_db, sr=sr, hop_length=128,
                    x_axis="time", y_axis="hz",
                    ax=ax, cmap="magma", vmin=-60, vmax=0,
                )
                ax.set_ylim(0, 4000)
            except Exception as exc:
                ax.text(0.5, 0.5, f"Error:\n{exc}",
                        ha="center", va="center",
                        transform=ax.transAxes, fontsize=8, color="red")

            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(f"{room['label']}\nFrequency (Hz)", fontsize=8)
            else:
                ax.set_ylabel("")
            if row_idx < n_rooms - 1:
                ax.set_xlabel("")

    if last_img is not None:
        fig.colorbar(last_img, ax=axes[:, -1], shrink=0.85, pad=0.02, label="dB")

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
