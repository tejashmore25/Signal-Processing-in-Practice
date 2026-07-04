import numpy as np
import librosa
import pandas as pd
from scipy.signal import hilbert, resample, welch
from tqdm import tqdm
from pathlib import Path

from config import SAMPLE_RATE, EPS


def _align_lengths(reference, degraded):
    n = min(len(reference), len(degraded))
    if n <= 0:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
    return reference[:n].astype(np.float32), degraded[:n].astype(np.float32)


def compute_snr(clean, enhanced):
    clean, enhanced = _align_lengths(clean, enhanced)
    if len(clean) == 0:
        return np.nan
    signal_power = np.sum(clean ** 2) + EPS
    noise_power = np.sum((clean - enhanced) ** 2) + EPS
    return float(10 * np.log10(signal_power / noise_power))


def compute_segmental_snr(clean, enhanced, sr=SAMPLE_RATE,
                          frame_ms=30, overlap=0.75):
    clean, enhanced = _align_lengths(clean, enhanced)
    if len(clean) == 0:
        return np.nan

    frame_len = int(frame_ms * sr / 1000)
    hop = max(1, int(frame_len * (1 - overlap)))
    if len(clean) < frame_len:
        return compute_snr(clean, enhanced)

    segment_values = []
    for start in range(0, len(clean) - frame_len + 1, hop):
        c = clean[start : start + frame_len]
        e = enhanced[start : start + frame_len]
        sig_p = np.sum(c ** 2) + EPS
        noise_p = np.sum((c - e) ** 2) + EPS
        seg_snr = np.clip(10 * np.log10(sig_p / noise_p), -10.0, 35.0)
        segment_values.append(seg_snr)

    return float(np.mean(segment_values)) if segment_values else np.nan


def compute_srmr_proxy(enhanced, sr=SAMPLE_RATE):
    if len(enhanced) == 0:
        return np.nan
    envelope = np.abs(hilbert(enhanced.astype(np.float32)))
    envelope = envelope - np.mean(envelope)
    env_peak = np.max(np.abs(envelope))
    if env_peak > 0:
        envelope /= (env_peak + EPS)

    target_fs = 100
    n_out = max(64, int(len(envelope) * target_fs / sr))
    downsampled = resample(envelope, n_out)
    freqs, psd = welch(downsampled, fs=target_fs,
                       nperseg=min(256, len(downsampled)))

    low_band = np.sum(psd[(freqs >= 4) & (freqs < 20)])
    high_band = np.sum(psd[(freqs >= 20) & (freqs <= 80)])
    return float(low_band / (high_band + EPS))


def compute_pesq_score(clean, enhanced, sr=SAMPLE_RATE):
    try:
        from pesq import pesq
        return float(pesq(sr, clean, enhanced, "wb"))
    except Exception:
        return np.nan


def compute_stoi_score(clean, enhanced, sr=SAMPLE_RATE):
    try:
        from pystoi import stoi
        return float(stoi(clean, enhanced, sr, extended=False))
    except Exception:
        return np.nan


def evaluate_audio_quality(clean_wav, processed_wav, sr=SAMPLE_RATE):
    clean_wav, processed_wav = _align_lengths(clean_wav, processed_wav)
    if len(clean_wav) == 0:
        return {k: np.nan for k in ["PESQ", "SNR", "SSNR", "STOI", "SRMR"]}

    return {
        "PESQ": compute_pesq_score(clean_wav, processed_wav, sr),
        "SNR":  compute_snr(clean_wav, processed_wav),
        "SSNR": compute_segmental_snr(clean_wav, processed_wav, sr),
        "STOI": compute_stoi_score(clean_wav, processed_wav, sr),
        "SRMR": compute_srmr_proxy(processed_wav, sr),
    }


def evaluate_quality_from_files(clean_path, processed_path, sr=SAMPLE_RATE):
    clean, _ = librosa.load(clean_path, sr=sr, mono=True)
    processed, _ = librosa.load(processed_path, sr=sr, mono=True)
    return evaluate_audio_quality(clean, processed, sr)


def evaluate_paired_file_lists(clean_files, processed_files, sr=SAMPLE_RATE):
    if len(clean_files) != len(processed_files):
        raise ValueError("File list length mismatch")

    rows = []
    for cpath, ppath in tqdm(
        list(zip(clean_files, processed_files)), desc="Evaluating quality"
    ):
        metrics = evaluate_quality_from_files(cpath, ppath, sr)
        rows.append({"clean": cpath, "processed": ppath, **metrics})

    df = pd.DataFrame(rows)
    metric_keys = ["PESQ", "SNR", "SSNR", "STOI", "SRMR"]
    avg = df[metric_keys].mean(numeric_only=True).to_dict() if len(df) else {}
    return df, avg


def _file_id_from_path(audio_path):
    stem = Path(audio_path).stem
    parts = stem.rsplit("__", 2)
    return parts[0] if len(parts) == 3 else stem


def _clean_id_from_path(clean_path):
    p = Path(clean_path)
    parts = p.parts[-3:] if len(p.parts) >= 3 else p.parts
    return "__".join(parts).replace(".wav", "")


def evaluate_with_clean_pool(
    clean_files, denoised_files, sr=SAMPLE_RATE,
):
    lookup = {}
    for cp in clean_files:
        try:
            cid = _clean_id_from_path(cp)
        except Exception:
            cid = Path(cp).stem
        lookup[cid] = cp

    rows, unmatched = [], []
    for dpath in tqdm(denoised_files, desc="Matching & evaluating"):
        fid = _file_id_from_path(dpath)
        cpath = lookup.get(fid)
        if cpath is None:
            unmatched.append(dpath)
            continue
        metrics = evaluate_quality_from_files(cpath, dpath, sr)
        rows.append({"file_id": fid, "clean": cpath, "denoised": dpath, **metrics})

    df = pd.DataFrame(rows)
    metric_keys = ["PESQ", "SNR", "SSNR", "STOI", "SRMR"]
    avg = df[metric_keys].mean(numeric_only=True).to_dict() if len(df) else {}
    return df, avg, unmatched
