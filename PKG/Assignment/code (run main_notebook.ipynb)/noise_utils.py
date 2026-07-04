import os
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from tqdm import tqdm

from config import (
    NOISE_DIR, NOISE_TYPES, SNR_LEVELS, SAMPLE_RATE,
    GENERATED_NOISY_DIR, RANDOM_SEED, EPS,
)


def _locate_noise_file(noise_name):
    candidate = Path(NOISE_DIR) / f"{noise_name}.wav"
    if candidate.exists():
        return str(candidate)
    if Path(noise_name).exists():
        return str(noise_name)
    raise FileNotFoundError(
        f"Noise '{noise_name}' not found. Expected in '{NOISE_DIR}'."
    )


def _build_file_identifier(audio_path):
    parts = Path(audio_path).parts
    relevant = parts[-3:] if len(parts) >= 3 else parts
    return "__".join(relevant).replace(".wav", "")


def _select_noise_segment(noise_waveform, required_length, rng):
    if len(noise_waveform) < required_length:
        repeats = int(np.ceil(required_length / len(noise_waveform)))
        noise_waveform = np.tile(noise_waveform, repeats)

    max_offset = len(noise_waveform) - required_length
    offset = 0 if max_offset <= 0 else int(rng.integers(0, max_offset + 1))
    return noise_waveform[offset : offset + required_length]


def mix_at_snr(clean_signal, noise_signal, target_snr_db):
    clean = clean_signal.astype(np.float32)
    noise = noise_signal.astype(np.float32)

    power_clean = float(np.mean(clean ** 2)) + EPS
    power_noise = float(np.mean(noise ** 2)) + EPS

    snr_linear = 10.0 ** (target_snr_db / 10.0)
    gain = np.sqrt(power_clean / (snr_linear * power_noise))

    mixed = clean + gain * noise
    peak = np.max(np.abs(mixed))
    if peak > 1.0:
        mixed /= peak

    return mixed.astype(np.float32)


def _generate_noisy_files_for_split(
    clean_paths, labels, noise_waveform, noise_name,
    snr_levels, split_tag, output_root, sr, base_seed,
):
    result_paths, result_labels = [], []

    items = list(zip(clean_paths, labels))
    for idx, (cpath, lbl) in enumerate(
        tqdm(items, desc=f"{split_tag}-{noise_name}")
    ):
        speech, _ = librosa.load(cpath, sr=sr, mono=True)

        for snr_val in snr_levels:
            seed = base_seed + idx * 100 + int((snr_val + 20) * 10)
            rng = np.random.default_rng(seed)

            segment = _select_noise_segment(noise_waveform, len(speech), rng)
            noisy = mix_at_snr(speech, segment, snr_val)

            file_id = _build_file_identifier(cpath)
            out_dir = (
                Path(output_root) / noise_name / f"snr_{snr_val}dB" / split_tag
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{file_id}__{noise_name}__{snr_val}dB.wav"

            sf.write(str(out_path), noisy, sr)
            result_paths.append(str(out_path))
            result_labels.append(int(lbl))

    return np.array(result_paths), np.array(result_labels)


def create_noisy_dataset(
    train_files, test_files, train_labels, test_labels,
    noise_name, snr_levels=None, output_root=None,
    sr=SAMPLE_RATE, seed=RANDOM_SEED,
):
    snr_levels = snr_levels or SNR_LEVELS
    output_root = output_root or GENERATED_NOISY_DIR

    noise_path = _locate_noise_file(noise_name)
    noise_wav, _ = librosa.load(noise_path, sr=sr, mono=True)

    tr_files, tr_labels = _generate_noisy_files_for_split(
        train_files, train_labels, noise_wav, noise_name,
        snr_levels, "train", output_root, sr, seed,
    )
    te_files, te_labels = _generate_noisy_files_for_split(
        test_files, test_labels, noise_wav, noise_name,
        snr_levels, "test", output_root, sr, seed + 100000,
    )

    return {
        "all_files": np.concatenate([tr_files, te_files]),
        "train_files": tr_files,
        "test_files": te_files,
        "train_labels": tr_labels,
        "test_labels": te_labels,
    }


def create_all_noisy_datasets(
    train_files, test_files, train_labels, test_labels,
    noise_types=None, snr_levels=None, output_root=None,
    sr=SAMPLE_RATE, seed=RANDOM_SEED,
):
    noise_types = noise_types or NOISE_TYPES
    results = {}

    for k, ntype in enumerate(noise_types):
        results[ntype] = create_noisy_dataset(
            train_files, test_files, train_labels, test_labels,
            noise_name=ntype,
            snr_levels=snr_levels,
            output_root=output_root,
            sr=sr,
            seed=seed + 1000 * k,
        )

    return results
