import os
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from scipy.signal import fftconvolve
from tqdm import tqdm

from config import (
    RIR_DIR, RIR_FILENAMES, RIR_NAMES,
    SAMPLE_RATE, GENERATED_REVERB_DIR,
)


def _convolve_with_rir(speech, rir_waveform):
    reverbed = fftconvolve(speech, rir_waveform, mode="full")

    peak = np.max(np.abs(reverbed))
    if peak > 1.0:
        reverbed /= peak

    original_len = len(speech)
    if len(reverbed) > original_len:
        reverbed = reverbed[:original_len]
    elif len(reverbed) < original_len:
        reverbed = np.pad(reverbed, (0, original_len - len(reverbed)))

    return reverbed


def _apply_rir_to_file(clean_path, rir_waveform, output_path, sr=SAMPLE_RATE):
    output_path = Path(output_path)
    if output_path.exists():
        return str(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    speech, _ = librosa.load(str(clean_path), sr=sr, mono=True)
    reverbed = _convolve_with_rir(speech, rir_waveform)
    sf.write(str(output_path), reverbed, sr)
    return str(output_path)


def create_reverb_dataset(
    train_files, test_files, train_labels, test_labels,
    room_name, rir_dir=None, output_root=None, sr=SAMPLE_RATE,
):
    rir_dir = rir_dir or RIR_DIR
    output_root = output_root or GENERATED_REVERB_DIR

    rir_filename = RIR_FILENAMES[room_name]
    rir_path = Path(rir_dir) / rir_filename
    rir_wav, sr_rir = librosa.load(str(rir_path), sr=None, mono=True)
    if sr_rir != sr:
        rir_wav = librosa.resample(rir_wav, orig_sr=sr_rir, target_sr=sr)
    rir_wav = rir_wav / (np.abs(rir_wav).max() + 1e-8)

    root = Path(output_root) / room_name
    train_reverb, test_reverb = [], []

    for split_tag, files, out_list in [
        ("train", train_files, train_reverb),
        ("test",  test_files,  test_reverb),
    ]:
        split_dir = root / split_tag
        split_dir.mkdir(parents=True, exist_ok=True)
        for fpath in tqdm(list(files), desc=f"{room_name}-{split_tag}"):
            out_path = split_dir / Path(fpath).name
            out_list.append(_apply_rir_to_file(fpath, rir_wav, out_path, sr))

    tr_files = np.array(train_reverb)
    te_files = np.array(test_reverb)
    return {
        "all_files": np.concatenate([tr_files, te_files]),
        "train_files": tr_files,
        "test_files": te_files,
        "train_labels": train_labels,
        "test_labels": test_labels,
    }


def create_all_reverb_datasets(
    train_files, test_files, train_labels, test_labels,
    room_names=None, rir_dir=None, output_root=None, sr=SAMPLE_RATE,
):
    room_names = room_names or RIR_NAMES
    results = {}
    for rname in room_names:
        results[rname] = create_reverb_dataset(
            train_files, test_files, train_labels, test_labels,
            room_name=rname, rir_dir=rir_dir,
            output_root=output_root, sr=sr,
        )
    return results
