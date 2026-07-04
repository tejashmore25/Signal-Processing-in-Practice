import os
import numpy as np
import librosa
import soundfile as sf
import torch
from pathlib import Path
from tqdm import tqdm

from config import (
    DEVICE, SAMPLE_RATE, GENERATED_DENOISED_DIR, EPS,
    ALL_DENOISERS, CLASSICAL_DENOISERS,
)
from denoisers import apply_classical_denoiser

_fb_model = None
_vf_model = None


def get_facebook_model():
    global _fb_model
    if _fb_model is None:
        from denoiser import pretrained
        _fb_model = pretrained.dns64()
        _fb_model.eval()
        _fb_model.to(DEVICE)
        print(f"  Facebook DNS64 loaded on {DEVICE}")
    return _fb_model


def get_voicefixer_model():
    global _vf_model
    if _vf_model is None:
        from voicefixer import VoiceFixer
        _vf_model = VoiceFixer()
        try:
            _vf_model.model = _vf_model.model.to(DEVICE)
            print(f"  VoiceFixer loaded on {DEVICE}")
        except Exception as exc:
            print(f"  VoiceFixer staying on CPU: {exc}")
    return _vf_model


def _load_audio_tensor(file_path, target_sr=SAMPLE_RATE):
    wav, sr = librosa.load(str(file_path), sr=target_sr, mono=True)
    tensor = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0)
    return tensor.to(DEVICE), target_sr


def denoise_with_facebook(input_path, output_path):
    model = get_facebook_model()
    wav, sr = _load_audio_tensor(input_path)
    with torch.no_grad():
        enhanced = model(wav)
    enhanced_np = enhanced.squeeze().cpu().numpy()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    sf.write(str(output_path), enhanced_np, sr)


def restore_with_voicefixer(input_path, output_path, mode=0):
    vf = get_voicefixer_model()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    vf.restore(input=str(input_path), output=str(output_path), mode=mode)


def _resolve_method(name):
    key = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "spectral_subtraction": "spectral_subtraction",
        "spectralsubtraction": "spectral_subtraction",
        "wiener": "wiener",
        "wiener_filter": "wiener",
        "mmse": "mmse",
        "facebook": "facebook",
        "facebook_denoiser": "facebook",
        "dns64": "facebook",
        "voicefixer": "voicefixer",
        "voice_fixer": "voicefixer",
    }
    if key not in aliases:
        raise ValueError(f"Unknown denoiser '{name}'. Choose from: {ALL_DENOISERS}")
    return aliases[key]


def denoise_single_file(noisy_path, output_path, method, sr=SAMPLE_RATE):
    method = _resolve_method(method)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if method in CLASSICAL_DENOISERS:
        noisy, _ = librosa.load(noisy_path, sr=sr, mono=True)
        denoised = apply_classical_denoiser(noisy, sr, method)
        sf.write(str(output_path), denoised, sr)
        return str(output_path)

    if method == "facebook":
        denoise_with_facebook(str(noisy_path), str(output_path))
        actual = output_path.parent / Path(noisy_path).name
        if actual.exists() and actual != output_path:
            return str(actual)
        return str(output_path)

    if method == "voicefixer":
        restore_with_voicefixer(str(noisy_path), str(output_path), mode=0)
        return str(output_path)


def denoise_file_list(
    noisy_files, method, output_dir=None, split="train", sr=SAMPLE_RATE,
):
    method = _resolve_method(method)
    out_root = Path(output_dir or GENERATED_DENOISED_DIR) / method / split
    out_root.mkdir(parents=True, exist_ok=True)

    denoised_paths = []
    for fpath in tqdm(list(noisy_files), desc=f"{split}-{method}"):
        out_path = out_root / Path(fpath).name
        result = denoise_single_file(fpath, out_path, method, sr)
        denoised_paths.append(result)

    return np.array(denoised_paths)


def build_denoised_dataset(
    train_noisy, test_noisy,
    train_labels=None, test_labels=None,
    method="wiener", output_root=None, sr=SAMPLE_RATE,
):
    method = _resolve_method(method)
    output_root = output_root or GENERATED_DENOISED_DIR

    tr_den = denoise_file_list(train_noisy, method, output_root, "train", sr)
    te_den = denoise_file_list(test_noisy, method, output_root, "test", sr)

    return {
        "all_files": np.concatenate([tr_den, te_den]),
        "train_files": tr_den,
        "test_files": te_den,
        "train_labels": train_labels,
        "test_labels": test_labels,
    }
