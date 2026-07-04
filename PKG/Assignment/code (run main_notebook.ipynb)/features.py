import numpy as np
import librosa
import random
import torch
from torch.utils.data import Dataset
from scipy import signal as sp_signal

from config import SAMPLE_RATE, N_FFT, HOP_LENGTH, N_MFCC, MIN_WAV_DURATION


def extract_stft_features(file_list, labels, sr=SAMPLE_RATE):
    feature_vectors = []
    for fpath in file_list:
        wav, _ = librosa.load(fpath, sr=sr)
        wav = (wav - np.mean(wav)) / (np.std(wav) + 1e-10)

        freqs, times, spectrogram = sp_signal.spectrogram(
            wav, sr,
            window="hann",
            nperseg=int(0.02 * sr),
            noverlap=int(0.01 * sr),
            return_onesided=True,
        )
        feature_vectors.append(np.mean(spectrogram, axis=-1))

    return np.array(feature_vectors), np.array(labels)


def extract_mfcc_features(file_list, labels, sr=SAMPLE_RATE, n_mfcc=N_MFCC):
    feature_vectors = []
    for fpath in file_list:
        wav, _ = librosa.load(fpath, sr=sr)
        wav = (wav - np.mean(wav)) / (np.std(wav) + 1e-10)

        mfcc = librosa.feature.mfcc(
            y=wav, sr=sr, n_mfcc=n_mfcc,
            n_fft=int(0.02 * sr),
            hop_length=int(0.01 * sr),
        )
        feature_vectors.append(np.mean(mfcc, axis=-1))

    return np.array(feature_vectors), np.array(labels)


class SpeechDataset(Dataset):

    def __init__(
        self, file_list, labels,
        sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH,
        min_duration=MIN_WAV_DURATION, is_training=False,
    ):
        self.items = list(zip(file_list, labels))
        if is_training:
            random.shuffle(self.items)
        self.sr = sr
        self.n_fft = n_fft
        self.hop = hop_length
        self.segment_len = int(min_duration * sr)
        self.is_training = is_training

    def __len__(self):
        return len(self.items)

    def _load_segment(self, filepath):
        wav, _ = librosa.load(filepath, sr=self.sr)
        if len(wav) < self.segment_len:
            wav = np.pad(wav, (0, self.segment_len - len(wav)), mode="constant")
        if self.is_training:
            start = random.randint(0, len(wav) - self.segment_len)
        else:
            start = 0
        return wav[start : start + self.segment_len]

    def __getitem__(self, index):
        filepath, label = self.items[index]
        segment = self._load_segment(filepath)

        stft_result = librosa.stft(
            segment, n_fft=self.n_fft, hop_length=self.hop
        )
        log_mag = np.log(np.abs(stft_result) + 1e-8)

        return (
            torch.from_numpy(log_mag).float(),
            torch.tensor(label).long(),
            filepath,
        )
