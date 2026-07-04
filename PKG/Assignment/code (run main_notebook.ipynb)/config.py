import os
import torch

BASE_DIR = "data"
NOISE_DIR = os.path.join("Noises&RIR", "Noises")
RIR_DIR = os.path.join("Noises&RIR", "RIR")
MODEL_DIR = "model"
GENERATED_NOISY_DIR = "Generated_Noisy"
GENERATED_DENOISED_DIR = "Generated_Denoised"
GENERATED_REVERB_DIR = "Generated_Reverb"
GENERATED_DEREVERB_DIR = "Generated_Dereverbed"

SAMPLE_RATE = 16000
MIN_WAV_DURATION = 2.0

DATASET_SUBSETS = [
    ("F_Con", "wav_arrayMic_FC01S01", 1),
    ("F_Con", "wav_arrayMic_FC02S02", 1),
    ("F_Dys", "wav_arrayMic_F01",     0),
    ("F_Dys", "wav_arrayMic_F03S01",  0),
    ("M_Con", "wav_arrayMic_MC01S01", 1),
    ("M_Con", "wav_arrayMic_MC01S02", 1),
    ("M_Dys", "wav_arrayMic_M01S01",  0),
    ("M_Dys", "wav_arrayMic_M01S02",  0),
]
FILES_PER_SUBSET = 50

TRAIN_RATIO = 0.8
RANDOM_SEED = 42

NOISE_TYPES = ["white", "speech_babble", "pink", "machine_gun", "factory"]
SNR_LEVELS = [-10, -5, 0]

RIR_NAMES = ["small", "medium", "large"]
RIR_FILENAMES = {
    "small":  "RVB2014_type1_rir_smallroom1_far_anglb.wav",
    "medium": "RVB2014_type1_rir_mediumroom1_near_angla.wav",
    "large":  "RVB2014_type1_rir_largeroom1_far_angla.wav.1",
}

CLASSICAL_DENOISERS = ["spectral_subtraction", "wiener", "mmse"]
DEEP_DENOISERS = ["facebook", "voicefixer"]
ALL_DENOISERS = CLASSICAL_DENOISERS + DEEP_DENOISERS

DENOISER_SHORT_NAMES = {
    "wiener": "w",
    "spectral_subtraction": "ss",
    "mmse": "mmse",
    "facebook": "fb",
    "voicefixer": "vf",
}

NUM_EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
NUM_FEATURES = 257
N_FFT = 512
HOP_LENGTH = 256

N_MFCC = 13
MFCC_N_FFT_MS = 0.02
MFCC_HOP_MS = 0.01

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

DEVICE = get_device()

EPS = 1e-10

for _d in [MODEL_DIR, GENERATED_NOISY_DIR, GENERATED_DENOISED_DIR,
           GENERATED_REVERB_DIR, GENERATED_DEREVERB_DIR]:
    os.makedirs(_d, exist_ok=True)
