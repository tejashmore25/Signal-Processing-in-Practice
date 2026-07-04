import os
import numpy as np
from natsort import natsorted

from config import (
    BASE_DIR, DATASET_SUBSETS, FILES_PER_SUBSET,
)


def discover_and_split_audio_files():
    train_paths, train_labels = [], []
    test_paths, test_labels = [], []
    all_paths, all_labels = [], []

    for category, subfolder, label in DATASET_SUBSETS:
        folder = os.path.join(BASE_DIR, category, subfolder)
        wav_names = natsorted(
            [f for f in os.listdir(folder) if f.endswith(".wav")]
        )
        chosen = wav_names[:FILES_PER_SUBSET]

        train_files = chosen[:40]
        test_files = chosen[40:]

        for fname in train_files:
            p = os.path.join(folder, fname)
            train_paths.append(p)
            train_labels.append(label)
            all_paths.append(p)
            all_labels.append(label)

        for fname in test_files:
            p = os.path.join(folder, fname)
            test_paths.append(p)
            test_labels.append(label)
            all_paths.append(p)
            all_labels.append(label)

        print(f"  {category}/{subfolder}: 40 train, 10 test  (label={label})")

    return (
        np.array(train_paths), np.array(test_paths),
        np.array(train_labels), np.array(test_labels),
        np.array(all_paths), np.array(all_labels)
    )


def prepare_dataset():
    print("── Loading TORGO dataset ──")
    (
        train_files, test_files,
        train_labels, test_labels,
        all_files, all_labels
    ) = discover_and_split_audio_files()

    print(f"\n  Total files : {len(all_files)}")
    print(f"  Healthy (1) : {np.sum(all_labels == 1)}")
    print(f"  Dysarthric (0): {np.sum(all_labels == 0)}")

    print(f"\n  Train: {len(train_files)}  "
          f"(Healthy={np.sum(train_labels == 1)}, "
          f"Dysarthric={np.sum(train_labels == 0)})")
    print(f"  Test : {len(test_files)}  "
          f"(Healthy={np.sum(test_labels == 1)}, "
          f"Dysarthric={np.sum(test_labels == 0)})")

    return train_files, test_files, train_labels, test_labels, all_files, all_labels
