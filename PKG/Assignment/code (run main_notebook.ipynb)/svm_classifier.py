import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

from features import extract_stft_features, extract_mfcc_features
from visualization import plot_confusion_heatmap


def train_svm(features_train, labels_train, seed=0):
    model = SVC(random_state=seed)
    model.fit(features_train, labels_train)
    return model


def evaluate_svm(model, features_test, labels_test):
    predictions = model.predict(features_test)
    acc = accuracy_score(labels_test, predictions)
    cm = confusion_matrix(labels_test, predictions)
    return predictions, acc, cm


def train_and_evaluate_svm_stft(
    train_files, train_labels, test_files, test_labels, title="",
):
    x_train, y_train = extract_stft_features(train_files, train_labels)
    x_test, y_test = extract_stft_features(test_files, test_labels)

    model = train_svm(x_train, y_train)
    _, acc, cm = evaluate_svm(model, x_test, y_test)

    print(f"  [SVM-STFT] Accuracy: {acc:.4f}  ({title})")
    print(f"  Confusion Matrix:\n{cm}")
    plot_confusion_heatmap(cm, title=f"SVM-STFT ({title})", accuracy=acc)

    return model, acc, cm


def train_and_evaluate_svm_mfcc(
    train_files, train_labels, test_files, test_labels,
    n_mfcc=13, title="",
):
    x_train, y_train = extract_mfcc_features(
        train_files, train_labels, n_mfcc=n_mfcc
    )
    x_test, y_test = extract_mfcc_features(
        test_files, test_labels, n_mfcc=n_mfcc
    )

    model = train_svm(x_train, y_train)
    _, acc, cm = evaluate_svm(model, x_test, y_test)

    print(f"  [SVM-MFCC] Accuracy: {acc:.4f}  ({title})")
    print(f"  Confusion Matrix:\n{cm}")
    plot_confusion_heatmap(cm, title=f"SVM-MFCC ({title})", accuracy=acc)

    return model, acc, cm
