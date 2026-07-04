# Signal Processing Practice Lab Submissions

This repository collects my submissions, reports, notebooks, and generated outputs for the Signal Processing Practice Lab course work.

Each top-level folder is a separate submission area, and many of them contain both the notebook used for the assignment and the exported report/PDF output.

## Repository Overview

| Teacher | Assignment | Problem statement gist | Main files |
| --- | --- | --- | --- |
| [Bharadwaj](./Bharadwaj/) | `-` | IMU data processing and pose estimation using quaternions, SE(3) pose transforms, Runge-Kutta/Euler integration, and half-step interpolation. | [View Notebook](./Bharadwaj/TejashMore27077_SPP.ipynb) |
| [Sundeep Prabhakar Chepuri](./Chepuri/) | Assignment 1 | Array signal processing: steering vectors, spatial response, data matrix generation, beamforming, and eigenvalue/singular-value analysis. | [View Notebook 1](./Chepuri/TejashMore27077_Assignment_1.ipynb) |
| [Sundeep Prabhakar Chepuri](./Chepuri/) | Assignment 2 | Graph machine learning: spectral clustering on two moons and Karate Club, plus GNN/GCN node classification on Karate Club and Cora. | [View Notebook 2](./Chepuri/TejashMore27077_Assignment_2.ipynb) |
| [Chandra Shekhar Seemantula](./CSS/) | Assignment 1 | Linear and circular convolution, Toeplitz matrix form, audio de-reverberation, image deblurring, and blind deconvolution. | [View Notebook](./CSS/Assignment%201/main.ipynb), [Problem Statement](./CSS/Assignment%201/Problem%20Statement.pdf), [Report](./CSS/Assignment%201/Report.pdf) |
| [Chandra Shekhar Seemantula](./CSS/) | Assignment 2 | 1D and 2D DCT basis construction, JPEG-style compression, and quantization vs compression trade-off analysis. | [View Notebook](./CSS/Assignment%202/main.ipynb), [Problem Statement](./CSS/Assignment%202/Problem%20Statement.pdf), [Report](./CSS/Assignment%202/Report.pdf) |
| [EndSem](./EndSem/) | `-` | Final exam notebook covering sampling and Shannon reconstruction, DFT-domain filtering, speech gender classification, Gaussian denoising, and OFDM channel estimation. | [View Notebook](./EndSem/SPP%20TejashMore27077.ipynb) |
| [Muthuvel Arigovindan](./Muthuvel/) | `-` | Image deblurring with Hessian-based mixed regularization, solved with ADMM and parameter sweeps over blur/noise settings. | [View Notebook](./Muthuvel/Analysis.ipynb) |
| [Prasanta Kumar Ghosh](./PKG/) | Assignment | Dysarthric speech classification under clean, noisy, denoised, reverberant, and dereverbed conditions using handcrafted and deep models. | [View Notebook](./PKG/Assignment/main_notebook.ipynb) |
| [Rajiv Soundararajan](./Rajiv/) | Assignment 1 | Image filtering with low-pass Gaussian and bilateral filters. | [View Notebook](./Rajiv/Assignment%201/main_TejashMore_27077.ipynb), [Problem Statement](./Rajiv/Assignment%201/Assignment1_RSO_2026.pdf), [Report](./Rajiv/Assignment%201/Report_TejashMore27077.pdf) |
| [Rajiv Soundararajan](./Rajiv/) | Assignment 2 | Image filtering and restoration with Gaussian and bilateral filters, including parameter comparison and output analysis. | [View Notebook](./Rajiv/Assignment%202/main_TejashMore27077.ipynb), [Problem Statement](./Rajiv/Assignment%202/Assignment2_RSO_2026.pdf), [Report](./Rajiv/Assignment%202/Report_TejashMore27077.pdf) |
| [Sriram Ganapathy](./SG/) | `-` | Speech-processing exercises on linear prediction and spectral-transform linear prediction. | [View Notebook](./SG/main.ipynb) |
| [Soma Biswas](./Soma/) | Assignment 1 | Incremental learning with a ResNet-based classifier, fine-tuning, freezing, and catastrophic forgetting analysis. | [View Notebook](./Soma/Assignment%201/maincode.ipynb), [Problem Statement](./Soma/Assignment%201/A1_SPP26_Incremental_Learning.pdf), [Report](./Soma/Assignment%201/Report.pdf) |
| [Soma Biswas](./Soma/) | Assignment 2 | MixUp augmentation for image classification, comparing raw, traditional augmentation, MIX-1, and MIX-2 training. | [View Notebook](./Soma/Assignment%202/SPP_TejashMore27077_Mixup_%20mainCode.ipynb), [Problem Statement](./Soma/Assignment%202/2026_SPP_Assignment_MixUp_Final.pdf), [Report](./Soma/Assignment%202/SPP_TejashMore27077_Mixup_Report.pdf) |
| [Soma Biswas](./Soma/) | Assignment 3 | Semi-supervised image classification with FixMatch, including supervised baseline and hyperparameter study. | [View Notebook](./Soma/Assignment%203/mainCode.ipynb), [Problem Statement](./Soma/Assignment%203/FixMatch.pdf), [Report](./Soma/Assignment%203/Report.pdf) |
| [Sudhan Majhi](./Sudhan%20Majhi/) | `-` | IMU and pose-estimation style signal-processing exercises with quaternion integration, Runge-Kutta updates, and interpolation tasks. | [View Notebook](./Sudhan%20Majhi/Assignment_TejashMore_27077.ipynb) |

## Installation

The notebooks use a mix of common scientific Python packages, audio libraries, deep-learning tools, and a few specialized extras. A best-effort one-line install for the full repository is:

```bash
pip install numpy scipy matplotlib seaborn pandas scikit-learn pillow opencv-python scikit-image librosa soundfile natsort networkx tqdm requests torch torchvision torchaudio torch-geometric speechbrain pesq pystoi quaternion voicefixer denoiser
```

If you are running the Colab-oriented notebooks locally, you may also need to ignore or replace `google.colab` / `colab_grading_client` cells with local equivalents.

## Notes

- Reports and generated figures are stored inside each assignment folder, usually under `output/` or `Output/`.
- Supporting demo notebooks and assets for the speech-processing assignments live under `PKG/Examples/` and the various data folders.
- The reference file `read.md` in the repo root was used only as a formatting guide; this README was written from the actual folder contents.
