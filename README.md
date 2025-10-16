# Automatic Modulation Classification (AMC) – MATLAB Project

A compact, fully functional **Automatic Modulation Classification (AMC)** system implemented in **MATLAB Online** using classic **Machine Learning**.  
It simulates real-world signals, extracts key features, and classifies six modulation schemes under noisy channel conditions.

---

## 🚀 Results Summary

| Metric | Result |
|:--------|:--------|
| **Modulation Types** | AM, FM, BPSK, QPSK, 16-QAM, OFDM |
| **Noise Conditions** | AWGN (SNR −5 dB → +10 dB) |
| **Extracted Features** | Mean Power, Variance, Skewness, Kurtosis, Spectral Centroid |
| **Classifiers Used** | k-Nearest Neighbour (k=3), SVM (multi-class via fitcecoc) |
| **Accuracy (k-NN)** | ⭐ **95.28 %** |
| **Accuracy (SVM)** | ⭐ **88.06 %** |
| **Environment** | 100 % MATLAB Online compatible (no toolboxes required) |

✅ The system correctly classifies six modulation schemes using only five lightweight features —  
demonstrating how **classical ML + signal processing** can achieve **> 90 % accuracy** without deep learning.

---

## 🎯 Objective
Build familiarity with MATLAB signal processing and machine learning by automatically identifying modulation schemes from synthetic noisy signals.

---

## 🧩 Features
- Simulates **six modulation types**: AM, FM, BPSK, QPSK, 16-QAM, OFDM  
- Models **AWGN noise** under multiple SNR levels  
- Extracts **time-domain** and **spectral** features  
- Implements and compares **two classifiers**:
  - k-Nearest Neighbour (k=3)
  - Support Vector Machine (multi-class via `fitcecoc`)
- Displays confusion matrices and classification accuracies

---

## ⚙️ How to Run

1. Open **MATLAB Online**.
2. Upload all `.m` files into a folder, e.g.:
3. Run from the MATLAB Command Window:
matlab
cd('/MATLAB Drive/AMC_Project/code')
main_amc_demo```
4.The script will automatically:
  1.Simulate datasets
  2.Extract features
  3.Train both classifiers
  4.Display accuracies & confusion matrices
