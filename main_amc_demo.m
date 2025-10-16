% main_amc_demo.m
% Minimal AMC demo: simulate BPSK+QPSK, extract features, train k-NN, show results.
clear; close all; clc;

addpath(pwd); % ensure current folder in path

% ---------- Parameters ----------
fs = 8000; Rs = 1000; sps = fs/Rs;
snrList = [-5 0 5 10];   % a few SNRs for quick running
nReal = 50;              % realizations per class per SNR (small for speed)

% ---------- 1) simulate dataset ----------
fprintf('Simulating dataset...\n');
[data.signals, data.labels, data.snrVec, data.fs, data.sps] = ...
    simulate_dataset_simple(fs, Rs, sps, snrList, nReal);

% Save a copy
if ~exist('../data','dir'), mkdir('../data'); end
save('../data/amc_small_dataset.mat','-struct','data');

% ---------- 2) extract features ----------
fprintf('Extracting features...\n');
[features, lab] = extract_features_simple(data.signals, data.labels, data.fs, data.sps);

% Save features
if ~exist('../data','dir'), mkdir('../data'); end
save('../data/features_small.mat','features','lab');

% ---------- 3) train classifier ----------
fprintf('Training classifier and evaluating...\n');
results = train_classifier_simple(features, lab);

% Save results
save('../data/results_small.mat','results');

fprintf('Done. k-NN Accuracy: %.2f%% | SVM Accuracy: %.2f%%\n', ...
    100*results.accuracy_knn, 100*results.accuracy_svm);
