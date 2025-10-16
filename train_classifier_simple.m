function results = train_classifier_simple(X, labels)
% train_classifier_simple.m
% Trains and evaluates two classifiers: k-NN and SVM.
% No special toolbox required (uses fitcsvm, included in MATLAB Online).

rng(1);
N = size(X,1);
idx = randperm(N);
nTrain = round(0.7*N);
trainIdx = idx(1:nTrain);
testIdx  = idx(nTrain+1:end);

Xtr = X(trainIdx,:);  Ytr = labels(trainIdx);
Xte = X(testIdx,:);   Yte = labels(testIdx);

%% ---------------------- k-NN (k=3) ----------------------
k = 3;
Ypred_knn = strings(size(Yte));
for i = 1:size(Xte,1)
    d = sqrt(sum((Xtr - Xte(i,:)).^2, 2));
    [~, dIdx] = sort(d);
    klabels = Ytr(dIdx(1:k));
    uniq = unique(klabels);
    counts = zeros(numel(uniq),1);
    for j=1:numel(uniq)
        counts(j) = sum(klabels==uniq(j));
    end
    [~, mi] = max(counts);
    Ypred_knn(i) = uniq(mi);
end
acc_knn = mean(Ypred_knn == Yte);

%% ---------------------- SVM Classifier ----------------------
% Train an SVM (linear kernel)
svmModel = fitcecoc(Xtr, Ytr, 'Learners', templateSVM('KernelFunction','linear','Standardize',true));
Ypred_svm = predict(svmModel, Xte);
acc_svm = mean(Ypred_svm == Yte);

%% ---------------------- Confusion Matrices ----------------------
classes = unique(labels);

% Confusion for KNN
C_knn = zeros(numel(classes));
for i=1:numel(classes)
    for j=1:numel(classes)
        C_knn(i,j) = sum((Yte==classes(i)) & (Ypred_knn==classes(j)));
    end
end

% Confusion for SVM
C_svm = zeros(numel(classes));
for i=1:numel(classes)
    for j=1:numel(classes)
        C_svm(i,j) = sum((Yte==classes(i)) & (Ypred_svm==classes(j)));
    end
end

%% ---------------------- Results Structure ----------------------
results.accuracy_knn = acc_knn;
results.accuracy_svm = acc_svm;
results.classes = classes;
results.confusion_knn = C_knn;
results.confusion_svm = C_svm;
results.Ytest = Yte;
results.Ypred_knn = Ypred_knn;
results.Ypred_svm = Ypred_svm;

%% ---------------------- Print Summary ----------------------
fprintf('\n=== CLASSIFIER RESULTS ===\n');
fprintf('k-NN Accuracy = %.2f%%\n', 100*acc_knn);
fprintf('SVM  Accuracy = %.2f%%\n', 100*acc_svm);

%% ---------------------- Plot Both Confusion Matrices ----------------------
figure('Name','Confusion Matrices (kNN vs SVM)','NumberTitle','off','Units','normalized','Position',[0.2 0.2 0.6 0.5]);
tiledlayout(1,2,'Padding','compact','TileSpacing','compact');

% KNN
nexttile;
imagesc(C_knn); colorbar; axis equal tight;
title(sprintf('k-NN (Acc=%.2f%%)',100*acc_knn));
xticks(1:numel(classes)); yticks(1:numel(classes));
xticklabels(classes); yticklabels(classes);
xlabel('Predicted'); ylabel('True');
for i=1:numel(classes)
    for j=1:numel(classes)
        text(j,i,num2str(C_knn(i,j)),'HorizontalAlignment','center','Color','w');
    end
end

% SVM
nexttile;
imagesc(C_svm); colorbar; axis equal tight;
title(sprintf('SVM (Acc=%.2f%%)',100*acc_svm));
xticks(1:numel(classes)); yticks(1:numel(classes));
xticklabels(classes); yticklabels(classes);
xlabel('Predicted'); ylabel('True');
for i=1:numel(classes)
    for j=1:numel(classes)
        text(j,i,num2str(C_svm(i,j)),'HorizontalAlignment','center','Color','w');
    end
end

fprintf('\nDone. Both classifiers evaluated.\n');
end
