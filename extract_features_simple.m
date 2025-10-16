function [X, labelsOut] = extract_features_simple(signals, labels, fs, sps)
% Extract 5 lightweight features for AMC classification.
% Works for real or complex signals.

N = numel(signals);
X = zeros(N,5);
labelsOut = labels;

for i = 1:N
    x = signals{i}(:);                % ensure column vector
    a = abs(x);                       % amplitude envelope
    
    % 1) mean power
    X(i,1) = mean(a.^2);
    
    % 2) variance of amplitude
    X(i,2) = var(a);
    
    % 3) skewness of amplitude
    X(i,3) = skewness(a);
    
    % 4) kurtosis of amplitude
    X(i,4) = kurtosis(a);
    
    % 5) spectral centroid (robust)
    L = numel(x);
    Pxx = abs(fft(x)).^2;
    Pxx = Pxx(1:ceil(L/2));                 % keep positive freqs
    freqs = (0:length(Pxx)-1)*(fs/L);       % freq axis
    Pxx = Pxx(:); freqs = freqs(:);         % force columns
    num = sum(freqs .* Pxx);
    den = sum(Pxx) + eps;
    if isnan(num) || isnan(den) || den==0
        X(i,5) = 0;
    else
        X(i,5) = num / den;
    end
end

% normalize (optional but helps SVM)
X = (X - mean(X))./(std(X)+eps);
end
