function [signals, labels, snrVec, fs, sps] = simulate_dataset_simple(fs, Rs, sps, snrList, nReal)
% Simulate multiple modulation types for AMC dataset.
% Modulations: BPSK, QPSK, 16QAM, AM, FM, OFDM
% Works fully on MATLAB Online, no toolboxes required.

numSymbols = 200;
packetLen = numSymbols * sps;
pulse = ones(sps,1);

mods = ["BPSK","QPSK","16QAM","AM","FM","OFDM"];
rng(0); % reproducible

N = numel(snrList) * nReal * numel(mods);
signals = cell(N,1);
labels = strings(N,1);
snrVec = zeros(N,1);
idx = 0;

fprintf('Generating dataset with %d modulation types...\n', numel(mods));

for c = 1:numel(mods)
    modType = mods(c);
    for si = 1:numel(snrList)
        snr_db = snrList(si);
        for r = 1:nReal
            idx = idx + 1;

            switch modType
                case "BPSK"
                    bits = randi([0 1], numSymbols, 1);
                    symbols = 2*bits - 1;
                    tx = upsample(symbols, sps);
                    tx = conv(tx, pulse, 'same');

                case "QPSK"
                    bits = randi([0 1], 2*numSymbols, 1);
                    bitsMat = reshape(bits,2,[])';
                    map = (1/sqrt(2))*[1+1j, -1+1j, -1-1j, 1-1j];
                    idxMap = bi2de(bitsMat,'left-msb') + 1;
                    symbols = map(idxMap).';
                    tx = upsample(symbols, sps);
                    tx = conv(tx, pulse, 'same');

                case "16QAM"
                    bits = randi([0 1], 4*numSymbols, 1);
                    bitsMat = reshape(bits,4,[])';
                    % Gray mapping for 16QAM (manual)
                    re = 2*bi2de(bitsMat(:,[1 2]),'left-msb') - 3;
                    im = 2*bi2de(bitsMat(:,[3 4]),'left-msb') - 3;
                    symbols = (re + 1j*im) / sqrt(10); % normalized power
                    tx = upsample(symbols, sps);
                    tx = conv(tx, pulse, 'same');

                case "AM"
                    fc = Rs * 2;  % carrier freq
                    t = (0:packetLen-1)/fs;
                    m = randn(1,packetLen); m = m/max(abs(m)); % baseband msg
                    tx = (1 + 0.5*m).*cos(2*pi*fc*t); % amplitude modulated

                case "FM"
                    fc = Rs; kf = 2*pi*50; % freq deviation constant
                    t = (0:packetLen-1)/fs;
                    m = randn(1,packetLen); m = m/max(abs(m));
                    tx = cos(2*pi*fc*t + kf*cumsum(m)/fs); % FM modulation

                case "OFDM"
                    Nsub = 64; cpLen = 16; M = 4; % QPSK per subcarrier
                    % Ensure integer number of OFDM symbols
                    numOfdmSymbols = ceil(numSymbols / Nsub);
                    numDataSyms = Nsub * numOfdmSymbols;
                    
                    bits = randi([0 1], numDataSyms * log2(M), 1);
                    bitsMat = reshape(bits, log2(M), [])';
                    
                    % QPSK mapping
                    map = (1/sqrt(2))*[1+1j, -1+1j, -1-1j, 1-1j];
                    idxMap = bi2de(bitsMat,'left-msb') + 1;
                    qpskSymbols = map(idxMap).';
                    
                    % reshape into OFDM frames (Nsub x numOfdmSymbols)
                    qpskSymbols = reshape(qpskSymbols, Nsub, numOfdmSymbols);
                    ofdmTime = ifft(qpskSymbols, Nsub, 1);
                    
                    % add cyclic prefix
                    ofdmTime = [ofdmTime(end-cpLen+1:end,:); ofdmTime];
                    tx = ofdmTime(:).';
                    
                    % resample/trim to packet length
                    if numel(tx) < packetLen
                        tx = [tx, zeros(1, packetLen-numel(tx))];
                    end
                    tx = tx(1:packetLen);

            end

            % Add noise (complex or real depending on modulation)
            sigP = mean(abs(tx).^2);
            snr_lin = 10^(snr_db/10);
            noiseP = sigP / snr_lin;

            if isreal(tx)
                rx = tx + sqrt(noiseP)*randn(size(tx));
            else
                rx = tx + sqrt(noiseP/2)*(randn(size(tx))+1j*randn(size(tx)));
            end

            signals{idx} = rx;
            labels(idx) = modType;
            snrVec(idx) = snr_db;
        end
    end
end

fprintf('Dataset generation complete: %d total signals.\n', N);
end
