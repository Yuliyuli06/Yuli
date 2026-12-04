function run_makassar_ews_live()
    clc;
    fprintf('====================================================================\n');
    fprintf('   MAKASSAR BLACKOUT EARLY WARNING SYSTEM (EWS) - LIVE FORECASTER  \n');
    fprintf('====================================================================\n\n');
    
    %% 1. Load historical database to train the operational core
    if ~exist('blackout.xlsx', 'file')
        error('Database error: "blackout.xlsx" not found in the current folder.');
    end
    
    opts = detectImportOptions('blackout.xlsx');
    data = readtable('blackout.xlsx', opts);
    
    IOD_hist  = data{:, 'IOD'}; 
    ENSO_hist = data{:, 'ENSO'}; 
    Y_hist    = data{:, 'BLACKOUT'};
    
    %% 2. Prompt the operator for current month inputs
    fprintf('>>> INPUT DATA IKLIM UNTUK LAG 0-4 BULAN <<<\n');
    fprintf('Masukkan nilai berurutan: bulan t, t-1, t-2, t-3, t-4.\n\n');

    labelTarget = input('Label bulan target prediksi (contoh: Oktober 2026): ', 's');
    if isempty(labelTarget); labelTarget = 'Bulan t+1'; end

    IOD_in  = zeros(1, 5);
    ENSO_in = zeros(1, 5);
    lagName = {'t', 't-1', 't-2', 't-3', 't-4'};
    for k = 1:5
        IOD_in(k) = input(sprintf('IOD bulan %-4s : ', lagName{k}));
    end
    for k = 1:5
        ENSO_in(k) = input(sprintf('ENSO bulan %-4s: ', lagName{k}));
    end

%% 3. Construct the temporal lag feature space

% Susun 10 input manual: IOD lag 0-4 dan ENSO lag 0-4
live_X = [IOD_in, ENSO_in];

% Susun fitur historis untuk pelatihan model
    IOD_t1  = [NaN; IOD_hist(1:end-1)];
    IOD_t2  = [NaN; NaN; IOD_hist(1:end-2)];
    IOD_t3  = [NaN; NaN; NaN; IOD_hist(1:end-3)];
    IOD_t4  = [NaN; NaN; NaN; NaN; IOD_hist(1:end-4)];

    ENSO_t1 = [NaN; ENSO_hist(1:end-1)];
    ENSO_t2 = [NaN; NaN; ENSO_hist(1:end-2)];
    ENSO_t3 = [NaN; NaN; NaN; ENSO_hist(1:end-3)];
    ENSO_t4 = [NaN; NaN; NaN; NaN; ENSO_hist(1:end-4)];

    X_full = [IOD_hist, IOD_t1, IOD_t2, IOD_t3, IOD_t4, ...
          ENSO_hist, ENSO_t1, ENSO_t2, ENSO_t3, ENSO_t4];

    X_shift = X_full(1:end-1, :);
    Y_next  = Y_hist(2:end);

    validRows = ~any(isnan(X_shift), 2) & ~isnan(Y_next);
    X_train = X_shift(validRows, :);
    Y_train = Y_next(validRows);
	    
    %% 4. Train the Ensemble Balanced Operational Core (Linear Discriminant Analysis)
    % Memakai LDA, satu-satunya model yang signifikan pada validasi silang (p = 0,0411)
    idxBlackout = find(Y_train == 1);
    idxNormal   = find(Y_train == 0);
    numMinority = length(idxBlackout);
    if numMinority == 0 || length(idxNormal) < numMinority
        error('Data latih tidak cukup untuk balancing.');
    end

    numBags = 50;
    trainProbAccum = zeros(size(X_train, 1), 1);
    liveProbAccum  = 0;
    rng(42, 'twister');

    for bag = 1:numBags
        randNormalIdx = idxNormal(randperm(length(idxNormal), numMinority));
        batchIdx = [idxBlackout; randNormalIdx];

    mdl = fitcdiscr(X_train(batchIdx,:), Y_train(batchIdx), 'DiscrimType', 'linear');

        [~, scoreTrain] = predict(mdl, X_train);
        [~, scoreLive]  = predict(mdl, live_X);

        trainProbAccum = trainProbAccum + scoreTrain(:, 2);
        liveProbAccum  = liveProbAccum  + scoreLive(2);
    end

    live_probability = liveProbAccum / numBags;
    trainProbs = trainProbAccum / numBags;
    operational_threshold = findLocalOptimalThreshold(Y_train, trainProbs);    

    % Map continuous probabilities into absolute alert flags
    if live_probability >= operational_threshold
        alert_status = '⚠️ HIGH RISK: BLACK-OUT WARNING EMMITTED';
        prediction_flag = 1;
    else
        alert_status = '✅ LOW RISK: NO BLACK-OUT ANTICIPATED';
        prediction_flag = 0;
    end
   
    %% 5. Render EWS Advisory Report
    fprintf('\n\n====================================================================\n');
    fprintf('                      OPERATIONAL ADVISORY REPORT                   \n');
    fprintf('====================================================================\n');
    fprintf(' Model             : Linear Discriminant Analysis (LDA)\n');
    fprintf(' Forecast Status   : %s\n', alert_status);
    fprintf(' Threat Probability: %.2f%% (Operational Warning Threshold: %.2f%%)\n', ...
        live_probability * 100, operational_threshold * 100);
    fprintf('====================================================================\n\n');
    
    % Generate targeted contingency recommendations based on real-world agency playbooks
    fprintf('>>> STRUCTURAL RISK MITIGATION RECOMMENDATIONS:\n');
    if prediction_flag == 1
        fprintf('  🔴 [PLN Wilayah Sulselrabar] Trigger generation reserves immediately. Ramp up auxiliary units.\n');
        fprintf('  🔴 [Hydrological Warning] Intense ENSO/IOD lagging dry anomalies detected. Coordinate grid loads\n');
        fprintf('     to manage hydro-power fluctuations across the Bakaru and Jeneberang basinal catchments.\n');
        fprintf('  🔴 [BPBD Kota Makassar] Pre-position emergency generators at critical municipal facilities,\n');
        fprintf('     water pumping hubs, and hospitals across Panakkukang, Tamalate, and Ujung Pandang districts.\n');
        fprintf('  🔴 [Public Advisory] Issue community statements urging industrial hubs to balance shifts.\n');
    else
        fprintf('  🟢 Standard Operating Procedures (SOP) apply. Regional capacity loads sit within secure limits.\n');
        fprintf('  🟢 Maintain standard monitoring sweeps. Next routine index update required in 30 days.\n');
    end
    fprintf('====================================================================\n');
    
    %% 6. PLOT HASIL EWS - SEPTEMBER 2026

figure('Color','w','Position',[200 150 1000 500]);

% Data aktual keluaran model
nilai_plot = [live_probability, operational_threshold] * 100;

% Dua batang: probabilitas dan threshold
bar_handle = bar(nilai_plot, 0.65);
bar_handle.FaceColor = [0.0 0.447 0.741];
bar_handle.EdgeColor = 'none';

hold on;

% Garis threshold merah
yline(operational_threshold*100, '--r', ...
    'Threshold', ...
    'LineWidth', 1.8, ...
    'LabelHorizontalAlignment','right');

% Nilai persentase di atas setiap batang
for k = 1:2
    text(k, nilai_plot(k)+1.2, ...
        sprintf('%.2f%%', nilai_plot(k)), ...
        'HorizontalAlignment','center', ...
        'FontWeight','bold', ...
        'FontSize',12);
end

% Status forecast di bagian atas grafik
if prediction_flag == 1
    statusText = 'Forecast Status: HIGH RISK';
else
    statusText = 'Forecast Status: LOW RISK';
end

text(1.5, 96, statusText, ...
    'HorizontalAlignment','center', ...
    'FontWeight','bold', ...
    'FontSize',15);

% Judul dan sumbu
title(sprintf('Hasil Implementasi EWS Pemadaman Listrik Makassar (LDA) - %s', labelTarget), 'FontWeight','bold');

ylabel('Nilai (%)');

set(gca, ...
    'XTick',1:2, ...
    'XTickLabel',{'Probabilitas Risiko','Threshold Operasional'}, ...
    'FontSize',11);

ylim([0 100]);
xlim([0.4 2.6]);
grid on;
box on;
hold off;
end

%% Internal Threshold Finder Sub-Function
function bestThresh = findLocalOptimalThreshold(y_true, probs)
    thresholds = 0.05:0.01:0.95;
    bestPSS = -Inf;
    bestThresh = 0.5;
    for t = thresholds
        preds = double(probs >= t);
        a = sum(y_true == 1 & preds == 1); b = sum(y_true == 0 & preds == 1);
        c = sum(y_true == 1 & preds == 0); d = sum(y_true == 0 & preds == 0);
        if (a+c) > 0 && (b+d) > 0
            currentPSS = (a*d - b*c) / ((a + c) * (b + d));
            if currentPSS > bestPSS
                bestPSS = currentPSS;
                bestThresh = t;
            end
        end
    end
end
