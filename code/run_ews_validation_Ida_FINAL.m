%% Yuli
%% H0612310004
%% Lab Hidrometeorology

function run_ews_validation_lda()
    
%% 1. Load Clean Data from Excel
if ~exist('data_skripsiku.xlsx', 'file')
    error('Data File Missing: Ensure "data_skripsiku.xlsx" is placed in the current working directory.');
end
 
opts = detectImportOptions('data_skripsiku.xlsx');
data = readtable('data_skripsiku.xlsx', opts);
 
% Map base indicators from columns
IOD_base  = data{:, 'IOD'};
ENSO_base = data{:, 'ENSO'};
Y_base    = data{:, 'BLACKOUT'};
 
    
    %% 2. Generate Programmatic Time Lags (t, t-1, t-2, t-3, t-4)
    IOD_t1  = [NaN; IOD_base(1:end-1)];
    IOD_t2  = [NaN; NaN; IOD_base(1:end-2)];
    IOD_t3  = [NaN; NaN; NaN; IOD_base(1:end-3)];
    IOD_t4  = [NaN; NaN; NaN; NaN; IOD_base(1:end-4)];
    
    ENSO_t1 = [NaN; ENSO_base(1:end-1)];
    ENSO_t2 = [NaN; NaN; ENSO_base(1:end-2)];
    ENSO_t3 = [NaN; NaN; NaN; ENSO_base(1:end-3)];
    ENSO_t4 = [NaN; NaN; NaN; NaN; ENSO_base(1:end-4)];
    
% Combine all indicators into a master matrix (fitur bulan t,t-1,t-2,t-3,t-4)
    X_full = [IOD_base, IOD_t1, IOD_t2, IOD_t3, IOD_t4, ...
          ENSO_base, ENSO_t1, ENSO_t2, ENSO_t3, ENSO_t4];

    % Geser target 1 bulan: fitur bulan t -> kejadian bulan t+1
    X_shift = X_full(1:end-1, :);
    Y_next  = Y_base(2:end);

    % Persistence: kejadian bulan t dipakai untuk menebak bulan t+1
    Y_persistence = Y_base(1:end-1);

    % Filter rows to ensure perfect historical alignment across all features
    validRows = ~any(isnan(X_shift), 2) & ~isnan(Y_next);
    X = X_shift(validRows, :);
    Y = Y_next(validRows);
    Y_pers_filtered = Y_persistence(validRows);
    
    %% 3. Reproducible Cross-Validation Setup
    rng(42, 'twister'); % Fix seed for exact reproducibility
 
    numFolds = 5;
    N = length(Y);
    edges  = round(linspace(0, N, numFolds+1));
    foldId = zeros(N, 1);
    for k = 1:numFolds
        foldId(edges(k)+1:edges(k+1)) = k;   % blok waktu berurutan
    end
    gap = 4;   % buffer = lag maksimum, mencegah kebocoran di batas blok
 
    % Expanded model tracking structures with Linear Discriminant added
    model_names_table = {'Logistic_Regression'; 'SVM'; 'Random_Forest'; 'Linear_Discriminant'; 'Persistence_Model'};
    models = {'Logistic Regression', 'SVM', 'Random Forest', 'Linear Discriminant', 'Persistence Model'};
    numModels = length(models);
 
    metrics = struct();
    for m = 1:numModels
        field_key = model_names_table{m};
        metrics.(field_key).PSS_train = zeros(numFolds, 1);
        metrics.(field_key).ePSS_train = zeros(numFolds, 1);
        metrics.(field_key).PSS_test = zeros(numFolds, 1);
        metrics.(field_key).ePSS_test = zeros(numFolds, 1);
        metrics.(field_key).PSS_random = zeros(numFolds, 1);
    end
 
    %% 4. Cross-Validation Loop with Ensemble Bootstrapping & Lags
    numBags = 50; 
    YTest_LDA_all = [];
    predTest_LDA_all = [];
    for fold = 1:numFolds
        testIdx  = (foldId == fold);
        pos      = find(testIdx);
        bufIdx   = false(N, 1);
        bufIdx(max(1,pos(1)-gap) : min(N,pos(end)+gap)) = true;
        trainIdx = ~bufIdx;

        XTrain_raw = X(trainIdx, :);   YTrain_raw = Y(trainIdx);
        XTest      = X(testIdx, :);    YTest      = Y(testIdx);

        % Persistence vectors for this fold
        YPersTrain = Y_pers_filtered(trainIdx);
        YPersTest  = Y_pers_filtered(testIdx);

        fprintf('Fold %d: n_test = %d, blackout di test = %d, blackout di train = %d\n', ...
            fold, sum(testIdx), sum(YTest==1), sum(YTrain_raw==1));
        
        idxBlackout_tr = find(YTrain_raw == 1);
        idxNormal_tr   = find(YTrain_raw == 0);
        numMinority    = length(idxBlackout_tr);
        
        % Accumulators track the 4 probability-based models (LogReg, SVM, RF, LDA)
        trainProbsAccum = zeros(size(XTrain_raw, 1), 4);
        testProbsAccum  = zeros(size(XTest, 1), 4);
        
        % Train Ensemble of Downsampled Bags
        for bag = 1:numBags
            randNormalIdx = idxNormal_tr(randperm(length(idxNormal_tr), numMinority));
            batchIdx = [idxBlackout_tr; randNormalIdx];
            XBatch = XTrain_raw(batchIdx, :);
            YBatch = YTrain_raw(batchIdx);
            
            % Model 1: Stabilized Ridge Logistic Regression
            mdlLogist = fitclinear(XBatch, YBatch, 'Learner', 'logistic', 'Regularization', 'ridge', 'Lambda', 0.01);
            [~, scoreTrainLogist] = predict(mdlLogist, XTrain_raw);
            [~, scoreTestLogist]  = predict(mdlLogist, XTest);
            trainProbsAccum(:, 1) = trainProbsAccum(:, 1) + scoreTrainLogist(:, 2);
            testProbsAccum(:, 1)  = testProbsAccum(:, 1) + scoreTestLogist(:, 2);
            
            % Model 2: Support Vector Machine (SVM)
            mdlSVM = fitcsvm(XBatch, YBatch, 'KernelFunction', 'rbf', 'Standardize', true, 'BoxConstraint', 0.5);
            [~, scoreTrainSVM] = predict(mdlSVM, XTrain_raw);
            [~, scoreTestSVM]  = predict(mdlSVM, XTest);
            trainProbsAccum(:, 2) = trainProbsAccum(:, 2) + 1 ./ (1 + exp(-scoreTrainSVM(:, 2)));
            testProbsAccum(:, 2)  = testProbsAccum(:, 2)  + 1 ./ (1 + exp(-scoreTestSVM(:, 2)));
            
            % Model 3: Random Forest Ensemble
            mdlRF = fitcensemble(XBatch, YBatch, 'Method', 'Bag', 'NumLearningCycles', 30, ...
                'Learners', templateTree('MaxNumSplits', 5));
            [~, scoreTrainRF] = predict(mdlRF, XTrain_raw);
            [~, scoreTestRF]  = predict(mdlRF, XTest);
            trainProbsAccum(:, 3) = trainProbsAccum(:, 3) + scoreTrainRF(:, 2);
            testProbsAccum(:, 3)  = testProbsAccum(:, 3) + scoreTestRF(:, 2);
 
            % Model 4: Linear Discriminant Analysis (LDA)
            mdlLDA = fitcdiscr(XBatch, YBatch, 'DiscrimType', 'linear');
            [~, scoreTrainLDA] = predict(mdlLDA, XTrain_raw);
            [~, scoreTestLDA]  = predict(mdlLDA, XTest);
            trainProbsAccum(:, 4) = trainProbsAccum(:, 4) + scoreTrainLDA(:, 2);
            testProbsAccum(:, 4)  = testProbsAccum(:, 4) + scoreTestLDA(:, 2);
        end
        
        trainProbs = trainProbsAccum / numBags;
        testProbs  = testProbsAccum / numBags;
        
        %% Evaluate All 5 Models Using PSS Logic
        for m = 1:numModels
            field_key = model_names_table{m};
            
            if strcmp(field_key, 'Persistence_Model')
                predTrain = YPersTrain;
                predTest  = YPersTest;
            else
                optThresh = findOptimalThreshold(YTrain_raw, trainProbs(:, m));
                predTrain = double(trainProbs(:, m) >= optThresh);
                predTest  = double(testProbs(:, m) >= optThresh);
            end
            
            [PSS_tr, ePSS_tr, ~] = calculatePSSMetrics(YTrain_raw, predTrain);
            metrics.(field_key).PSS_train(fold) = PSS_tr;
            metrics.(field_key).ePSS_train(fold) = ePSS_tr;
            
            [PSS_ts, ePSS_ts, PSS_rand] = calculatePSSMetrics(YTest, predTest);
            metrics.(field_key).PSS_test(fold) = PSS_ts;
            metrics.(field_key).ePSS_test(fold) = ePSS_ts;
            metrics.(field_key).PSS_random(fold) = PSS_rand;
            if strcmp(field_key, 'Linear_Discriminant')
                YTest_LDA_all    = [YTest_LDA_all; YTest(:)];
                predTest_LDA_all = [predTest_LDA_all; predTest(:)];
            end
        end
    end
    save('LDA_Confusion_Data.mat', 'YTest_LDA_all', 'predTest_LDA_all');
    fprintf('Data confusion matrix LDA berhasil disimpan.\n');    %% 5. Statistical Aggregation
    mean_train = zeros(numModels, 1);  err_train = zeros(numModels, 1);
    mean_test  = zeros(numModels, 1);  err_test  = zeros(numModels, 1);
    mean_rand  = zeros(numModels, 1);
    p_values   = zeros(numModels, 1);
    sig_status = cell(numModels, 1);
 
    for m = 1:numModels
        field_key = model_names_table{m};
        
        mean_train(m) = mean(metrics.(field_key).PSS_train);
        err_train(m)  = mean(metrics.(field_key).ePSS_train);
        mean_test(m)  = mean(metrics.(field_key).PSS_test);
        err_test(m)   = mean(metrics.(field_key).ePSS_test);
        mean_rand(m)  = mean(metrics.(field_key).PSS_random);
        
        [h, p] = ttest(metrics.(field_key).PSS_test, 0, 'Alpha', 0.05, 'Tail', 'right');
        p_values(m) = p;
        if h == 1
            sig_status{m} = 'Yes (*)';
        else
            sig_status{m} = 'No';
        end
    end
 
    %% 6. Create, Save, and Print Complete Summary Table
    summaryTable = table(model_names_table, mean_train, err_train, mean_test, err_test, mean_rand, p_values, sig_status, ...
        'VariableNames', {'Model_Name', 'Mean_Train_PSS', 'Train_ePSS', 'Mean_Test_PSS', 'Test_ePSS', 'Random_Baseline_PSS', 'p_value', 'Statistically_Significant'});
 
    writetable(summaryTable, 'EWS_Final_With_LDA_Summary.csv');
 
    fprintf('\n======================= EXTENDED EWS + LDA PERFORMANCE TABLE =======================\n');
    disp(summaryTable);
    fprintf('====================================================================================\n');
 
    %% 7. Publication-Ready Figure Plotting
    figure('Color', 'w', 'Units', 'inches', 'Position', [1, 1, 7, 4.5]);
    hold on;
 
    x_coords = 1:numModels;
    b_plot = bar(x_coords, [mean_train, mean_test], 'grouped', 'EdgeColor', 'none');
    b_plot(1).FaceColor = [0.25, 0.40, 0.60]; % Slate Blue (Training)
    b_plot(2).FaceColor = [0.75, 0.30, 0.25]; % Terracotta Red (Testing)
 
    % Overlap error bars matching group center placements precisely
    nbars = size([mean_train, mean_test], 2);
    for i = 1:nbars
        xPosEnd = b_plot(i).XEndPoints;
        if i == 1
            errorbar(xPosEnd, mean_train, err_train, 'k', 'LineStyle', 'none', 'LineWidth', 1.2, 'CapSize', 4);
        elseif i == 2
            errorbar(xPosEnd, mean_test, err_test, 'k', 'LineStyle', 'none', 'LineWidth', 1.2, 'CapSize', 4);
        end
    end
 
    set(gca, 'XTick', x_coords, 'XTickLabel', models, 'FontSize', 9.5, ...
        'TickLabelInterpreter', 'none', 'LineWidth', 1.1, 'Box', 'off');
    ylabel('Peirce Skill Score (PSS)', 'FontSize', 11, 'FontWeight', 'bold');
    title('Makassar Blackout EWS Extended Performance Matrix (Including LDA)', 'FontSize', 11.5, 'FontWeight', 'bold');
    yline(0, 'k--', 'LineWidth', 1.1); 
    legend({'Training Performance', 'Generalized Testing Performance'}, 'Location', 'NorthEast', 'Box', 'off', 'FontSize', 9.5);
    ylim([-0.3, 1.2]);
    grid on;
    hold off;
 
end  
 
 
%% Helper Functions (Enclosed perfectly inside the main script architecture)
function bestThresh = findOptimalThreshold(y_true, probs)
    thresholds = 0.05:0.01:0.95;
    bestPSS = -Inf;
    bestThresh = 0.5;
    
    for t = thresholds
        preds = double(probs >= t);
        a = sum(y_true == 1 & preds == 1); 
        b = sum(y_true == 0 & preds == 1); 
        c = sum(y_true == 1 & preds == 0); 
        d = sum(y_true == 0 & preds == 0); 
        
        if (a+c) > 0 && (b+d) > 0
            currentPSS = (a*d - b*c) / ((a + c) * (b + d));
            if currentPSS > bestPSS
bestPSS = currentPSS;
bestThresh = t;
end
end
end
end
function [PSS, ePSS, PSS_rand] = calculatePSSMetrics(y_true, y_pred)
a = sum(y_true == 1 & y_pred == 1);
b = sum(y_true == 0 & y_pred == 1);
c = sum(y_true == 1 & y_pred == 0);
d = sum(y_true == 0 & y_pred == 0);
n = a + b + c + d;
if (a+c) == 0 || (b+d) == 0 || n == 0
PSS = 0; ePSS = 0; PSS_rand = 0;
return;
end
PSS = (a*d - b*c) / ((a + c) * (b + d));
numerator = n^2 - 4 * (a + c) * (b + d) * (PSS^2);
denominator = 4 * n * (a + c) * (b + d);
if numerator < 0; numerator = 0; end
ePSS = (numerator / denominator)^(1/2);
a_r = (a + c) * (a + b) / n;
b_r = (b + d) * (a + b) / n;
c_r = (a + c) * (c + d) / n;
d_r = (b + d) * (c + d) / n;
PSS_rand = (a_r * d_r - b_r * c_r) / ((a_r + c_r) * (b_r + d_r));
end