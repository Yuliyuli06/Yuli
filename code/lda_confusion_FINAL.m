%% Yuli
%% H0612310004
%% Lab Hidrometeorology
%% CONFUSION MATRIX LDA 

clear; clc; close all;

load('LDA_Confusion_Data.mat');

y = YTest_LDA_all(:);
p = predTest_LDA_all(:);

Hit  = sum(y == 1 & p == 1);
FA   = sum(y == 0 & p == 1);
Miss = sum(y == 1 & p == 0);
CR   = sum(y == 0 & p == 0);

CM = [Hit Miss; FA CR];

PSS = (Hit*CR - FA*Miss) / ((Hit+Miss)*(FA+CR));

fprintf('Hit=%d | FA=%d | Miss=%d | CR=%d | Total=%d | PSS=%.4f\n', ...
    Hit, FA, Miss, CR, sum(CM(:)), PSS);

figure('Color','w');
imagesc(CM);

blueMap = [linspace(0.88,0.05,256)', ...
           linspace(0.94,0.25,256)', ...
           linspace(1.00,0.65,256)'];
colormap(blueMap);
colorbar;
axis equal tight;

set(gca, ...
    'XTick',1:2, 'XTickLabel',{'Prediksi Blackout','Prediksi Normal'}, ...
    'YTick',1:2, 'YTickLabel',{'Aktual Blackout','Aktual Normal'});

title(sprintf('LDA Confusion Matrix | PSS=%.4f', PSS));
xlabel('Hasil Prediksi');
ylabel('Observasi Aktual');

labels = {sprintf('HIT\n%d',Hit),  sprintf('MISS\n%d',Miss); ...
          sprintf('FALSE ALARM\n%d',FA), sprintf('CORRECT REJECTION\n%d',CR)};

for r = 1:2
    for c = 1:2
        % teks putih hanya pada sel yang gelap agar terbaca
        if CM(r,c) > 0.6*max(CM(:)), tcol = 'w'; else, tcol = 'k'; end
        text(c, r, labels{r,c}, 'HorizontalAlignment','center', ...
            'FontWeight','bold', 'Color',tcol, 'FontSize',10);
    end
end

exportgraphics(gcf, 'Confusion_Matrix_LDA.png', 'Resolution', 300);
