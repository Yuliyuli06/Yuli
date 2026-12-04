clear; clc; close all;

model = {'Logistic','SVM','Random Forest','LDA','Persistence'};

% Mean_Test_PSS dari hasil evaluasi terbaru
PSS = [0.32189 0 0.23978 0.053592 -0.047456];

figure('Color','w');
b = bar(PSS,'FaceColor','flat');

% Warna setiap model
warna = [0.00 0.45 0.74;   % Biru
         0.93 0.49 0.19;   % Oranye
         0.93 0.69 0.13;   % Kuning
         0.49 0.18 0.56;   % Ungu
         0.75 0.22 0.17];  % Merah

b.CData = warna;

hold on;
yline(0,'k-');
grid on;
box on;

set(gca,'XTick',1:5,'XTickLabel',model);
ylabel('Peirce Skill Score (PSS)');
title('PSS Testing Antar Model EWS');

% Angka pada setiap batang
for i = 1:length(PSS)
    if PSS(i) >= 0
        text(i,PSS(i)+0.006,sprintf('%.5f',PSS(i)), ...
            'HorizontalAlignment','center', ...
            'VerticalAlignment','bottom');
    else
        text(i,PSS(i)-0.004,sprintf('%.6f',PSS(i)), ...
            'HorizontalAlignment','center', ...
            'VerticalAlignment','top');
    end
end

% Legenda setiap model
h = gobjects(5,1);
for i = 1:5
    h(i) = bar(nan,nan,'FaceColor',warna(i,:));
end

legend(h,model,'Location','northeast');

ylim([-0.08 0.38]);
exportgraphics(gcf,'PSS_EWS.png','Resolution',300);