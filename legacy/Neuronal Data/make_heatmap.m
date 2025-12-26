% make_heatmap_extinction_verified.m
% Reproduce dmPFC extinction heatmaps (Harris et al. 2025)

clear; clc; close all;

%% ---- Select file ----
filename = 'PFC_con_6.mat';   % or 'PFC_str_6.mat'
S = load(filename);
M = S.(erase(filename,'.mat'));   % variable name matches file

%% ---- Parse columns ----
ratID     = M(:,1);
unitID    = M(:,2);
trialNum  = M(:,3);
trialType = M(:,4);   % DS- = 0, DS+ = 1
behavior  = M(:,5);
activity  = M(:,6:105);  % z-scored firing (100 bins)

binsPerTrial = 100;
uniqueUnits  = unique(unitID);
nUnits       = numel(uniqueUnits);

timeAxis = linspace(-1,4,binsPerTrial);

%% ---- Preallocate ----
DSplus_mean = nan(binsPerTrial,nUnits);
DSminus_mean = nan(binsPerTrial,nUnits);

for u = 1:nUnits
    thisIdx = unitID == uniqueUnits(u);

    % Extract all DS+ and DS- trials for this neuron
    dsPlusRows = thisIdx & trialType==1;
    dsMinusRows = thisIdx & trialType==0;

    % Each neuron contributes (trials x bins)
    plusData = activity(dsPlusRows,:);
    minusData = activity(dsMinusRows,:);

    % Average across trials for each time bin
    DSplus_mean(:,u)  = mean(plusData,1,'omitnan')';
    DSminus_mean(:,u) = mean(minusData,1,'omitnan')';
end

%% ---- Sort neurons by DS+ mean 0–3.5 s ----
windowBins = 21:90;
[~,sortIdx] = sort(mean(DSplus_mean(windowBins,:),1));
DSplus_sorted = DSplus_mean(:,sortIdx);
DSminus_sorted = DSminus_mean(:,sortIdx);

%% ---- Plot ----
figure('Position',[200 100 600 500]);

subplot(2,1,1)
imagesc(timeAxis,1:nUnits,DSplus_sorted',[-3 3]);
colormap jet; colorbar; caxis([-3 3]);
title([filename '  DS+']);
ylabel('Neurons (sorted)');
xline(0,'k','Cue','LineWidth',1);
xline(3,'k','Lever','LineWidth',1);

subplot(2,1,2)
imagesc(timeAxis,1:nUnits,DSminus_sorted',[-3 3]);
colormap jet; caxis([-3 3]);
xlabel('Time (s) from cue onset');
ylabel('Neurons (sorted)');
title([filename '  DS−']);
xline(0,'k','Cue','LineWidth',1);
xline(3,'k','Lever','LineWidth',1);

sgtitle('dmPFC extinction ses');

