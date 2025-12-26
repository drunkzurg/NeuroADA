% linear_classifier_demo.m
% Simple illustration of model construction and prediction

clear; clc; close all;

% Create synthetic 2D data
rng(1);
nTrain = 50; nTest = 20;
xTrain = [randn(nTrain,2)+1; randn(nTrain,2)-1];
yTrain = [ones(nTrain,1); zeros(nTrain,1)];

xTest = [randn(nTest,2)+1.2; randn(nTest,2)-1.2];
yTest = [ones(nTest,1); zeros(nTest,1)];

% Fit linear classifier
mdl = fitclinear(xTrain,yTrain,'Learner','logistic');

% Predict test set
ypred = predict(mdl,xTest);

% ---- Plot ----
figure('Color','w','Position',[200 100 500 400]);

% Decision boundary grid
[x1,x2] = meshgrid(linspace(-4,4,100));
Xgrid = [x1(:) x2(:)];
[~,score] = predict(mdl,Xgrid);
scoreGrid = reshape(score(:,2),size(x1));

% Plot decision boundary and points
contourf(x1,x2,scoreGrid,[0.5 0.5],'k','LineWidth',1.5); hold on;
contourf(x1,x2,scoreGrid,linspace(0,1,20),'LineStyle','none'); colormap("coolwarm");

% Training and test points
scatter(xTrain(yTrain==1,1),xTrain(yTrain==1,2),50,'r','filled','DisplayName','Train DS+');
scatter(xTrain(yTrain==0,1),xTrain(yTrain==0,2),50,'b','filled','DisplayName','Train DS−');
scatter(xTest(yTest==1,1),xTest(yTest==1,2),70,'r','^','filled','DisplayName','Test DS+');
scatter(xTest(yTest==0,1),xTest(yTest==0,2),70,'b','^','filled','DisplayName','Test DS−');

legend('Boundary','Train DS+','Train DS−','Test DS+','Test DS−','Location','bestoutside');
xlabel('Feature 1'); ylabel('Feature 2');
title('Linear classifier: Model Construction and Prediction');
axis equal tight;
