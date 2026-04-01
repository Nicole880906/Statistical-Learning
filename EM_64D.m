clear; clc;

data = load("./data/TrainingSamplesDCT_8_new.mat");
img = im2double(imread('./cheetah.bmp'));
img_mask = im2double(imread('./cheetah_mask.bmp'));
zigzag = load("./Zig-Zag Pattern.txt");

[h,w] = size(img);
BG = data.TrainsampleDCT_BG;
FG = data.TrainsampleDCT_FG;
p_bg = size(BG,1) / (size(BG,1)+size(FG,1));
p_fg = 1 - p_bg;

zigzags = zeros(h, w, 64);
for i = 1 : h-7
    for j = 1 : w-7
        block = dct2(img(i:i+7, j:j+7));
        z = block2zig(block,zigzag+1);
        zigzags(i,j,:) = z;
    end
end

C0 = 8;
iteration = 100;

BG_mu = containers.Map();
BG_si = containers.Map();
BG_pi = containers.Map();
FG_mu = containers.Map();
FG_si = containers.Map();
FG_pi = containers.Map();

disp("Training BG mixtures...");
for t = 1 : 5
    key = num2str(t);
    [mu, sigma, pi] = train_EM(BG, C0, iteration);
    BG_mu(key) = mu;
    BG_si(key) = sigma;
    BG_pi(key) = pi;
end

disp("Training FG mixtures...");
for t = 1 : 5
    key = num2str(t);
    [mu, sigma, pi] = train_EM(FG, C0, iteration);
    FG_mu(key) = mu;
    FG_si(key) = sigma;
    FG_pi(key) = pi;
end


dims = [1,2,4,8,16,24,32,40,48,56,64];
result1 = zeros(5,11,5);

disp("Evaluating 5×5 classifiers...");
for fgt = 1 : 5
    for bgt = 1 : 5
        for d = 1:length(dims)
            i = num2str(bgt);
            j = num2str(fgt);
            result1(bgt,d,fgt) = gmmError(BG_mu(i), FG_mu(j),BG_si(i), FG_si(j),BG_pi(i), FG_pi(j), zigzags, dims(d), p_bg, p_fg);
        end
    end
end

disp("Problem 1 done.");

C = [1,2,4,8,16,32];
BG_mu2 = containers.Map();
BG_si2 = containers.Map();
BG_pi2 = containers.Map();
FG_mu2 = containers.Map();
FG_si2 = containers.Map();
FG_pi2 = containers.Map();

disp("Training models for C = [1,2,4,8,16,32] ...");
for i = 1 : length(C)
    key = num2str(i);
    c = C(i);
    [m1,s1,p1] = train_EM(BG, c, iteration);
    [m2,s2,p2] = train_EM(FG, c, iteration);
    BG_mu2(key) = m1;
    BG_si2(key) = s1;
    BG_pi2(key) = p1;
    FG_mu2(key) = m2;
    FG_si2(key) = s2;
    FG_pi2(key) = p2;
end

result2 = zeros(length(C), length(dims));
for i = 1:length(C)
    key = num2str(i);
    for d = 1:length(dims)
        result2(i,d) = gmmError(BG_mu2(key), FG_mu2(key),BG_si2(key), FG_si2(key),BG_pi2(key), FG_pi2(key),zigzags, dims(d), p_bg, p_fg);
    end
end

disp("Problem 2 done.");

for b = 1:5      % BG models
    for f = 1:5  % FG models
        figure; 
        plot(dims, squeeze(result1(b, :, f)), '-o', 'LineWidth', 2);
        xlabel('Dim');
        ylabel('Error');
        title(sprintf('Classifier BG-%d vs FG-%d', b, f));
        grid on;
    end
end


figure;
plot(dims, result2', '-o', 'LineWidth', 2);
xlabel('Dim');
ylabel('Error');
title('Error vs Dimension for Different C');
legend('C=1','C=2','C=4','C=8','C=16','C=32','Location','best');
grid on;


function err = gmmError(muBG, muFG, siBG, siFG, piBG, piFG, zigzags, dim, p_bg, p_fg)
    [h,w,~] = size(zigzags);
    mask = zeros(h,w);
    for i = 1 : h-7
        for j = 1 : w-7
            x = squeeze(zigzags(i,j,1:dim))';
            
            L_BG = 0;
            for k = 1:size(muBG,1)
                sig = diag(siBG(1:dim,1:dim,k))';
                L_BG = L_BG + piBG(k) * mvnpdf_diag(x, muBG(k,1:dim), sig);
            end
    
            L_FG = 0;
            for k = 1:size(muFG,1)
                sig = diag(siFG(1:dim,1:dim,k))';
                L_FG = L_FG + piFG(k) * mvnpdf_diag(x, muFG(k,1:dim), sig);
            end
    
            if L_FG*p_fg >= L_BG*p_bg
                mask(i,j) = 1;
            end
        end
    end
    
    % compute error
    gt = im2double(imread('./cheetah_mask.bmp'));
    diff = (mask ~= gt);
    err = sum(diff(:)) / numel(gt);
end

function p = mvnpdf_diag(x, mu, sigma)
    sigma = sigma(:)' + 1e-10;
    log_p = -0.5 * (sum(log(2*pi*sigma)) + sum(((x - mu).^2)./sigma));
    p = exp(log_p);
end

function h = E_step(X, mu, sigma, pi)
    
    [N,~] = size(X);
    C = size(mu,1);
    h = zeros(N,C);
    
    for k = 1 : C
        si = diag(sigma(:,:,k))';
        for n = 1 : N
            h(n,k) = mvnpdf_diag(X(n,:), mu(k,:), si);
        end
        h(:,k) = h(:,k) * pi(k);
    end
    
    h = h ./ sum(h,2);
end

function [mu,si,pi] = M_step(X, h, mu0)
    
    [n,d] = size(X);
    C = size(h,2);
    
    pi = sum(h)/n;
    mu = zeros(C,d);
    si = zeros(d,d,C);
    
    for k = 1 : C
        mu(k,:) = sum(h(:,k).*X) / sum(h(:,k));
        v = sum(((X - mu(k,:)).^2).*h(:,k)) / sum(h(:,k));
        si(:,:,k) = diag(v + 1e-10);
    end
end

function [mu0,sigma0,pi0] = train_EM(x, C, it)
    
    [n,d] = size(x);
    
    mu0 = x(randi(n,1,C),:);

    sigma0 = zeros(d,d,C);
    for k = 1 : C
        sigma0(:,:,k) = diag(rand(1,d) + 1e-6);
    end
    
    pi0 = rand(1,C);
    pi0 = pi0 / sum(pi0);
    pre_mu = mu0(:,1);
    
    for i = 1 : it
        h = E_step(x, mu0, sigma0, pi0);
        [mu0, sigma0, pi0] = M_step(x, h, mu0);
    
        if sum(abs((mu0(:,1) - pre_mu) ./ pre_mu)) < 0.01
            break;
        end

        pre_mu = mu0(:,1);
    end
end

function z = block2zig(block,zigzag)
    for i = 1 : 64
        [r,w]=find(zigzag == i);
        z(i) = block(r,w);
    end
end
