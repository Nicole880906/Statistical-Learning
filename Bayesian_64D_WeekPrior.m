clear;
clc;

data = load("./data/TrainingSamplesDCT_subsets_8.mat");
prior1 = load("./data/Prior_1.mat");
prior2 = load("./data/Prior_2.mat");
alpha = load("./data/alpha.mat").alpha;
zigzag = load("./Zig-Zag Pattern.txt");
testImg = im2double(imread("./cheetah.bmp"));
real_mask = im2double(imread("./cheetah_mask.bmp"));

[h, w] = size(testImg);
real_mask = real_mask(1:h-7,1:w-7);
pred_mask = zeros(h-7,w-7);
map_mask = zeros(h-7,w-7);
ml_mask = zeros(h-7,w-7);
pred_err = zeros(4,length(alpha));
map_err = zeros(4,length(alpha));
ml_err = zeros(4,length(alpha));
strategy2_mu0 = zeros(1,64);
strategy2_mu0(1)=2;

for d = 1 : 4
    data_name_BG = "D"+string(d)+"_BG";
    data_name_FG = "D"+string(d)+"_FG";
    fprintf("\ndata %d", d);
    % figure;
    for a = 1 : length(alpha)    
        BG = data.(data_name_BG);
        BG_num = size(BG,1);
        BG_mu = mean(BG);   %BG ML mean
        BG_sigma = (BG - BG_mu)' * (BG - BG_mu) / BG_num;   %BG ML covariance
        BG_mu0 = strategy2_mu0;     % BG prior covariance
        BG_sigma0 = diag(prior1.W0 * alpha(a));  % prior covariance
        BG_sigma1 = inv(inv(BG_sigma0) + BG_num * inv(BG_sigma));  % BG posterior covariance
        BG_mu1 = BG_sigma1 * (inv(BG_sigma0) * BG_mu0' + BG_num * inv(BG_sigma) * BG_mu');   % BG posterior mean
        
        FG = data.(data_name_FG);
        FG_num = size(FG,1);
        FG_mu = mean(FG);   %FG ML mean
        FG_sigma = (FG - FG_mu)' * (FG - FG_mu) / FG_num;   %BG ML covariance
        FG_mu0 = strategy2_mu0;     % BG prior covariance
        FG_sigma0 = diag(prior1.W0 * alpha(a));  %prior covariance
        FG_sigma1 = inv(inv(FG_sigma0) + FG_num * inv(FG_sigma));  % BG posterior covariance
        FG_mu1 = FG_sigma1 * (inv(FG_sigma0) * FG_mu0' + FG_num * inv(FG_sigma) * FG_mu');   % BG posterior mean
        
        PY_BG = BG_num / (BG_num + FG_num);
        PY_FG = FG_num / (BG_num + FG_num);
        
        % Predictive distribution mask
        for i = 1 : h-7
            for j = 1 : w-7
                block = dct2(testImg(i:i+7,j:j+7));
                arr = block2zig(block,zigzag+1);
                
                P_BG_pre = my_mvnpdf(arr, BG_mu1', BG_sigma + BG_sigma1) * PY_BG;
                P_FG_pre = my_mvnpdf(arr, FG_mu1', FG_sigma + FG_sigma1) * PY_FG;
                
                P_BG_map = my_mvnpdf(arr, BG_mu1', BG_sigma) * PY_BG;
                P_FG_map = my_mvnpdf(arr, FG_mu1', FG_sigma) * PY_FG;
                
                P_BG_ml = my_mvnpdf(arr, BG_mu, BG_sigma) * PY_BG;
                P_FG_ml = my_mvnpdf(arr, FG_mu, FG_sigma) * PY_FG;
                if P_FG_pre >= P_BG_pre
                    pred_mask(i,j) = 1;
                end
                if P_FG_map >= P_BG_map
                    map_mask(i,j) = 1;
                end
                if P_FG_ml >= P_BG_ml
                    ml_mask(i,j) = 1;
                end
            end
        end
        
        % predictive distribution error
        pred_err(d,a) = sum(sum(pred_mask ~= real_mask))/numel(real_mask);
        subplot(6,5,a);
        imagesc(pred_mask);
        colormap(gray(255));
        title(sprintf('Predictive distribution\nalpha: %g error: %g', alpha(a), pred_err(d,a)));
        fprintf("\na = %d pred_error done", alpha(a));
    
        % MAP error
        map_err(d,a) = sum(sum(map_mask ~= real_mask))/numel(real_mask);
        subplot(6,5,a+10);
        imagesc(map_mask);
        colormap(gray(255));
        title(sprintf('Map\nalpha: %g error: %g', alpha(a), map_err(d,a)));
        fprintf("\na = %d map_error done", alpha(a));
        
        % ML mask
        ml_err(d,a) = sum(sum(ml_mask ~= real_mask))/numel(real_mask);
        subplot(6,5,a+20);
        imagesc(ml_mask);
        colormap(gray(255));
        title(sprintf('ML\nalpha: %g error: %g', alpha(a), ml_err(d,a)));
        fprintf("\na = %d ml_error done", alpha(a));
    end

    figure;
    hold on;
    title("Error (Predictive v.s. MAP v.s. ML)");
    xlabel("Alpha(log)");
    ylabel("error");
    
    semilogx(alpha,pred_err(d,:),'g-*','DisplayName','Predictive Distribution');
    semilogx(alpha,map_err(d,:),'m-o','DisplayName','MAP Approximation');
    semilogx(alpha,ml_err(d,:),'c-x','DisplayName','Maximum Likelihood');
    set(gca,'XScale','log');
    legend('show');
    hold off;

end

function p = my_mvnpdf(x, mu, sigma)
  d = numel(mu);
  diff = x - mu;
  p = exp(-0.5 * diff * inv(sigma) * diff') / sqrt((2*pi)^d * det(sigma));
end

function arr = block2zig(block,zigzag)
    for i = 1 : 64
        [r,w]=find(zigzag == i);
        arr(i) = block(r,w);
    end
end