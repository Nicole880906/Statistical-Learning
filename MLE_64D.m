clear;
clc;

% a) Calculate Prior probabilities
file = load("./data/TrainingSamplesDCT_8_new.mat");
fgData = file.TrainsampleDCT_FG;
bgData = file.TrainsampleDCT_BG;
fgSize = size(fgData,1);
bgSize = size(bgData,1);
P_cheetah = fgSize / (fgSize + bgSize);
P_grass = bgSize / (fgSize + bgSize);

figure;
bar(["P_Y(Cheetah)", "P_Y(Grass)"], [P_cheetah;P_grass]);
ylabel('Probabilities');
title('Prior Probabilities');

% b) Compute the MLE for the parameters of the class conditional densities
mean_cheetah = zeros(1,64);
mean_grass = zeros(1,64);
var_c = zeros(64,64);
var_g = zeros(64,64);

for i = 1 : 64
    mean_cheetah(i) = mean(fgData(:,i));
    mean_grass(i) = mean(bgData(:,i));
end
cheetah_x_u = fgData - mean_cheetah;
var_c = cheetah_x_u' * cheetah_x_u / fgSize;
grass_x_u = bgData - mean_grass;
var_g = grass_x_u' * grass_x_u / bgSize;

separability = zeros(1,64);
figure;
for i = 1 : 64
    subplot(8,8,i);
    mean_c = mean_cheetah(i);
    sigma_c = sqrt(var_c(i,i));
    mean_g = mean_grass(i);
    sigma_g = sqrt(var_g(i,i));

    x_min = min(mean_c - 4 * sigma_c, mean_g - 4 * sigma_g);
    x_max = max(mean_c + 4 * sigma_c, mean_g + 4 * sigma_g);
    x_range = linspace(x_min, x_max, 200);

    y_c = (1/(sigma_c * sqrt(2 * pi))) * exp(-((x_range - mean_c).^2) / (2 * sigma_c^2));
    plot(x_range,y_c,"r-");
    hold on;
    y_g = (1/(sigma_g * sqrt(2 * pi))) * exp(-((x_range - mean_g).^2) / (2 * sigma_g^2));
    plot(x_range,y_g,"b-");
    
    title(sprintf('X_{%d}',i));
    ylabel("P(x|i)");
    hold off;

    mean_Diff = abs(mean_c - mean_g);
    var_Diff = sqrt(0.5 * (var_c(i,i) + var_g(i,i)));
    separability(i) = mean_Diff/var_Diff;
end

[~, best_idx] = maxk(separability, 8);
[~, worst_idx] = mink(separability, 8);

figure;
for i = 1 : 8
    subplot(2,4,i);
    j = best_idx(i);
    mean_c = mean_cheetah(j);
    sigma_c = sqrt(var_c(j,j));
    mean_g = mean_grass(j);
    sigma_g = sqrt(var_g(j,j));

    x_min = min(mean_c - 4 * sigma_c, mean_g - 4 * sigma_g);
    x_max = max(mean_c + 4 * sigma_c, mean_g + 4 * sigma_g);
    x_range = linspace(x_min, x_max, 200);

    y_c = (1/(sigma_c * sqrt(2 * pi))) * exp(-((x_range - mean_c).^2) / (2 * sigma_c^2));
    plot(x_range,y_c,"r-");
    hold on;
    y_g = (1/(sigma_g * sqrt(2 * pi))) * exp(-((x_range - mean_g).^2) / (2 * sigma_g^2));
    plot(x_range,y_g,"b-");
    
    title(sprintf('X_{%d}',j));
    ylabel("P(x|i)");
    hold off;
end

figure;
for i = 1 : 8
    subplot(2,4,i);
    j = worst_idx(i);
    mean_c = mean_cheetah(j);
    sigma_c = sqrt(var_c(j,j));
    mean_g = mean_grass(j);
    sigma_g = sqrt(var_g(j,j));

    x_min = min(mean_c - 4 * sigma_c, mean_g - 4 * sigma_g);
    x_max = max(mean_c + 4 * sigma_c, mean_g + 4 * sigma_g);
    x_range = linspace(x_min, x_max, 200);

    y_c = (1/(sigma_c * sqrt(2 * pi))) * exp(-((x_range - mean_c).^2) / (2 * sigma_c^2));
    plot(x_range,y_c,"r-");
    hold on;
    y_g = (1/(sigma_g * sqrt(2 * pi))) * exp(-((x_range - mean_g).^2) / (2 * sigma_g^2));
    plot(x_range,y_g,"b-");
    
    title(sprintf('X_{%d}',j));
    ylabel("P(x|i)");
    hold off;
end

% c) Classify the locations of the cheetah image
img = im2double(imread("cheetah.bmp"));
zigzag = load("Zig-Zag Pattern.txt");
[img_h, img_w] = size(img);

mean_c_8d = mean_cheetah(best_idx);
mean_g_8d = mean_grass(best_idx);
var_c_8d = var_c(best_idx,best_idx);
var_g_8d = var_g(best_idx,best_idx);

mask_64 = zeros(img_h-7,img_w-7);
mask_8 = zeros(img_h-7, img_w-7);

for i = 1 : img_h-7
    for j = 1 : img_w-7
        block = img(i:i+7,j:j+7);
        block = dct2(block);
        arr_64d = block2zig(block,zigzag+1);
        arr_8d = arr_64d(best_idx);
        diff_c_64d = arr_64d - mean_cheetah;
        diff_g_64d = arr_64d - mean_grass;
        diff_c_8d = arr_8d - mean_c_8d;
        diff_g_8d = arr_8d - mean_g_8d;
        g_c = -0.5 * log(det(var_c)) - 0.5 * (diff_c_64d * inv(var_c) * diff_c_64d') + log(P_cheetah);
        g_g = -0.5 * log(det(var_g)) - 0.5 * (diff_g_64d * inv(var_g) * diff_g_64d') + log(P_grass);
        g_c_best = -0.5 * log(det(var_c_8d)) - 0.5 * (diff_c_8d * inv(var_c_8d) * diff_c_8d') + log(P_cheetah);
        g_g_best = -0.5 * log(det(var_g_8d)) - 0.5 * (diff_g_8d * inv(var_g_8d) * diff_g_8d') + log(P_grass);
        if g_c >= g_g
            mask_64(i,j) = 1;
        else
            mask_64(i,j) = 0;
        end
        if g_c_best >= g_g_best
            mask_8(i,j) = 1;
        else
            mask_8(i,j) = 0;
        end
    end
end

figure;
subplot(1,2,1);
imagesc(mask_64);
colormap(gray(255));
title("Predicted map(64D)");
subplot(1,2,2);
imagesc(mask_8);
colormap(gray(255));
title("Predicted map(8D)");

real_mask = im2double(imread("cheetah_mask.bmp"));
real_mask = real_mask(1:img_h-7,1:img_w-7);
error = sum(sum(mask_64 ~= real_mask))/numel(real_mask);
error_best = sum(sum(mask_8 ~= real_mask))/numel(real_mask);
fprintf("\nError Rate(64D) = %.3f", error);
fprintf("\nError Rate(8D) = %.3f\n", error_best);


function arr = block2zig(block,zigzag)
    for i = 1 : 64
        [r,w]=find(zigzag == i);
        arr(i) = block(r,w);
    end
end