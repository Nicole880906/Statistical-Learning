clear;
clc;

% a) Prior Probabilities
file = load("./data/TrainingSamplesDCT_8.mat");
fgData = file.TrainsampleDCT_FG;
bgData = file.TrainsampleDCT_BG;
fgSize = size(fgData,1);
bgSize = size(bgData,1);
P_cheetah = fgSize / (fgSize + bgSize);
P_grass = bgSize / (fgSize + bgSize);
fprintf("\nPrior probabilities");
fprintf("\nP_cheetah = %.3f",P_cheetah);
fprintf("\nP_grass = %.3f",P_grass);


% b) Conditional Probabilities
fgSecondLargeCoff = zeros(fgSize,1);
for i = 1 : fgSize
    fgSecondLargeCoff(i) = findSecondLarge(fgData(i, :));
end
bgSecondLargeCoff = zeros(bgSize,1);
for j = 1:bgSize
    bgSecondLargeCoff(j) = findSecondLarge(bgData(j, :));
end
P_x_cheetah = histcounts(fgSecondLargeCoff,1:65,'Normalization','probability');
P_x_grass = histcounts(bgSecondLargeCoff,1:65,'Normalization','probability');

figure;
subplot(1,2,1);
bar(1:64, [P_x_cheetah;P_x_grass]);
legend('Cheetah','Grass');
xlabel('DCT coefficients');
ylabel('Probabilities');
title('Conditional Probabilities P X|Y(x|cheetah) and P X|Y(x|grass)');


% c) Classification
zigzag = load("Zig-Zag Pattern.txt");
cheetahImg = im2double(imread("cheetah.bmp"));
paddedImg = padarray(cheetahImg, [3 3], 'symmetric', 'pre');
paddedImg = padarray(paddedImg, [4 4], 'symmetric', 'post');

[r, c] = size(cheetahImg);
mask = zeros(r,c);
for i=1:r
    for j = 1:c
        block = paddedImg((i:i+7),(j:j+7));
        dctBlock = dct2(block);
        secIdx = SecondLargeZigZagIdx(dctBlock, zigzag);
        px_fg = P_x_cheetah(secIdx);
        px_bg = P_x_grass(secIdx);
        if px_fg * P_cheetah >= px_bg * P_grass
            mask(i,j) = 1;
        else
            mask(i,j) = 0;
        end
    end
end

subplot(1,2,2);
imagesc(mask);
colormap(gray(255));
title("Predicted Mask");


% d) Compute Error
real_mask = im2double(imread("cheetah_mask.bmp"));
error = sum(sum(mask ~= real_mask))/numel(real_mask);
fprintf("\n\n\nError Rate = %.3f\n", error);


% Functions
function ans = findSecondLarge(vector)
    [val,index] = maxk(abs(vector),2);
    ans = index(2);
end

function ans = SecondLargeZigZagIdx(matrix,zigzag)
    vec = abs(reshape(matrix',1,[]));
    [val,index] = maxk(vec,2);
    r = floor((index(2)-1)/8)+1;
    c = mod(index(2)-1,8)+1;
    ans = zigzag(r,c)+1;
end
