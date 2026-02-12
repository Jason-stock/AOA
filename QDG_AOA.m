function [Best_FF, Best_P, Conv_curve] = QDG_AOA(N, M_Iter, LB, UB, Dim, F_obj)
% QDG-AOA: Quantum Dynamic Gaussian Arithmetic Optimization Algorithm (極速優化版)
% 效能優化：利用預計算 CDF 與矩陣向量化，移除耗時的迴圈與數值積分

    % --- 初始化 ---
    Best_P = zeros(1, Dim);
    Best_FF = inf;
    Conv_curve = zeros(1, M_Iter);
    
    X = initialization(N, Dim, UB, LB);
    Xnew = X;
    Ffun = zeros(1, N);
    
    Limit = round(0.05 * M_Iter); 
    Stagnation_Count = zeros(N, 1); 
    
    if length(LB) == 1
        Space_Size = (UB - LB) * ones(1, Dim);
    else
        Space_Size = UB - LB;
    end
    
    % =========================================================
    % 🚀 [效能優化核心] 預計算波函數的 CDF (只執行一次)
    % =========================================================
    max_r = 40; % 定義理論最大範圍
    r_grid = linspace(0, max_r, 1000); 
    
    % 1s 基態 (開採) & 3s 激發態 (探索) PDF
    pdf_1s = (r_grid.^2) .* exp(-2 .* r_grid);
    pdf_3s = (r_grid.^2) .* (27 - 18.*r_grid + 2.*(r_grid.^2)).^2 .* exp(-2.*r_grid./3);
    
    % 預計算 1s 波函數 CDF 與反函數對應表
    cdf_1s = cumtrapz(r_grid, pdf_1s);
    cdf_1s = cdf_1s / cdf_1s(end);
    [cdf_1s_uniq, idx_1s] = unique(cdf_1s, 'last');
    r_1s_uniq = r_grid(idx_1s);
    
    % 預計算 3s 波函數 CDF 與反函數對應表
    cdf_3s = cumtrapz(r_grid, pdf_3s);
    cdf_3s = cdf_3s / cdf_3s(end);
    [cdf_3s_uniq, idx_3s] = unique(cdf_3s, 'last');
    r_3s_uniq = r_grid(idx_3s);
    % =========================================================
    
    % --- 基礎參數設定 ---
    MOP_Max = 0.9;   
    MOP_Min = 0.2;
    Alpha_Base = 5.0;
    Alpha_Sigma_Start = 1.0; 
    
    for i = 1:N
        Ffun(1, i) = F_obj(X(i, :));  
        if Ffun(1, i) < Best_FF
            Best_FF = Ffun(1, i);
            Best_P = X(i, :);
        end
    end
    
    % --- 主迴圈 ---
    for C_Iter = 1 : M_Iter
        Progress_Ratio = (1 - C_Iter / M_Iter);
        
        Current_Alpha_Sigma = Alpha_Sigma_Start * Progress_Ratio;
        Alpha = max(0.1, Alpha_Base + Current_Alpha_Sigma * randn()); 
        
        if C_Iter == M_Iter
            Alpha = Alpha_Base;
        end
        
        MOP = 1 - ((C_Iter)^(1/Alpha) / (M_Iter)^(1/Alpha));
        MOA = MOP_Min + C_Iter * ((MOP_Max - MOP_Min) / M_Iter);
        
        % 取得當前群體邊界距離 (作為動態自適應限縮)
        [~, worst_idx] = max(Ffun); 
        Worst_P = X(worst_idx, :);
        Distance_BW = abs(Best_P - Worst_P); 
        
        for i = 1:N
            if Stagnation_Count(i) > Limit
                X(i, :) = LB + rand(1, Dim) .* Space_Size;
                Stagnation_Count(i) = 0; 
                
                Ffun(1, i) = F_obj(X(i, :));
                if Ffun(1, i) < Best_FF
                    Best_FF = Ffun(1, i);
                    Best_P = X(i, :);
                end
                continue; 
            end
            
            Dir_Sign = sign(rand(1, Dim) - 0.5); 
            r1 = rand();
            
            % 🚀 向量化生成 1xDim 的隨機機率 U
            U = rand(1, Dim); 
            
            if r1 > MOA 
                % [探索] 任意原子核 + 3s 波函數
                rand_idx = randi([1, N]);
                Nucleus = X(rand_idx, :); 
                
                % 🚀 O(1) 向量化插值與縮放，取代迴圈
                base_R = interp1(cdf_3s_uniq, r_3s_uniq, U);
                R_distance = base_R .* (Distance_BW ./ max_r);
                
            else
                % [開採] 最佳解原子核 + 1s 波函數
                Nucleus = Best_P; 
                
                % 🚀 O(1) 向量化插值與縮放，取代迴圈
                base_R = interp1(cdf_1s_uniq, r_1s_uniq, U);
                R_distance = base_R .* (Distance_BW ./ max_r);
            end               
            
            Xnew(i, :) = Nucleus + Dir_Sign .* R_distance;
            
            % 邊界檢查
            Flag_UB = Xnew(i, :) > UB; 
            Flag_LB = Xnew(i, :) < LB; 
            Xnew(i, :) = (Xnew(i, :) .* (~(Flag_UB + Flag_LB))) + UB .* Flag_UB + LB .* Flag_LB;
     
            Ffun_new = F_obj(Xnew(i, :));
            
            if Ffun_new < Ffun(1, i)
                X(i, :) = Xnew(i, :);
                Ffun(1, i) = Ffun_new;
                Stagnation_Count(i) = 0; 
                
                if Ffun(1, i) < Best_FF
                    Best_FF = Ffun(1, i);
                    Best_P = X(i, :);
                end
            else
                Stagnation_Count(i) = Stagnation_Count(i) + 1;
            end
        end
        Conv_curve(C_Iter) = Best_FF;
    end
end