function [Best_FF, Best_P, Conv_curve] = QDG_AOA(N, M_Iter, LB, UB, Dim, F_obj)
% QDG-AOA: Quantum Dynamic Gaussian AOA (Vectorized & Sign-Flipped)
% 修正 1: 強制擴展 LB/UB 為矩陣，解決維度索引錯誤。
% 修正 2: 加入 +/- 1 隨機符號，讓氫原子擾動具有方向性 (50% 機率反向)。

    % --- 初始化 ---
    Best_P = zeros(1, Dim);
    Best_FF = inf;
    Conv_curve = zeros(1, M_Iter);
    
    X = initialization(N, Dim, UB, LB);
    Ffun = zeros(N, 1); 
    
    % 預先計算所有粒子的適應度
    for i = 1:N
        Ffun(i) = F_obj(X(i, :));
        if Ffun(i) < Best_FF
            Best_FF = Ffun(i);
            Best_P = X(i, :);
        end
    end
    
    % --- 基礎參數 ---
    MOP_Max = 0.9;
    MOP_Min = 0.2;
    C_Iter = 1;
    
    % --- 雙擾動參數 ---
    Alpha_Base = 5.0; Alpha_Sigma_Start = 1.0; 
    Mu_Base = 0.4999999999999999;  Mu_Sigma_Start = 0.1;   

    % =========================================================================
    % [優化] 預計算氫原子 CDF
    % =========================================================================
    % 1s 數據 (Exploitation)
    r_1s = linspace(0, 10, 1000); 
    pdf_1s = (r_1s.^2) .* exp(-2 * r_1s);
    [cdf_1s_clean, r_1s_clean] = prepare_cdf(r_1s, pdf_1s); 
    max_r_1s = max(r_1s);

    % 3s 數據 (Exploration)
    r_3s = linspace(0, 40, 1000);
    term_3s = (1 - (2*r_3s)/3 + (2*(r_3s.^2))/27).^2;
    pdf_3s = (r_3s.^2) .* term_3s .* exp(-2 * r_3s / 3);
    [cdf_3s_clean, r_3s_clean] = prepare_cdf(r_3s, pdf_3s); 
    max_r_3s = max(r_3s);
    
    % --- 主迴圈 ---
    while C_Iter < M_Iter + 1
        
        Progress_Ratio = (1 - C_Iter / M_Iter);
        
        % 動態參數生成
        Alpha = max(0.1, Alpha_Base + (Alpha_Sigma_Start * Progress_Ratio) * randn());
        Mu = Mu_Base + (Mu_Sigma_Start * Progress_Ratio) * randn();
        if C_Iter == M_Iter, Alpha = Alpha_Base; Mu = Mu_Base; end
        
        % MOP & MOA
        MOP = 1 - ((C_Iter)^(1/Alpha) / (M_Iter)^(1/Alpha));
        MOA = MOP_Min + C_Iter * ((MOP_Max - MOP_Min) / M_Iter);
        
        % =====================================================================
        % [矩陣向量化位置更新]
        % =====================================================================
        
        % 1. 生成隨機矩陣
        R1 = rand(N, Dim);
        R2 = rand(N, Dim);
        R3 = rand(N, Dim);
        U_hydro = rand(N, Dim); 
        
        % 2. 擴展 Best_P
        Best_P_Mat = repmat(Best_P, N, 1);
        
        % 3. 擴展邊界 (解決 Error: Matrix indexing with scalar)
        if size(LB, 2) == 1
            LB_Mat = repmat(LB, N, Dim); 
            UB_Mat = repmat(UB, N, Dim); 
        else
            LB_Mat = repmat(LB, N, 1); 
            UB_Mat = repmat(UB, N, 1);
        end
        
        % 4. 建立遮罩
        Mask_Explore = R1 > MOA;
        Mask_Exploit = ~Mask_Explore;
        
        Mask_Div = Mask_Explore & (R2 < 0.5); 
        Mask_Mul = Mask_Explore & (R2 >= 0.5);
        Mask_Sub = Mask_Exploit & (R3 < 0.5); 
        Mask_Add = Mask_Exploit & (R3 >= 0.5);
        
        % 5. 計算基礎 AOA 位置 (X_temp)
        X_temp = zeros(N, Dim);
        
        % Division
        if any(Mask_Div(:))
            X_temp(Mask_Div) = Best_P_Mat(Mask_Div) ./ (MOP + eps) .* ((UB_Mat(Mask_Div) - LB_Mat(Mask_Div)) * Mu + LB_Mat(Mask_Div));
        end
        % Multiplication
        if any(Mask_Mul(:))
            X_temp(Mask_Mul) = Best_P_Mat(Mask_Mul) .* MOP .* ((UB_Mat(Mask_Mul) - LB_Mat(Mask_Mul)) * Mu + LB_Mat(Mask_Mul));
        end
        % Subtraction
        if any(Mask_Sub(:))
            X_temp(Mask_Sub) = Best_P_Mat(Mask_Sub) - MOP .* ((UB_Mat(Mask_Sub) - LB_Mat(Mask_Sub)) * Mu + LB_Mat(Mask_Sub));
        end
        % Addition
        if any(Mask_Add(:))
            X_temp(Mask_Add) = Best_P_Mat(Mask_Add) + MOP .* ((UB_Mat(Mask_Add) - LB_Mat(Mask_Add)) * Mu + LB_Mat(Mask_Add));
        end
        
        % 6. [氫原子擾動] 向量化採樣
        r_sample_matrix = zeros(N, Dim);
        
        % 插值取得半徑
        if any(Mask_Explore(:))
            r_sample_matrix(Mask_Explore) = interp1(cdf_3s_clean, r_3s_clean, U_hydro(Mask_Explore), 'linear', 'extrap');
        end
        if any(Mask_Exploit(:))
            r_sample_matrix(Mask_Exploit) = interp1(cdf_1s_clean, r_1s_clean, U_hydro(Mask_Exploit), 'linear', 'extrap');
        end
        
        % 歸一化半徑 (Magnitude)
        Ratio_Mat = zeros(N, Dim);
        Ratio_Mat(Mask_Explore) = r_sample_matrix(Mask_Explore) / max_r_3s;
        Ratio_Mat(Mask_Exploit) = r_sample_matrix(Mask_Exploit) / max_r_1s;
        
        % =================================================================
        % [新增修正] 生成隨機正負號 (+1 或 -1)
        % rand(N, Dim) < 0.5 會產生 0 或 1
        % (0 * 2 - 1) = -1
        % (1 * 2 - 1) = +1
        % =================================================================
        Sign_Mat = (rand(N, Dim) < 0.5) * 2 - 1;
        
        % 計算 Gap 並應用擾動 (乘上 Sign_Mat)
        Current_Gap = Best_P_Mat - X_temp;
        
        perturbation = zeros(N, Dim);
        
        % 探索階段: +/- 1 * Ratio * Gap
        perturbation(Mask_Explore) = Sign_Mat(Mask_Explore) .* Ratio_Mat(Mask_Explore) .* (Current_Gap(Mask_Explore) / 16);
        
        % 開發階段: +/- 1 * Ratio * (Gap / 2)
        perturbation(Mask_Exploit) = Sign_Mat(Mask_Exploit) .* Ratio_Mat(Mask_Exploit) .* (Current_Gap(Mask_Exploit) / 32);
        
        Xnew = X_temp + perturbation;
        
        % 7. 邊界檢查
        Xnew = max(Xnew, LB_Mat); 
        Xnew = min(Xnew, UB_Mat); 
        
        % 8. 貪婪選擇與更新
        for i = 1:N
            Ffun_new = F_obj(Xnew(i, :));
            if Ffun_new < Ffun(i)
                X(i, :) = Xnew(i, :);
                Ffun(i) = Ffun_new;
            end
            if Ffun(i) < Best_FF
                Best_FF = Ffun(i);
                Best_P = X(i, :);
            end
        end
        
        Conv_curve(C_Iter) = Best_FF;
        C_Iter = C_Iter + 1; 
    end
end

% --- 輔助函數：預處理 CDF ---
function [cdf_clean, x_clean] = prepare_cdf(x_vals, pdf_vals)
    x_vals = x_vals(:)';
    pdf_vals = pdf_vals(:)';
    cdf_raw = cumtrapz(x_vals, pdf_vals);
    if cdf_raw(end) == 0, cdf_raw(end) = 1; end
    cdf_raw = cdf_raw / cdf_raw(end);
    [cdf_clean, ia] = unique(cdf_raw, 'last');
    x_clean = x_vals(ia);
end