function [Best_FF, Best_P, Conv_curve] = QDG_AOA_V3(N, M_Iter, LB, UB, Dim, F_obj)
% QDG-AOA V4
% 修改內容：
% 1. 最佳解 Best_P 視為原子核
% 2. 從候選解集合 X 中隨機挑一個解作為電子
% 3. 氫原子波函數擾動只在 Exploration 階段使用
% 4. Exploitation 階段僅保留原本 AOA 更新，不額外加 perturbation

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
    
    % --- 動態參數 ---
    Alpha_Base = 5.0; 
    Alpha_Sigma_Start = 1.0; 
    Mu_Base = 0.5;  
    Mu_Sigma_Start = 0.1;  

    % =========================================================================
    % 氫原子軌域設定
    % 只有 Exploration 階段會用到
    % =========================================================================
    [cdf_explore, r_explore, max_r_explore] = get_hydrogen_orbital('4s'); 
    % =========================================================================

    % --- 主迴圈 ---
    while C_Iter < M_Iter + 1
        
        Progress_Ratio = 1 - C_Iter / M_Iter;
        
        % 動態參數生成
        Alpha = max(0.1, Alpha_Base + (Alpha_Sigma_Start * Progress_Ratio) * randn());
        Mu = Mu_Base + (Mu_Sigma_Start * Progress_Ratio) * randn();
        
        if C_Iter == M_Iter
            Alpha = Alpha_Base;
            Mu = Mu_Base;
        end
        
        % MOP & MOA
        MOP = 1 - ((C_Iter)^(1/Alpha) / (M_Iter)^(1/Alpha));
        MOA = MOP_Min + C_Iter * ((MOP_Max - MOP_Min) / M_Iter);
        
        % =====================================================================
        % [矩陣向量化位置更新]
        % =====================================================================
        R1 = rand(N, Dim);
        R2 = rand(N, Dim);
        R3 = rand(N, Dim);
        U_hydro = rand(N, Dim); 
        
        Best_P_Mat = repmat(Best_P, N, 1);
        
        if size(LB, 2) == 1
            LB_Mat = repmat(LB, N, Dim); 
            UB_Mat = repmat(UB, N, Dim); 
        else
            LB_Mat = repmat(LB, N, 1); 
            UB_Mat = repmat(UB, N, 1);
        end
        
        % 探索 / 開發遮罩
        Mask_Explore = R1 > MOA;
        Mask_Exploit = ~Mask_Explore;
        
        Mask_Div = Mask_Explore & (R2 < 0.5); 
        Mask_Mul = Mask_Explore & (R2 >= 0.5);
        Mask_Sub = Mask_Exploit & (R3 < 0.5); 
        Mask_Add = Mask_Exploit & (R3 >= 0.5);
        
        % =====================================================================
        % AOA 基礎更新
        % =====================================================================
        X_temp = zeros(N, Dim);
        
        if any(Mask_Div(:))
            X_temp(Mask_Div) = Best_P_Mat(Mask_Div) ./ (MOP + eps) .* ...
                ((UB_Mat(Mask_Div) - LB_Mat(Mask_Div)) .* Mu + LB_Mat(Mask_Div));
        end
        
        if any(Mask_Mul(:))
            X_temp(Mask_Mul) = Best_P_Mat(Mask_Mul) .* MOP .* ...
                ((UB_Mat(Mask_Mul) - LB_Mat(Mask_Mul)) .* Mu + LB_Mat(Mask_Mul));
        end
        
        if any(Mask_Sub(:))
            X_temp(Mask_Sub) = Best_P_Mat(Mask_Sub) - MOP .* ...
                ((UB_Mat(Mask_Sub) - LB_Mat(Mask_Sub)) .* Mu + LB_Mat(Mask_Sub));
        end
        
        if any(Mask_Add(:))
            X_temp(Mask_Add) = Best_P_Mat(Mask_Add) + MOP .* ...
                ((UB_Mat(Mask_Add) - LB_Mat(Mask_Add)) .* Mu + LB_Mat(Mask_Add));
        end
        
        % =====================================================================
        % [氫原子擾動] 只在 Exploration 階段啟用
        % 核 = Best_P
        % 電子 = 從候選解 X 中隨機選一個
        % =====================================================================
        
        perturbation = zeros(N, Dim);   % 先設為全 0
        
        if any(Mask_Explore(:))
            % 1. 每個粒子隨機挑一個候選解作為電子
            rand_idx = randi(N, N, 1);
            Electron_Mat = X(rand_idx, :);   % N x Dim
            
            % 2. 氫原子半徑抽樣（只對 exploration 元素）
            r_sample_matrix = zeros(N, Dim);
            r_sample_matrix(Mask_Explore) = interp1( ...
                cdf_explore, r_explore, U_hydro(Mask_Explore), 'linear', 'extrap');
            
            % 3. 半徑正規化
            Ratio_Mat = zeros(N, Dim);
            Ratio_Mat(Mask_Explore) = r_sample_matrix(Mask_Explore) / max_r_explore;
            
            % 4. 電子相對原子核的位置向量
            Electron_Gap = Electron_Mat - Best_P_Mat;
            
            % 5. 只對 exploration 加入氫原子擾動
            perturbation(Mask_Explore) = Ratio_Mat(Mask_Explore) .* ...
                                         (Electron_Gap(Mask_Explore) / 32);
        end
        
        % exploitation 階段 perturbation 維持 0
        
        % 6. 套用擾動
        Xnew = X_temp + perturbation;
        
        % 邊界檢查
        Xnew = max(Xnew, LB_Mat); 
        Xnew = min(Xnew, UB_Mat); 
        
        % 貪婪選擇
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

% =========================================================================
% 輔助函數區：氫原子波函數庫與 CDF 預處理
% =========================================================================

function [cdf_clean, r_clean, max_r] = get_hydrogen_orbital(orbital_name)
% 回傳指定氫原子軌域的乾淨 CDF 與半徑資訊

    num_points = 1000;

    switch lower(orbital_name)
        case '1s'
            r = linspace(0, 10, num_points);
            pdf = (r.^2) .* exp(-2 * r);
            
        case '2s'
            r = linspace(0, 20, num_points);
            pdf = (r.^2) .* (2 - r).^2 .* exp(-r);
            
        case '2p'
            r = linspace(0, 15, num_points);
            pdf = (r.^4) .* exp(-r);
            
        case '3s'
            r = linspace(0, 40, num_points);
            term = (1 - (2*r)/3 + (2*(r.^2))/27).^2;
            pdf = (r.^2) .* term .* exp(-2 * r / 3);
            
        case '4s'
            r = linspace(0, 60, num_points);
            term = (1 - (3*r)/4 + (r.^2)/8 - (r.^3)/192).^2;
            pdf = (r.^2) .* term .* exp(-r / 2);
            
        otherwise
            error('不支援的軌域名稱！請輸入 1s, 2s, 2p, 3s, 或 4s。');
    end
    
    [cdf_clean, r_clean] = prepare_cdf(r, pdf);
    max_r = max(r);
end

function [cdf_clean, x_clean] = prepare_cdf(x_vals, pdf_vals)
% 數值積分計算 CDF，並去除重複值供 interp1 使用

    x_vals = x_vals(:)';
    pdf_vals = pdf_vals(:)';
    
    cdf_raw = cumtrapz(x_vals, pdf_vals);
    
    if cdf_raw(end) == 0
        cdf_raw(end) = 1;
    end
    
    cdf_raw = cdf_raw / cdf_raw(end);
    
    [cdf_clean, ia] = unique(cdf_raw, 'last');
    x_clean = x_vals(ia);
end