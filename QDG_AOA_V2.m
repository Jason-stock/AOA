function [Best_FF, Best_P, Conv_curve] = QDG_AOA_V2(N, M_Iter, LB, UB, Dim, F_obj)
% QDG-AOA: Quantum Dynamic Gaussian AOA (Vectorized & Sign-Flipped)
% 新增功能：封裝所有氫原子波函數 (1s, 2s, 2p, 3s, 4s)，方便實驗切換。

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
    Mu_Base = 0.5;  Mu_Sigma_Start = 0.1;  

    % =========================================================================
    % [優化] 預計算氫原子 CDF (透過封裝函式呼叫)
    % =========================================================================
    % 💡 在這裡更改您的實驗設定！
    % 可選字串: '1s', '2s', '2p', '3s', '4s'
    
    % 開發階段 (Exploitation) - 建議使用尖峰、集中的波函數
    [cdf_exploit, r_exploit, max_r_exploit] = get_hydrogen_orbital('4s'); 
    
    % 探索階段 (Exploration) - 建議使用多峰、擴散的波函數
    [cdf_explore, r_explore, max_r_explore] = get_hydrogen_orbital('1s'); 
    
    % =========================================================================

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
        
        Mask_Explore = R1 > MOA;
        Mask_Exploit = ~Mask_Explore;
        
        Mask_Div = Mask_Explore & (R2 < 0.5); 
        Mask_Mul = Mask_Explore & (R2 >= 0.5);
        Mask_Sub = Mask_Exploit & (R3 < 0.5); 
        Mask_Add = Mask_Exploit & (R3 >= 0.5);
        
        X_temp = zeros(N, Dim);
        
        if any(Mask_Div(:))
            X_temp(Mask_Div) = Best_P_Mat(Mask_Div) ./ (MOP + eps) .* ((UB_Mat(Mask_Div) - LB_Mat(Mask_Div)) * Mu + LB_Mat(Mask_Div));
        end
        if any(Mask_Mul(:))
            X_temp(Mask_Mul) = Best_P_Mat(Mask_Mul) .* MOP .* ((UB_Mat(Mask_Mul) - LB_Mat(Mask_Mul)) * Mu + LB_Mat(Mask_Mul));
        end
        if any(Mask_Sub(:))
            X_temp(Mask_Sub) = Best_P_Mat(Mask_Sub) - MOP .* ((UB_Mat(Mask_Sub) - LB_Mat(Mask_Sub)) * Mu + LB_Mat(Mask_Sub));
        end
        if any(Mask_Add(:))
            X_temp(Mask_Add) = Best_P_Mat(Mask_Add) + MOP .* ((UB_Mat(Mask_Add) - LB_Mat(Mask_Add)) * Mu + LB_Mat(Mask_Add));
        end
        
        % 6. [氫原子擾動] 向量化採樣 (使用動態對應的軌域)
        r_sample_matrix = zeros(N, Dim);
        
        if any(Mask_Explore(:))
            r_sample_matrix(Mask_Explore) = interp1(cdf_explore, r_explore, U_hydro(Mask_Explore), 'linear', 'extrap');
        end
        if any(Mask_Exploit(:))
            r_sample_matrix(Mask_Exploit) = interp1(cdf_exploit, r_exploit, U_hydro(Mask_Exploit), 'linear', 'extrap');
        end
        
        Ratio_Mat = zeros(N, Dim);
        Ratio_Mat(Mask_Explore) = r_sample_matrix(Mask_Explore) / max_r_explore;
        Ratio_Mat(Mask_Exploit) = r_sample_matrix(Mask_Exploit) / max_r_exploit;
        
        % 生成隨機正負號 (+1 或 -1)
        Sign_Mat = (rand(N, Dim) < 0.5) * 2 - 1;
        
        Current_Gap = Best_P_Mat - X_temp;
        perturbation = zeros(N, Dim);
        
        % (保留您設定的 /16 與 /32 衰減係數)
        perturbation(Mask_Explore) = Sign_Mat(Mask_Explore) .* Ratio_Mat(Mask_Explore) .* (Current_Gap(Mask_Explore) / 32);
        perturbation(Mask_Exploit) = Sign_Mat(Mask_Exploit) .* Ratio_Mat(Mask_Exploit) .* (Current_Gap(Mask_Exploit) / 64);
        
        Xnew = X_temp + perturbation;
        
        Xnew = max(Xnew, LB_Mat); 
        Xnew = min(Xnew, UB_Mat); 
        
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
%GET_HYDROGEN_ORBITAL 回傳指定氫原子軌域的乾淨 CDF 與半徑矩陣
%   輸入: 軌域名稱 (如 '1s', '2p', '4s')
%   輸出: 乾淨的 CDF (去重)、對應半徑 r、最大物理半徑 max_r

    num_points = 1000; % 取樣點數

    switch lower(orbital_name)
        case '1s'
            % 基態：極度集中，無節點
            r = linspace(0, 10, num_points);
            pdf = (r.^2) .* exp(-2 * r);
            
        case '2s'
            % 激發態：1個節點，雙波峰 (中等擴散)
            r = linspace(0, 20, num_points);
            pdf = (r.^2) .* (2 - r).^2 .* exp(-r);
            
        case '2p'
            % 激發態：無內部節點，單一寬波峰 (平緩開採)
            r = linspace(0, 15, num_points);
            pdf = (r.^4) .* exp(-r);
            
        case '3s'
            % 激發態：2個節點，三波峰 (廣域探索)
            r = linspace(0, 40, num_points);
            term = (1 - (2*r)/3 + (2*(r.^2))/27).^2;
            pdf = (r.^2) .* term .* exp(-2 * r / 3);
            
        case '4s'
            % 極高激發態：3個節點，四波峰，尾巴極長 (極限全域探索)
            r = linspace(0, 60, num_points);
            term = (1 - (3*r)/4 + (r.^2)/8 - (r.^3)/192).^2;
            pdf = (r.^2) .* term .* exp(-r / 2);
            
        otherwise
            error('不支援的軌域名稱！請輸入 1s, 2s, 2p, 3s, 或 4s。');
    end
    
    % 呼叫 prepare_cdf 計算積分與去重
    [cdf_clean, r_clean] = prepare_cdf(r, pdf);
    max_r = max(r);
end

function [cdf_clean, x_clean] = prepare_cdf(x_vals, pdf_vals)
%PREPARE_CDF 數值積分計算 CDF 並處理平坦區域供 interp1 使用
    x_vals = x_vals(:)';
    pdf_vals = pdf_vals(:)';
    cdf_raw = cumtrapz(x_vals, pdf_vals);
    if cdf_raw(end) == 0, cdf_raw(end) = 1; end
    cdf_raw = cdf_raw / cdf_raw(end); % 正規化
    [cdf_clean, ia] = unique(cdf_raw, 'last'); % 取唯一值
    x_clean = x_vals(ia);
end