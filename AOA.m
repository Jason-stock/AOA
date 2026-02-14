function [Best_FF, Best_P, Conv_curve] = DG_AOA(N, M_Iter, LB, UB, Dim, F_obj)
% DG-AOA: Dynamic Gaussian Arithmetic Optimization Algorithm
% 雙擾動版本：同時針對 Alpha (時間維度) 與 Mu (空間維度) 進行高斯擾動
% 目標：透過參數級別的隨機化，提升跳脫局部最佳解的能力


    % --- 初始化 ---
    Best_P = zeros(1, Dim);
    Best_FF = inf;
    Conv_curve = zeros(1, M_Iter);

    % 初始化粒子位置
    X = initialization(N, Dim, UB, LB);
    Xnew = X;
    Ffun = zeros(1, size(X, 1));
    Ffun_new = zeros(1, size(Xnew, 1));

    % --- 基礎參數設定 ---
    MOP_Max = 0.9;   % 根據論文建議修正為 0.9
    MOP_Min = 0.2;
    C_Iter = 1;
    
    % --- [雙擾動參數設定] ---
    % 1. Alpha 擾動參數 (基準值 5)
    Alpha_Base = 5.0;
    Alpha_Sigma_Start = 1.0; % 初始擾動強度，讓 Alpha 初期約在 5 +/- 2 之間波動
    
    % 2. Mu 擾動參數 (基準值 0.5)
    Mu_Base = 0.499;
    Mu_Sigma_Start = 0.1;    % 初始擾動強度，讓 Mu 初期約在 0.5 +/- 0.2 之間波動

    % 計算初始適應度
    for i = 1:size(X, 1)
        Ffun(1, i) = F_obj(X(i, :));  
        if Ffun(1, i) < Best_FF
            Best_FF = Ffun(1, i);
            Best_P = X(i, :);
        end
    end
    
    % --- 主迴圈 ---
    while C_Iter < M_Iter + 1
        
        % 計算當前進度比例 (由 1 遞減至 0)
        Progress_Ratio = (1 - C_Iter / M_Iter);
        
        % ---------------------------------------------------------
        % [擾動 1] 動態 Alpha 計算
        % ---------------------------------------------------------
        % 隨時間縮小的 Alpha 標準差
        Current_Alpha_Sigma = Alpha_Sigma_Start * Progress_Ratio;
        % 高斯擾動公式: Alpha = Base + Sigma * N(0,1)
        Alpha = Alpha_Base + Current_Alpha_Sigma * randn();
        % 健壯性檢查：確保 Alpha 為正數
        Alpha = max(0.1, Alpha); 
        
        % ---------------------------------------------------------
        % [擾動 2] 動態 Mu 計算
        % ---------------------------------------------------------
        % 隨時間縮小的 Mu 標準差
        Current_Mu_Sigma = Mu_Sigma_Start * Progress_Ratio;
        % 高斯擾動公式: Mu = Base + Sigma * N(0,1)
        Mu = Mu_Base + Current_Mu_Sigma * randn();
        
        % 最後一次迭代強制回歸基準值，確保精確收斂
        if C_Iter == M_Iter
            Alpha = Alpha_Base;
            Mu = Mu_Base;
        end
        
        % ---------------------------------------------------------
        % 更新 MOP 與 MOA (使用當下的動態 Alpha)
        % ---------------------------------------------------------
        MOP = 1 - ((C_Iter)^(1/Alpha) / (M_Iter)^(1/Alpha));
        MOA = MOP_Min + C_Iter * ((MOP_Max - MOP_Min) / M_Iter);
        
        % ---------------------------------------------------------
        % 位置更新
        % ---------------------------------------------------------
        for i = 1:size(X, 1)
            for j = 1:size(X, 2)
                r1 = rand();
                
                % 邊界處理
                if size(LB, 2) == 1
                    lb_j = LB; ub_j = UB;
                else
                    lb_j = LB(j); ub_j = UB(j);
                end
                
                % 核心邏輯修正：r1 > MOA 為勘探 (Exploration)
                if r1 > MOA 
                    r2 = rand();
                    if r2 < 0.5
                        % Division (除法算子)
                        Xnew(i, j) = Best_P(1, j) / (MOP + eps) * ((ub_j - lb_j) * Mu + lb_j);

                    else
                        % Multiplication (乘法算子)
                        Xnew(i, j) = Best_P(1, j) * MOP * ((ub_j - lb_j) * Mu + lb_j);
                    end
                else
                    % r1 <= MOA 為開發 (Exploitation)
                    r3 = rand();
                    if r3 < 0.5
                        % Subtraction (減法算子)
                        Xnew(i, j) = Best_P(1, j) - MOP * ((ub_j - lb_j) * Mu + lb_j);
                    else
                        % Addition (加法算子)
                        Xnew(i, j) = Best_P(1, j) + MOP * ((ub_j - lb_j) * Mu + lb_j);
                    end
                end               
            end
            
            % 邊界檢查
            Flag_UB = Xnew(i, :) > UB; 
            Flag_LB = Xnew(i, :) < LB; 
            Xnew(i, :) = (Xnew(i, :) .* (~(Flag_UB + Flag_LB))) + UB .* Flag_UB + LB .* Flag_LB;
     
            % 貪婪選擇 (Greedy Selection)
            Ffun_new(1, i) = F_obj(Xnew(i, :));
            if Ffun_new(1, i) < Ffun(1, i)
                X(i, :) = Xnew(i, :);
                Ffun(1, i) = Ffun_new(1, i);
            end
            
            % 更新全域最佳解
            if Ffun(1, i) < Best_FF
                Best_FF = Ffun(1, i);
                Best_P = X(i, :);
            end
        end
        
        % 紀錄收斂曲線
        Conv_curve(C_Iter) = Best_FF;
        
        C_Iter = C_Iter + 1; 
    end
end

function samples = inverse_transform_sampling(x_values, pdf_values, num_samples)
%INVERSE_TRANSFORM_SAMPLING 從數值 PDF 生成隨機樣本 (來自 qao_run)

    % 1. 計算數值 CDF (累積分佈函數)
    x_values = x_values(:)';
    pdf_values = pdf_values(:)';
    CDF_values = cumtrapz(x_values, pdf_values);

    % 2. 確保 CDF 範圍是 [0, 1] 
    CDF_values(1) = 0;
    CDF_values(end) = 1;
    
    % 3. 處理 CDF 中的平坦區域 (重複值)
    [CDF_unique, ia] = unique(CDF_values, 'last');
    x_unique = x_values(ia);

    % 4. 生成 U(0, 1) 的均勻分佈隨機數
    u = rand(num_samples, 1);

    % 5. 執行逆轉換：使用 "乾淨" 且 "唯一" 的 CDF 和 X 值進行插值
    samples = interp1(CDF_unique, x_unique, u);
    samples = samples(:)'; 
end


