function [Best_FF, Best_P, Conv_curve] = DG_AOA_V3(N, M_Iter, LB, UB, Dim, F_obj)
% DG-AOA: Dynamic Gaussian Arithmetic Optimization Algorithm + ES Selection
% 雙擾動版本：同時針對 Alpha 與 Mu 進行高斯擾動
% 創新升級：加入 (μ+λ)-ES 全體大亂鬥淘汰機制，取代傳統個體貪婪選擇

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
    MOP_Max = 0.9;   
    MOP_Min = 0.2;
    C_Iter = 1;
    
    % --- [雙擾動參數設定] ---
    Alpha_Base = 5.0;
    Alpha_Sigma_Start = 1.0; 
    Mu_Base = 0.499;
    Mu_Sigma_Start = 0.1;    
    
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
        
        Progress_Ratio = (1 - C_Iter / M_Iter);
        
        % ---------------------------------------------------------
        % [擾動 1 & 2] 動態 Alpha 與 Mu 計算
        % ---------------------------------------------------------
        Current_Alpha_Sigma = Alpha_Sigma_Start * Progress_Ratio;
        Alpha = max(0.1, Alpha_Base + Current_Alpha_Sigma * randn());
        
        Current_Mu_Sigma = Mu_Sigma_Start * Progress_Ratio;
        Mu = Mu_Base + Current_Mu_Sigma * randn();
        
        if C_Iter == M_Iter
            Alpha = Alpha_Base;
            Mu = Mu_Base;
        end
        
        MOP = 1 - ((C_Iter)^(1/Alpha) / (M_Iter)^(1/Alpha));
        MOA = MOP_Min + C_Iter * ((MOP_Max - MOP_Min) / M_Iter);
        
        % ---------------------------------------------------------
        % 位置更新 (計算出所有 Xnew，但先不急著取代)
        % ---------------------------------------------------------
        for i = 1:size(X, 1)
            for j = 1:size(X, 2)
                r1 = rand();
                
                if size(LB, 2) == 1
                    lb_j = LB; ub_j = UB;
                else
                    lb_j = LB(j); ub_j = UB(j);
                end
                
                if r1 > MOA 
                    r2 = rand();
                    if r2 < 0.5
                        Xnew(i, j) = Best_P(1, j) / (MOP + eps) * ((ub_j - lb_j) * Mu + lb_j);
                    else
                        Xnew(i, j) = Best_P(1, j) * MOP * ((ub_j - lb_j) * Mu + lb_j);
                    end
                else
                    r3 = rand();
                    if r3 < 0.5
                        Xnew(i, j) = Best_P(1, j) - MOP * ((ub_j - lb_j) * Mu + lb_j);
                    else
                        Xnew(i, j) = Best_P(1, j) + MOP * ((ub_j - lb_j) * Mu + lb_j);
                    end
                end               
            end
            
            % 邊界檢查
            Flag_UB = Xnew(i, :) > UB; 
            Flag_LB = Xnew(i, :) < LB; 
            Xnew(i, :) = (Xnew(i, :) .* (~(Flag_UB + Flag_LB))) + UB .* Flag_UB + LB .* Flag_LB;
     
            % 僅計算新位置的適應度 (刪除了原本的貪婪選擇區塊)
            Ffun_new(1, i) = F_obj(Xnew(i, :));
        end
        
        % =====================================================================
        % [創新替換] (μ+λ)-ES 大亂鬥淘汰機制
        % =====================================================================
        
        % 1. 將父代 (舊) 與子代 (新) 放入同一個生存池 (空間變為 2N)
        Pool_X = [X; Xnew];               % 矩陣維度: 2N x Dim
        Pool_F = [Ffun, Ffun_new];        % 向量維度: 1 x 2N
        
        % 2. 根據適應度進行全體排名 (從小到大排序，找最小值)
        [Sorted_F, Sort_Idx] = sort(Pool_F);
        
        % 3. 菁英保留：只擷取排名前 N 名的個體成為下一代
        X = Pool_X(Sort_Idx(1:N), :);     % 重新指派給 X
        Ffun = Sorted_F(1:N);             % 重新指派給 Ffun
        
        % 4. 更新全域最佳解
        % 因為已經排好序，第一名絕對是 X 的第一個元素
        if Ffun(1) < Best_FF
            Best_FF = Ffun(1);
            Best_P = X(1, :);
        end
        % =====================================================================
        
        % 紀錄收斂曲線
        Conv_curve(C_Iter) = Best_FF;
        
        C_Iter = C_Iter + 1; 
    end
end