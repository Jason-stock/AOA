function [Best_FF, Best_P, Conv_curve] = DG_AOA_V4_5IterBatch(N, M_Iter, LB, UB, Dim, F_obj)
% DG-AOA V4
% Dynamic Gaussian Arithmetic Optimization Algorithm + 5-Iteration Batch ES Selection
%
% 修改內容：
% 1. 不再每一次迭代就做一次 (mu+lambda)-ES 選擇
% 2. 改成每累積 5 次迭代產生的粒子後，再統一做一次全體淘汰
% 3. 從這 5 次迭代中的所有候選粒子中選出前 N 名作為新世代
%
% 注意：
% 若 M_Iter 不是 5 的倍數，最後剩下不足 5 次的迭代也會照樣做一次淘汰

    % --- 初始化 ---
    Best_P = zeros(1, Dim);
    Best_FF = inf;
    Conv_curve = zeros(1, M_Iter);
    
    % 初始化粒子位置
    X = initialization(N, Dim, UB, LB);
    Ffun = zeros(1, N);
    
    % --- 基礎參數設定 ---
    MOP_Max = 0.9;   
    MOP_Min = 0.2;
    C_Iter = 1;
    
    % --- 動態高斯參數設定 ---
    Alpha_Base = 5.0;
    Alpha_Sigma_Start = 1.0; 
    Mu_Base = 0.499;
    Mu_Sigma_Start = 0.1;    
    
    % 初始適應度
    for i = 1:N
        Ffun(i) = F_obj(X(i, :));  
        if Ffun(i) < Best_FF
            Best_FF = Ffun(i);
            Best_P = X(i, :);
        end
    end
    
    % --- 主迴圈 ---
    while C_Iter <= M_Iter
        
        % ==========================================================
        % 每次外層迴圈，累積最多 5 次迭代的候選粒子
        % ==========================================================
        Batch_X = X;          % 先把目前父代放進池子
        Batch_F = Ffun;
        
        batch_start_iter = C_Iter;
        batch_end_iter = min(C_Iter + 4, M_Iter);  % 最多累積 5 次
        
        % ----------------------------------------------------------
        % 連續跑 5 次迭代，但先不淘汰，全部累積起來
        % ----------------------------------------------------------
        while C_Iter <= batch_end_iter
            
            Progress_Ratio = (1 - C_Iter / M_Iter);
            
            % --- 動態 Alpha 與 Mu ---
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
            
            % 這一代產生的新粒子
            Xnew = zeros(N, Dim);
            Ffun_new = zeros(1, N);
            
            % ------------------------------------------------------
            % 位置更新
            % ------------------------------------------------------
            for i = 1:N
                for j = 1:Dim
                    r1 = rand();
                    
                    if size(LB, 2) == 1
                        lb_j = LB;
                        ub_j = UB;
                    else
                        lb_j = LB(j);
                        ub_j = UB(j);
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
                if size(LB, 2) == 1
                    Flag_UB = Xnew(i, :) > UB;
                    Flag_LB = Xnew(i, :) < LB;
                    Xnew(i, :) = Xnew(i, :) .* (~(Flag_UB + Flag_LB)) + UB .* Flag_UB + LB .* Flag_LB;
                else
                    Flag_UB = Xnew(i, :) > UB;
                    Flag_LB = Xnew(i, :) < LB;
                    Xnew(i, :) = Xnew(i, :) .* (~(Flag_UB + Flag_LB)) + UB .* Flag_UB + LB .* Flag_LB;
                end
                
                % 計算新粒子適應度
                Ffun_new(i) = F_obj(Xnew(i, :));
            end
            
            % ------------------------------------------------------
            % 把這一代的新粒子累積進大池子
            % ------------------------------------------------------
            Batch_X = [Batch_X; Xnew];
            Batch_F = [Batch_F, Ffun_new];
            
            % 先記錄當前這次迭代所看到的最佳值
            [current_best_val, current_best_idx] = min(Ffun_new);
            if current_best_val < Best_FF
                Best_FF = current_best_val;
                Best_P = Xnew(current_best_idx, :);
            end
            
            % 收斂曲線先記錄目前全域最佳
            Conv_curve(C_Iter) = Best_FF;
            
            C_Iter = C_Iter + 1;
        end
        
        % ----------------------------------------------------------
        % 五次迭代完成後，統一做一次大亂鬥淘汰
        % Batch_X 大小 = (1 + 批次次數) * N
        % ----------------------------------------------------------
        [Sorted_F, Sort_Idx] = sort(Batch_F);
        
        X = Batch_X(Sort_Idx(1:N), :);
        Ffun = Sorted_F(1:N);
        
        % 更新全域最佳解
        if Ffun(1) < Best_FF
            Best_FF = Ffun(1);
            Best_P = X(1, :);
        end
        
        % 額外顯示用註解：
        % fprintf('Batch %d-%d done, Best_FF = %.6f\n', batch_start_iter, batch_end_iter, Best_FF);
        
    end
end