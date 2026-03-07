%_______________________________________________________________________________________
%  The Arithmetic Optimization Algorithm (AOA) - Structured Table Version
%  Modified by: Top Research Assistant
%  
%  Description:
%  1. Tables 1-3: F1-F13 run on Dimensions 30, 100, and 500 respectively.
%  2. Table 4: F14-F23 run on their fixed default dimensions.
%  3. Metrics: Best, Worst, Average, Std. Dev., and f_min over 30 independent runs.
%  4. Plot: Convergence curve of the BEST run is saved to 'Experiment_Results'.
%_______________________________________________________________________________________
clear all 
clc
close all

% ---------------- 基礎參數設定 ----------------
Solution_no = 20;     % 搜尋代理數量
M_Iter = 1000;        % 最大迭代次數
Runs = 30;            % 獨立運行次數

% 定義函數群組
Func_Variable_Dim = {'F1','F2','F3','F4','F5','F6','F7','F8','F9','F10','F11','F12','F13'};
Func_Fixed_Dim    = {'F14','F15','F16','F17','F18','F19','F20','F21','F22','F23'};

% 定義變動維度列表
Dims_List = [30, 100, 500];

% 建立結果儲存資料夾
Result_Folder = 'Experiment_Results_DG_new';
if ~exist(Result_Folder, 'dir')
    mkdir(Result_Folder);
end
fprintf('Experiment Started... Results will be saved in "%s" folder.\n', Result_Folder);

% =========================================================================================
% 第一部分：F1-F13 (針對 30, 100, 500 維度分別列表)
% =========================================================================================
for d_idx = 1:length(Dims_List)
    Current_Dim = Dims_List(d_idx);
    
    % --- 列印表格標頭 (加入 f_min) ---
    fprintf('\n\n');
    fprintf('===========================================================================================================\n');
    fprintf('  TABLE %d: Experimental Results for Dimension = %d (F1-F13)\n', d_idx, Current_Dim);
    fprintf('===========================================================================================================\n');
    fprintf('%-6s | %-12s | %-12s | %-12s | %-12s | %-12s\n', 'Func', 'Best', 'Worst', 'Average', 'Std', 'f_min');
    fprintf('-----------------------------------------------------------------------------------------------------------\n');
    
    % --- 遍歷 F1-F13 ---
    for f = 1:length(Func_Variable_Dim)
        F_name = Func_Variable_Dim{f};
        [LB, UB, ~, F_obj] = Get_F(F_name); % 這裡的 Dim 會被忽略，我們強制使用 Current_Dim
        
        % 取得理論最佳值 (F8 會根據 Current_Dim 動態計算)
        current_fmin = get_fmin(F_name, Current_Dim);
        
        % 預先分配空間
        Exp_Best_Scores = zeros(1, Runs);
        Exp_Conv_Curves = zeros(Runs, M_Iter);
        
        % 執行 30 次獨立運算
        for run = 1:Runs
            % 註: 這裡呼叫的是 DG_AOA_V2
            [Best_FF, Best_P, Conv_curve] = DG_AOA_V3(Solution_no, M_Iter, LB, UB, Current_Dim, F_obj);
            Exp_Best_Scores(run) = Best_FF;
            Exp_Conv_Curves(run, :) = Conv_curve;
        end
        
        % 計算統計數據
        Final_Best = min(Exp_Best_Scores);
        Final_Worst = max(Exp_Best_Scores);
        Final_Mean = mean(Exp_Best_Scores);
        Final_Std = std(Exp_Best_Scores);
        
        % 列印該列數據 (加入 current_fmin)
        fprintf('%-6s | %-12.4e | %-12.4e | %-12.4e | %-12.4e | %-12.4e\n', ...
            F_name, Final_Best, Final_Worst, Final_Mean, Final_Std, current_fmin);
            
        % 繪圖與存檔 (取最好的一次)
        [~, Best_Run_Index] = min(Exp_Best_Scores);
        Best_Run_Curve = Exp_Conv_Curves(Best_Run_Index, :);
        
        figure('Visible', 'off'); % 不顯示視窗，直接在背景繪圖
        semilogy(Best_Run_Curve, 'Color', 'r', 'LineWidth', 2);
        title(['Convergence: ', F_name, ' (D=', num2str(Current_Dim), ')']);
        xlabel('Iteration#');
        ylabel('Best Fitness');
        axis tight; grid on;
        legend(['AOA (Best of ', num2str(Runs), ')']);
        
        % 儲存圖片
        Full_File_Path = fullfile(Result_Folder, [F_name, '_D', num2str(Current_Dim), '.png']);
        saveas(gcf, Full_File_Path);
        close(gcf);
    end
    fprintf('===========================================================================================================\n');
end

% =========================================================================================
% 第二部分：F14-F23 (固定維度)
% =========================================================================================
fprintf('\n\n');
fprintf('=================================================================================================================\n');
fprintf('  TABLE 4: Experimental Results for Fixed Dimension Functions (F14-F23)\n');
fprintf('=================================================================================================================\n');
fprintf('%-6s | %-5s | %-12s | %-12s | %-12s | %-12s | %-12s\n', 'Func', 'Dim', 'Best', 'Worst', 'Average', 'Std', 'f_min');
fprintf('-----------------------------------------------------------------------------------------------------------------\n');

for f = 1:length(Func_Fixed_Dim)
    F_name = Func_Fixed_Dim{f};
    [LB, UB, Fixed_Dim, F_obj] = Get_F(F_name); % 使用預設維度
    
    % 取得理論最佳值
    current_fmin = get_fmin(F_name, Fixed_Dim);
    
    Exp_Best_Scores = zeros(1, Runs);
    Exp_Conv_Curves = zeros(Runs, M_Iter);
    
    for run = 1:Runs
        % 註: 這裡呼叫的是 QDG_AOA
        [Best_FF, Best_P, Conv_curve] = QDG_AOA(Solution_no, M_Iter, LB, UB, Fixed_Dim, F_obj);
        Exp_Best_Scores(run) = Best_FF;
        Exp_Conv_Curves(run, :) = Conv_curve;
    end
    
    Final_Best = min(Exp_Best_Scores);
    Final_Worst = max(Exp_Best_Scores);
    Final_Mean = mean(Exp_Best_Scores);
    Final_Std = std(Exp_Best_Scores);
    
    % 列印該列數據 (加入 current_fmin)
    fprintf('%-6s | %-5d | %-12.4e | %-12.4e | %-12.4e | %-12.4e | %-12.4e\n', ...
        F_name, Fixed_Dim, Final_Best, Final_Worst, Final_Mean, Final_Std, current_fmin);
        
    % 繪圖與存檔
    [~, Best_Run_Index] = min(Exp_Best_Scores);
    Best_Run_Curve = Exp_Conv_Curves(Best_Run_Index, :);
    
    figure('Visible', 'off');
    semilogy(Best_Run_Curve, 'Color', 'r', 'LineWidth', 2);
    title(['Convergence: ', F_name, ' (D=', num2str(Fixed_Dim), ')']);
    xlabel('Iteration#');
    ylabel('Best Fitness');
    axis tight; grid on;
    legend(['AOA (Best of ', num2str(Runs), ')']);
    
    Full_File_Path = fullfile(Result_Folder, [F_name, '_FixedD.png']);
    saveas(gcf, Full_File_Path);
    close(gcf);
end
fprintf('=================================================================================================================\n');
fprintf('All experiments completed. Check the Command Window for tables and "%s" for plots.\n', Result_Folder);     


% =========================================================================================
% 輔助函數：取得 F1-F23 的理論最佳值 (f_min)
% =========================================================================================
function fmin = get_fmin(F_name, Dim)
    switch F_name
        case {'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F9', 'F10', 'F11', 'F12', 'F13'}
            fmin = 0;
        case 'F8'
            % Schwefel's function 的最佳值與維度高度相關
            fmin = -418.9828872724338 * Dim;
        case 'F14'
            fmin = 1;
        case 'F15'
            fmin = 0.00030;
        case 'F16'
            fmin = -1.0316;
        case 'F17'
            fmin = 0.398;
        case 'F18'
            fmin = 3;
        case 'F19'
            fmin = -3.86;
        case 'F20'
            fmin = -0.32;
        case 'F21'
            fmin = -10.1532;
        case 'F22'
            fmin = -10.4028;
        case 'F23'
            fmin = -10.5363;
        otherwise
            fmin = 0;
    end
end