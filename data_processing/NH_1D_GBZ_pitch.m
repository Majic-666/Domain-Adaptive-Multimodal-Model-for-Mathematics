function [current_data_len, should_save] = NH_1D_GBZ_pitch(t1, t2, t3, gama, varargin)
% NH_1D_GBZ_pitch - 计算 1D 系统的 GBZ 并进行网格化压缩保存
% 物理参数 t1, t2, t3, gama 为必填位置参数；
% 其余参数用 Name-Value 形式传入。

    %% 1. 解析 Name-Value 参数
    p = inputParser;
    p.FunctionName = 'NH_1D_GBZ_pitch';
    
    % 计算控制参数
    addParameter(p, 'theta_size', 4000);
    addParameter(p, 'tol', 1e-2);
    
    % 离散化网格参数 (用于数据压缩)
    addParameter(p, 'min_angle_gen', -pi);
    addParameter(p, 'max_angle_gen',  pi);
    addParameter(p, 'N_angle_gen',    500);
    addParameter(p, 'min_abs_gen',    0.0); 
    addParameter(p, 'max_abs_gen',    3.0); 
    addParameter(p, 'N_abs_gen',      300);
    
    % 文件保存与控制参数
    addParameter(p, 'file_idx',             0);
    addParameter(p, 'min_points_threshold', 0);
    addParameter(p, 'skip_save_flag',       false);
    
    parse(p, varargin{:});
    opt = p.Results;
    
    theta_size = opt.theta_size;
    tol        = opt.tol;
    
    min_angle_gen = opt.min_angle_gen;  max_angle_gen = opt.max_angle_gen;  N_angle_gen = opt.N_angle_gen;
    min_abs_gen   = opt.min_abs_gen;    max_abs_gen   = opt.max_abs_gen;    N_abs_gen   = opt.N_abs_gen;
    
    file_idx             = opt.file_idx;
    min_points_threshold = opt.min_points_threshold;
    skip_save_flag       = opt.skip_save_flag;

    %% 2. 环境初始化
    poolobj = gcp('nocreate');
    if isempty(poolobj)
        parpool; 
    end

    %% 3. 第一阶段：求解初始 Beta 根
    theta_point = linspace(-pi, pi, theta_size + 1);
    r = NaN(numel(theta_point), 4); 
    
    parfor k = 1:numel(theta_point)
        theta = theta_point(k);
        % 注意：外部必须存在 ThetaSolveBeta 函数
        r(k,:) = ThetaSolveBeta(theta, t1, t2, t3, gama);
    end
    
    r_list = r(:); % 展开所有解

    %% 4. 第二阶段：能量计算与物理判据筛选
    r_2_final = NaN(numel(r_list), 2); % 使用 NaN 占位方便清洗
    
    parfor i = 1:numel(r_list)
        r_val = r_list(i);
        if abs(r_val) < 1e-3
            continue;
        end
        
        % 计算 E2
        E2_val = (t3/r_val + (t1-gama/2) + t2*r_val) * ( t3*r_val + (t1+gama/2) + t2/r_val );
        
        % 求解新的根 (外部必须存在 E2SolveBeta 函数)
        r_2 = E2SolveBeta(E2_val, t1, t2, t3, gama);
        
        r_2_abs = abs(r_2);
        [r_2_abs_sort, r_2_abs_sort_index] = sort(r_2_abs);
        r_2_sort = r_2(r_2_abs_sort_index);
        
        % 1D GBZ 判据：中间两根模长相等
        if abs(r_2_abs_sort(3) - r_2_abs_sort(2)) < tol
            % 【已修复】采用整行赋值满足 parfor 的切片变量语法要求
            r_2_final(i, :) = [r_2_sort(2), r_2_sort(3)];
        end
    end

    % 数据清洗：移除全是 NaN 的行，并展平为一维数组
    valid_mask = ~isnan(r_2_final(:,1));
    betax_final_filter = r_2_final(valid_mask, :);
    betax_final_filter = betax_final_filter(:);

    %% 5. 索引化与压缩 (降维至 2D 网格：Angle x Abs)
    angle_gen = angle(betax_final_filter);
    abs_gen   = abs(betax_final_filter);

    step_angle_gen = (max_angle_gen - min_angle_gen) / (N_angle_gen - 1);
    step_abs_gen   = (max_abs_gen - min_abs_gen) / (N_abs_gen - 1);

    angle_idx_gen = int32(round((angle_gen - min_angle_gen) / step_angle_gen) + 1);
    abs_idx_gen   = int32(round((abs_gen - min_abs_gen) / step_abs_gen) + 1);

    % 边界保护 (防止索引越界)
    valid_grid_mask = angle_idx_gen > 0 & angle_idx_gen <= N_angle_gen & ...
                      abs_idx_gen > 0   & abs_idx_gen   <= N_abs_gen;

    % 利用 sub2ind 生成一维唯一索引
    final_idx_gen = sub2ind([N_angle_gen, N_abs_gen], ...
        angle_idx_gen(valid_grid_mask), ...
        abs_idx_gen(valid_grid_mask));
        
    final_idx_gen = unique(final_idx_gen);

    %% 6. 文件保存
    current_data_len = numel(final_idx_gen);
    should_save = true; 
    
    if skip_save_flag == true
        if current_data_len < min_points_threshold
            should_save = false;
            fprintf('Warning: ID=%d Data points (%d) < Threshold (%d). Skipping Save.\n', ...
                int32(file_idx), current_data_len, min_points_threshold);
        end
    end
    
    if should_save
        filefold_name = './matlab_data';
        if ~exist(filefold_name, 'dir')
            mkdir(filefold_name);
        end
        
        file_name = sprintf('NH_1D_Chern_%d.mat', int32(file_idx));
        path_name = fullfile(filefold_name, file_name);
        
        save(path_name, 'final_idx_gen');
        fprintf('Data saved to: %s (Points: %d)\n', path_name, current_data_len);
    end
end