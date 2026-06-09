% =========================================================================
%  5G 通信系统物理层与效能体验数据集生成器 (毕设终极优化版)
%  核心创新点 (写在论文里的亮点)：
%  1. 多级基站架构：引入宏站/微站/皮站真实多级发射功率与物理无缝切换 (Handover)
%  2. 信道真实性：彻底消灭 SINR 堆积截断，天然均值锚定，引入动态阴影衰落
%  3. 心理物理学映射：采用 Sigmoid(门限效应) 与 对数函数(边际递减) 模拟主观体验
%  4. 业务切片评估：自动生成三大典型业务 (视频/语音/游戏) 的独立效能得分 (Ground Truth)
% =========================================================================

clear; clc; close all;
rng(2024); % 设定固定随机种子，保证每次生成数据一致，方便论文复现与对比实验

%% 1. 生成海量候选池 (供剔除使用，模拟真实用户移动轨迹)
target_users = 100;
time_steps = 50;
final_num_samples = target_users * time_steps;
pool_size = 1000; 
pool_samples = pool_size * time_steps;
fprintf('>>> 步骤 1: 正在生成海量用户移动与基站交互轨迹池...\n');

dist_raw = zeros(pool_samples, 1);
load_raw = zeros(pool_samples, 1);
freq_raw = zeros(pool_samples, 1);
pwr_raw  = zeros(pool_samples, 1);
speed_raw= zeros(pool_samples, 1);

% 定义5G典型频段与用户移动速度
freq_pool = [700, 2600, 3500, 4900];
freq_weights = [0.1, 0.4, 0.3, 0.2];
speed_pool = [0, 5, 60, 120]; % 静止, 步行, 车行, 高速
speed_weights = [0.25, 0.35, 0.3, 0.1];

% 定义基站类型: [发射功率(dBm), 理想覆盖半径(m), 最小距离(m), 最大覆盖(m)]
cell_types = [
    46, 300, 110, 820;  % 宏基站 Macro Cell
    40, 200,  60, 500;  % 微基站 Micro Cell
    33, 100,  30, 270   % 皮基站 Pico Cell
];
cell_probs = [0.6, 0.3, 0.1]; 

row_idx = 1;
for u = 1:pool_size
    user_speed = randsample(speed_pool, 1, true, speed_weights);
    user_freq = randsample(freq_pool, 1, true, freq_weights);
    base_load = betarnd(2, 2); % 使用 Beta 分布模拟网络基础负载
    
    % 初始随机接入一个基站
    c_idx = randsample(1:3, 1, true, cell_probs);
    tx_pwr = cell_types(c_idx, 1);
    m_dist = cell_types(c_idx, 2);
    min_d  = cell_types(c_idx, 3);
    max_d  = cell_types(c_idx, 4);
    
    init_dist = exp(randn() * 0.25 + log(m_dist)); 
    init_dist = max(min(init_dist, max_d), min_d); 
    direction = sign(randn()); % 远离或靠近基站
    
    current_dist = init_dist;
    
    for t = 1:time_steps
        current_dist = current_dist + direction * (user_speed / 3.6); % km/h 转 m/s
        
        % 越界触发基站切换 (Handover)
        if current_dist > max_d || current_dist < min_d
            c_idx = randsample(1:3, 1, true, cell_probs);
            tx_pwr = cell_types(c_idx, 1);
            m_dist = cell_types(c_idx, 2);
            min_d  = cell_types(c_idx, 3);
            max_d  = cell_types(c_idx, 4);
            current_dist = exp(randn() * 0.2 + log(m_dist)); 
            current_dist = max(min(current_dist, max_d), min_d);
            direction = sign(randn()); 
        end
        
        % 加入时间维度的负载潮汐波动
        current_load = base_load + 0.05 * sin(t/5) + 0.02 * randn();
        current_load = max(min(current_load, 1), 0);
        
        dist_raw(row_idx) = current_dist;
        load_raw(row_idx) = current_load;
        freq_raw(row_idx) = user_freq;
        pwr_raw(row_idx)  = tx_pwr; 
        speed_raw(row_idx)= user_speed;
        row_idx = row_idx + 1;
    end
end

%% 2. 物理层信道建模 (计算路径损耗与 SINR)
fprintf('>>> 步骤 2: 进行物理层信道建模计算...\n');
fc_ghz = freq_raw / 1000;
prob_los = min(18 ./ dist_raw, 1) .* (1 - exp(-dist_raw/63)); % 视距概率模型
is_los = rand(pool_samples, 1) < prob_los;
system_loss = 26; 

% 3GPP 简化的自由空间路径损耗模型
pl_los = 28.0 + 20 * log10(dist_raw) + 20 * log10(fc_ghz) + system_loss;
pl_nlos = 28.0 + 22 * log10(dist_raw) + 20 * log10(fc_ghz) + system_loss;
path_loss = is_los .* pl_los + (~is_los) .* pl_nlos;

% 阴影衰落的时序自相关性
shadowing = zeros(pool_samples, 1);
corr_factor = 0.8; 
for i = 1:pool_samples
    if mod(i-1, time_steps) == 0 
        shadowing(i) = randn() * 1.5; 
    else 
        shadowing(i) = corr_factor * shadowing(i-1) + sqrt(1 - corr_factor^2) * randn() * 1.5;
    end
end

bf_gain = 5 .* exp(-dist_raw / 800) + randn(pool_samples, 1) * 0.5; % 波束赋形增益
rsrp = pwr_raw + bf_gain - path_loss + shadowing;
interference = -85 + (load_raw * 5) + randn(pool_samples, 1) * 0.5;
sinr_raw_pool = rsrp - interference;

%% 3. 整条时间轨迹剔除 (保证数据质量)
fprintf('>>> 步骤 3: 剔除无效轨迹，筛选高质量数据...\n');
sinr_matrix = reshape(sinr_raw_pool, time_steps, pool_size);
valid_user_mask = all(sinr_matrix > 0 & sinr_matrix < 25, 1);
valid_indices = find(valid_user_mask);

if length(valid_indices) < target_users
    error('幸存用户不足，请调大 pool_size！');
end

survivors = valid_indices(1:target_users);
survivor_rows = zeros(final_num_samples, 1);

for k = 1:target_users
    u_idx = survivors(k);
    start_row = (u_idx - 1) * time_steps + 1;
    end_row = u_idx * time_steps;
    survivor_rows((k-1)*time_steps + 1 : k*time_steps) = start_row:end_row;
end

dist_raw = dist_raw(survivor_rows);
load_raw = load_raw(survivor_rows);
freq_raw = freq_raw(survivor_rows);
pwr_raw  = pwr_raw(survivor_rows);
speed_raw= speed_raw(survivor_rows);
sinr_val = sinr_raw_pool(survivor_rows); 

%% 4. 关键性能指标 (QoS) 映射计算
fprintf('>>> 步骤 4: 基于香农定理与排队论计算底层 QoS 指标...\n');
num_samples = length(dist_raw);
bw_map = containers.Map([700, 2600, 3500, 4900], [20, 60, 100, 100]);
bw_nominal = values(bw_map, num2cell(freq_raw));
bw_nominal = [bw_nominal{:}]';

mimo_layer = zeros(num_samples, 1);
mimo_layer(freq_raw < 2000) = 2; mimo_layer(freq_raw >= 2000) = 4;

% 多普勒频移导致解调门限上升
center_sinr = 0 + (speed_raw / 50); 
per = max(min(1 ./ (1 + exp(0.5 * (sinr_val - center_sinr))) + 0.005 * randn(num_samples, 1), 1.0), 1e-6);
reliability = 1 - per; % 可靠性 = 1 - 误包率

sinr_linear = 10.^(sinr_val/10);
spectral_eff_real = min(log2(1 + sinr_linear) * 0.8, 8.0); % 频谱效率限制
bw_allocated = bw_nominal .* (1 - load_raw .* 0.6) .* (0.2 + 0.2*rand(num_samples, 1));

throughput_mbps = ((bw_allocated * 1e6) .* spectral_eff_real .* mimo_layer .* (1 - per)) / 1e6; 
latency_ms = max(0.5 + (20 ./ (1 + sinr_linear)) + 3 * exp(load_raw * 3) + per * 80 + 3 + randn(num_samples, 1), 1);

% 随机生成 3% 的信道异常突变
anomaly_mask = rand(num_samples, 1) < 0.03;
latency_ms(anomaly_mask) = latency_ms(anomaly_mask) + 80 + rand(sum(anomaly_mask),1)*100; 
throughput_mbps(anomaly_mask) = throughput_mbps(anomaly_mask) .* 0.2; 

%% 4.5 【论文核心创新】QoS 到 QoE (综合效能体验分) 的非线性映射生成
fprintf('>>> 步骤 5: 构建 QoS-QoE 专家级非线性映射标签 (Ground Truth)...\n');

% 业务1：高清视频 (HD_Video) - 吞吐量主导 (对数收益)，时延宽容
% 利用对数函数模拟体验的“边际递减”；利用 Sigmoid 模拟时延门限。
u_th_video = min(100, 30 * log10(throughput_mbps + 1)); 
u_lat_video = 100 - (100 ./ (1 + exp(-0.05 * (latency_ms - 100)))); 
score_video = 0.7 * u_th_video + 0.3 * u_lat_video;

% 业务2：语音聊天 (Voice_Chat) - 均衡敏感型
% 吞吐量要求低，但时延不能过高。
u_th_chat = min(100, throughput_mbps * 50); 
u_lat_chat = 100 - (100 ./ (1 + exp(-0.08 * (latency_ms - 60)))); 
score_chat = 0.4 * u_th_chat + 0.6 * u_lat_chat;

% 业务3：电竞游戏 (URLLC_Gaming) - 时延与可靠性一票否决
% 极度苛刻的时延 Sigmoid 函数，超过 40ms 体验断崖式下跌。
u_th_game = min(100, throughput_mbps * 20); 
u_lat_game = 100 - (100 ./ (1 + exp(-0.2 * (latency_ms - 40)))); 
u_rel_game = (reliability .^ 50) * 100; % 指数级惩罚掉包
score_game = 0.1 * u_th_game + 0.5 * u_lat_game + 0.4 * u_rel_game;

% 引入人类主观评分波动：加入 +/- 3分 的白噪声，提升神经网络的抗噪泛化能力
score_video = max(0, min(100, score_video + randn(num_samples, 1) * 3));
score_chat  = max(0, min(100, score_chat  + randn(num_samples, 1) * 3));
score_game  = max(0, min(100, score_game  + randn(num_samples, 1) * 3));

%% 5. 数据集整理与导出
fprintf('>>> 步骤 6: 整理并导出包含效能标签的最终数据集...\n');
T = table(dist_raw, load_raw, freq_raw, pwr_raw, speed_raw, ... 
    sinr_val, throughput_mbps, latency_ms, reliability, ...
    score_video, score_chat, score_game, ...
    'VariableNames', {'Distance_m', 'Network_Load', 'Frequency_MHz', ...
    'Tx_Power_dBm', 'User_Speed_kmh', 'SINR_dB', 'Throughput_Mbps', ...
    'Latency_ms', 'Reliability', 'Score_Video', 'Score_Chat', 'Score_Game'});
    
filename = '5G_Physical_Dataset.csv';
writetable(T, filename);
fprintf('\n=========================================================\n');
fprintf('★ 终极数据集生成成功！文件名为: %s\n', filename);
fprintf('★ 已包含三大场景(视频/语音/游戏)的综合体验分数！\n');
fprintf('★ 请将此文件放置于 Python 神经网络同级目录下用于训练。\n');
fprintf('=========================================================\n');