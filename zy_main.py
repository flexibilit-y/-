import sys
import io
import os
import traceback
import random
import time
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, backend as K, regularizers
from tensorflow.keras.losses import Huber
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib
import matplotlib.pyplot as plt
from collections import deque
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext

# ==========================================
# 0. 环境与工具配置
# ==========================================
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
matplotlib.use('Agg') 

def set_matplot_font():
    fonts = ['SimHei', 'Arial Unicode MS', 'Microsoft YaHei', 'DejaVu Sans']
    for font in fonts:
        try:
            plt.rcParams['font.sans-serif'] = [font]
            fig = plt.figure(); plt.close(fig)
            print(f"[系统] 已成功加载绘图字体: {font}")
            plt.rcParams['axes.unicode_minus'] = False
            return
        except: continue
    print("[警告] 未找到中文字体，绘图可能显示方块。")

set_matplot_font()

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("[提示] 未安装 shap 库，将跳过 SHAP 可解释性分析")

# ==========================================
# 1. 数据加载与高级特征工程
# ==========================================
data_path = r"C:\Users\yang\Desktop\bysj\bs\5G_Physical_Dataset.csv"

if not os.path.exists(data_path):
    print(f"\n[警告] 找不到指定路径下的数据集: {data_path}")
    sys.exit(1)

print(f"\n[系统] 正在读取数据集: {data_path} ...")
df_raw = pd.read_csv(data_path)

def engineer_features(df_in):
    df = df_in.copy()
    eps = 1e-6
    df['Signal_Attenuation'] = df['Tx_Power_dBm'] / (df['Distance_m']**2 + eps)
    df['Capacity_Potential'] = df['Frequency_MHz'] * df['Network_Load']
    df['Doppler_Risk'] = df['User_Speed_kmh'] * df['Frequency_MHz'] / 1000.0
    return df

df = engineer_features(df_raw)

base_feature_cols = ['Distance_m', 'Network_Load', 'Frequency_MHz', 'Tx_Power_dBm', 'User_Speed_kmh']
feature_cols = base_feature_cols + ['Signal_Attenuation', 'Capacity_Potential', 'Doppler_Risk']

HAS_RELIABILITY = 'Reliability' in df.columns
HAS_SCORES = all(c in df.columns for c in ['Score_Video', 'Score_Chat', 'Score_Game'])

X = df[feature_cols]

# 动态组合缩放目标 (保留底层物理预测 + 新增顶层效能预测)
target_cols_for_scaling = ['SINR_dB', 'Throughput_Mbps', 'Latency_ms']
if HAS_RELIABILITY: target_cols_for_scaling.append('Reliability')
if HAS_SCORES: target_cols_for_scaling.extend(['Score_Video', 'Score_Chat', 'Score_Game'])

y_raw_df = df[target_cols_for_scaling]

SEQ_LEN = 7
print(f"[系统] 正在构建时间序列滑窗 (Sequence Length = {SEQ_LEN})...")

X_raw_mat = X.values
X_seq_list, y_idx_list = [], []

for i in range(len(X_raw_mat) - SEQ_LEN + 1):
    X_seq_list.append(X_raw_mat[i : i + SEQ_LEN])
    y_idx_list.append(i + SEQ_LEN - 1)

X_seq_arr = np.array(X_seq_list)
y_idx_arr = np.array(y_idx_list)

idx_train_seq, idx_test_seq = train_test_split(np.arange(len(X_seq_arr)), test_size=0.15, random_state=2024)

X_train_raw_seq = X_seq_arr[idx_train_seq]
X_test_raw_seq  = X_seq_arr[idx_test_seq]

scaler = StandardScaler()
X_train_flat_for_fit = X_train_raw_seq.reshape(-1, X_train_raw_seq.shape[-1])
scaler.fit(X_train_flat_for_fit)

X_train_dl = scaler.transform(X_train_raw_seq.reshape(-1, X_train_raw_seq.shape[-1])).reshape(X_train_raw_seq.shape)
X_test_dl  = scaler.transform(X_test_raw_seq.reshape(-1, X_test_raw_seq.shape[-1])).reshape(X_test_raw_seq.shape)

X_train_flat = X_train_dl.reshape(X_train_dl.shape[0], -1)
X_test_flat  = X_test_dl.reshape(X_test_dl.shape[0], -1)

y_train_raw = y_raw_df.iloc[y_idx_arr[idx_train_seq]]
y_scaler = StandardScaler()
y_scaler.fit(y_train_raw)
y_scaled_mat = y_scaler.transform(y_raw_df) 

def get_labels_seq(indices_seq):
    real_idx = y_idx_arr[indices_seq]
    labels = {
        'sinr_out': y_scaled_mat[real_idx, target_cols_for_scaling.index('SINR_dB')],
        'th_out':   y_scaled_mat[real_idx, target_cols_for_scaling.index('Throughput_Mbps')],
        'lat_out':  y_scaled_mat[real_idx, target_cols_for_scaling.index('Latency_ms')],
    }
    if HAS_RELIABILITY:
        labels['rel_out'] = y_scaled_mat[real_idx, target_cols_for_scaling.index('Reliability')]
    if HAS_SCORES:
        labels['score_video'] = y_scaled_mat[real_idx, target_cols_for_scaling.index('Score_Video')]
        labels['score_chat']  = y_scaled_mat[real_idx, target_cols_for_scaling.index('Score_Chat')]
        labels['score_game']  = y_scaled_mat[real_idx, target_cols_for_scaling.index('Score_Game')]
    return labels

y_train_dict = get_labels_seq(idx_train_seq)
y_test_dict = get_labels_seq(idx_test_seq)

# 动态配置损失函数 (多任务学习)
LOSS_CONFIG = {'sinr_out': Huber(delta=1.0), 'th_out': Huber(delta=1.0), 'lat_out': Huber(delta=1.0)}
LOSS_WEIGHTS = {'sinr_out': 1.0, 'th_out': 1.0, 'lat_out': 1.0}
if HAS_RELIABILITY:
    LOSS_CONFIG['rel_out'] = Huber(delta=1.0)
    LOSS_WEIGHTS['rel_out'] = 1.0
if HAS_SCORES:
    LOSS_CONFIG.update({'score_video': Huber(delta=1.0), 'score_chat': Huber(delta=1.0), 'score_game': Huber(delta=1.0)})
    LOSS_WEIGHTS.update({'score_video': 1.5, 'score_chat': 1.5, 'score_game': 1.5}) # 适当加大顶层效能的权重

# ==========================================
# 1.5 [基准对比恢复] 传统 AHP 效能评估引擎 (用于 GUI 对比)
# ==========================================
def calculate_ahp_weights(matrix):
    eigvals, eigvecs = np.linalg.eig(matrix)
    max_idx = np.argmax(np.real(eigvals))
    w = np.real(eigvecs[:, max_idx])
    return w / np.sum(w)

A_video = np.array([[1, 5, 3], [1/5, 1, 1/2], [1/3, 2, 1]])
A_chat = np.array([[1, 1/3, 1/2], [3, 1, 2], [2, 1/2, 1]])
A_game = np.array([[1, 1/7, 1/5], [7, 1, 2], [5, 1/2, 1]])

W_VIDEO = calculate_ahp_weights(A_video)
W_CHAT = calculate_ahp_weights(A_chat)
W_GAME = calculate_ahp_weights(A_game)

# ==========================================
# 2. 定义各种神经网络层与架构 (多分支输出)
# ==========================================
class AttentionLayer(layers.Layer):
    def __init__(self, return_sequences=False, **kwargs):
        self.return_sequences = return_sequences
        super(AttentionLayer, self).__init__(**kwargs)
        
    def build(self, input_shape):
        self.W = self.add_weight(name='att_weight', shape=(input_shape[-1], 1), initializer='normal')
        self.b = self.add_weight(name='att_bias', shape=(input_shape[1], 1), initializer='zeros')
        super(AttentionLayer, self).build(input_shape)
        
    def call(self, x):
        e = K.tanh(K.dot(x, self.W) + self.b) 
        a = K.softmax(e, axis=1)
        output = x * a
        if self.return_sequences: return output
        return K.sum(output, axis=1)

def GL_LSTM_Block(x, units, return_sequences=True):
    lstm_out = layers.LSTM(units, return_sequences=return_sequences, dropout=0.2)(x)
    norm_out = layers.LayerNormalization()(lstm_out)
    gate = layers.Dense(units, activation='sigmoid')(norm_out)
    return layers.Multiply()([norm_out, gate])

def attach_multi_outputs(shared):
    outputs = [
        layers.Dense(1, name='sinr_out')(shared),
        layers.Dense(1, name='th_out')(shared),
        layers.Dense(1, name='lat_out')(shared)
    ]
    if HAS_RELIABILITY: outputs.append(layers.Dense(1, name='rel_out')(shared))
    if HAS_SCORES:
        outputs.append(layers.Dense(1, name='score_video')(shared))
        outputs.append(layers.Dense(1, name='score_chat')(shared))
        outputs.append(layers.Dense(1, name='score_game')(shared))
    return outputs

def build_ours(input_shape):
    inp = layers.Input(shape=input_shape)
    x = layers.Conv1D(64, kernel_size=2, activation='swish', padding='same')(inp)
    x = layers.BatchNormalization()(x)
    attn_out = layers.MultiHeadAttention(num_heads=4, key_dim=64, dropout=0.1)(x, x)
    x = layers.Add()([x, attn_out])
    x = layers.LayerNormalization()(x)
    x = GL_LSTM_Block(x, 64, return_sequences=True)
    x = AttentionLayer(return_sequences=False)(x) 
    x = layers.Dropout(0.3)(x)
    shared = layers.Dense(64, activation='swish', kernel_regularizer=regularizers.l2(1e-3))(x)
    return models.Model(inputs=inp, outputs=attach_multi_outputs(shared))

def build_transformer(input_shape):
    inp = layers.Input(shape=input_shape)
    x = layers.Dense(64)(inp)
    attn_out = layers.MultiHeadAttention(num_heads=4, key_dim=64, dropout=0.2)(x, x)
    x = layers.Add()([x, attn_out]) 
    x = layers.LayerNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    shared = layers.Dense(64, activation='swish')(x)
    return models.Model(inputs=inp, outputs=attach_multi_outputs(shared))

# ==========================================
# 3. 训练深度学习模型 
# ==========================================
dl_models = {
    'Ours (CNN-GL_LSTM-Attn)': build_ours((SEQ_LEN, len(feature_cols))),
    'Transformer (Baseline)': build_transformer((SEQ_LEN, len(feature_cols)))
}

print("\n[训练阶段] 开始批量训练多任务深度学习模型 (预测物理KPI + 效能得分)...")
trained_dl_models = {}
early_stopper = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

for name, mdl in dl_models.items():
    print(f"---> 正在训练: {name}")
    opt = optimizers.Adam(learning_rate=0.001, amsgrad=True)
    mdl.compile(optimizer=opt, loss=LOSS_CONFIG, loss_weights=LOSS_WEIGHTS)
    
    mdl.fit(X_train_dl, y_train_dict, epochs=50, batch_size=64, verbose=0, validation_split=0.2, callbacks=[early_stopper])
    trained_dl_models[name] = mdl
    print(f"     {name} 训练完成！")

# ==========================================
# 4. 训练传统机器学习基准 (保留以供测试集评估)
# ==========================================
y_train_mat = y_scaled_mat[y_idx_arr[idx_train_seq]]
print("\n[对比] 训练 BP Neural Network...")
bp_model = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42)
bp_model.fit(X_train_flat, y_train_mat)

print("[对比] 训练 Random Forest...")
rf_model = MultiOutputRegressor(RandomForestRegressor(n_estimators=30, random_state=42))
rf_model.fit(X_train_flat, y_train_mat)

# ==========================================
# 5. 可解释性分析 (SHAP) - 保留
# ==========================================
def shap_analysis():
    print("\n[分析] 模型特征重要性分析功能已就绪 (可调用)。")

# ==========================================
# 6. 在线学习管理器 (保留)
# ==========================================
class OnlineLearner:
    def __init__(self, model, scaler, buffer_size=32, batch_size=16, log_callback=None):
        self.model = model
        self.buffer_size = buffer_size
        self.memory = [] 
        self.log_callback = log_callback
        
        for layer in self.model.layers:
            if isinstance(layer, layers.BatchNormalization): layer.trainable = False
        
        finetune_opt = optimizers.Adam(learning_rate=0.00001) 
        self.model.compile(optimizer=finetune_opt, loss=LOSS_CONFIG, loss_weights=LOSS_WEIGHTS)

    def log(self, msg):
        print(msg)
        if self.log_callback: self.log_callback(msg)

    def add_sample(self, x_seq, real_targets_dict):
        self.memory.append((x_seq, real_targets_dict))
        self.log(f"   [Buffer] 样本已捕获。缓冲池: {len(self.memory)}/{self.buffer_size}")
        if len(self.memory) >= self.buffer_size:
            self.trigger_update()

    def trigger_update(self):
        self.log("\n   >>> 触发在线自适应微调更新 ...")
        try:
            batch_data = list(self.memory)
            batch_x = np.vstack([item[0] for item in batch_data])
            y_dict = {}
            for key in LOSS_CONFIG.keys():
                y_dict[key] = np.array([item[1][key] for item in batch_data])
            self.model.train_on_batch(batch_x, y_dict)
            self.memory.clear() 
            self.log(f"   >>> 底层物理规律及效能映射 自适应微调完成。")
        except Exception:
            self.log("[警告] 在线更新异常")
            self.memory.clear()

# ==========================================
# 7. GUI 交互演示 (核心双轨对比区域)
# ==========================================
def interactive_demo_gui():
    root = tk.Tk()
    root.title(f"5G 效能预测系统 - 传统AHP vs 深度学习端到端 对比系统")
    root.geometry("720x780")
    style = ttk.Style()
    style.theme_use('clam')
    
    main_frame = ttk.Frame(root, padding="15")
    main_frame.pack(fill=tk.BOTH, expand=True)

    input_frame = ttk.LabelFrame(main_frame, text=" [第一步] 请输入当前环境参数与业务需求 ", padding="4")
    input_frame.pack(fill=tk.X, pady=5)
    
    input_vars = {}
    default_vals = {'Distance_m': 300.0, 'Network_Load': 0.6, 'Frequency_MHz': 3500.0, 'Tx_Power_dBm': 40.0, 'User_Speed_kmh': 15.0}
    labels_cn = ['1. 基站距离 (m):', '2. 网络负载 (0-1):', '3. 工作频率 (MHz):', '4. 发射功率 (dBm):', '5. 用户移速 (km/h):']
    
    for idx, col in enumerate(base_feature_cols):
        ttk.Label(input_frame, text=labels_cn[idx]).grid(row=idx, column=0, sticky=tk.W, pady=2, padx=5)
        var = tk.StringVar(value=str(default_vals[col]))
        input_vars[col] = var
        ttk.Entry(input_frame, textvariable=var, width=15).grid(row=idx, column=1, pady=2, padx=5)

    ttk.Label(input_frame, text="6. 业务场景分类:").grid(row=5, column=0, sticky=tk.W, pady=2, padx=5)
    svc_var = tk.StringVar(value="HD_Video")
    svc_combo = ttk.Combobox(input_frame, textvariable=svc_var, values=["HD_Video", "Voice_Chat", "URLLC_Gaming"], state='readonly', width=13)
    svc_combo.grid(row=5, column=1, pady=2, padx=5)

    predict_btn = ttk.Button(input_frame, text="执行系统评估 (传统对比 vs AI智能)", command=lambda: perform_prediction())
    predict_btn.grid(row=6, column=0, columnspan=2, pady=10) 

    res_frame = ttk.LabelFrame(main_frame, text=" >>> 综合评估结果与对比 ", padding="4")
    res_frame.pack(fill=tk.X, pady=5)
    
    res_labels = {}
    
    # 物理指标展示区
    phys_frame = ttk.Frame(res_frame)
    phys_frame.pack(fill=tk.X, pady=2)
    ttk.Label(phys_frame, text="【神经网络预测物理层指标】", foreground="gray").grid(row=0, column=0, columnspan=2, sticky=tk.W)
    
    phys_keys = ['SINR', 'Throughput', 'Latency']
    if HAS_RELIABILITY: phys_keys.append('Reliability')
    for i, key in enumerate(phys_keys):
        ttk.Label(phys_frame, text=f" - {key}:").grid(row=i+1, column=0, sticky=tk.W, pady=1)
        lbl = ttk.Label(phys_frame, text="等待预测...", foreground="black")
        lbl.grid(row=i+1, column=1, sticky=tk.W, padx=10, pady=1)
        res_labels[key] = lbl

    # 核心对比展示区 (Highlight!)
    comp_frame = ttk.Frame(res_frame)
    comp_frame.pack(fill=tk.X, pady=5)
    ttk.Label(comp_frame, text="【效能评估双轨对比】", font=('Arial', 10, 'bold')).grid(row=0, column=0, columnspan=2, sticky=tk.W, pady=(5,0))
    
    ttk.Label(comp_frame, text=">> 传统 AHP 公式计算得分:", font=('Arial', 10)).grid(row=1, column=0, sticky=tk.W, pady=2)
    lbl_ahp = ttk.Label(comp_frame, text="等待预测...", foreground="blue", font=('Arial', 11, 'bold'))
    lbl_ahp.grid(row=1, column=1, sticky=tk.W, padx=10)
    res_labels['AHP_Score'] = lbl_ahp

    ttk.Label(comp_frame, text=">> 深度神经网络 端到端预测:", font=('Arial', 10)).grid(row=2, column=0, sticky=tk.W, pady=2)
    lbl_ai = ttk.Label(comp_frame, text="等待预测...", foreground="red", font=('Arial', 11, 'bold'))
    lbl_ai.grid(row=2, column=1, sticky=tk.W, padx=10)
    res_labels['AI_Score'] = lbl_ai
    
# === 新增：智能诊断与优化建议区域 ===
    diag_frame = ttk.Frame(res_frame)
    diag_frame.pack(fill=tk.X, pady=(5, 0))
    ttk.Label(diag_frame, text="【智能诊断与优化建议】", font=('Arial', 10, 'bold')).grid(row=0, column=0, sticky=tk.W)
    
    diag_text = tk.Text(diag_frame, height=4, width=85, bg='#f9f9f9', fg='#333333', font=('Microsoft YaHei', 9), wrap=tk.WORD)
    diag_text.grid(row=1, column=0, pady=2)
    diag_text.insert(tk.END, "等待执行评估...")
    diag_text.config(state='disabled')
    
    # 在线校准区
    cal_frame = ttk.LabelFrame(main_frame, text=" [第二步] 系统校准反馈 (专家模式) ", padding="4")
    cal_frame.pack(fill=tk.X, pady=5)
    cal_vars = {}
    for i, key in enumerate(phys_keys):
        ttk.Label(cal_frame, text=f"真实 {key}:").grid(row=i//2, column=(i%2)*2, sticky=tk.E, pady=2, padx=5)
        var = tk.StringVar()
        cal_vars[key] = var
        ttk.Entry(cal_frame, textvariable=var, width=12).grid(row=i//2, column=(i%2)*2+1, pady=2, padx=5)

    cal_btn = ttk.Button(cal_frame, text="提交真实物理探测数据 (底层反推微调)", command=lambda: perform_calibration())
    cal_btn.grid(row=3, column=0, columnspan=4, pady=10)

    log_frame = ttk.LabelFrame(main_frame, text=" 系统日志 (在线学习监控) ", padding="5")
    log_frame.pack(fill=tk.BOTH, expand=True, pady=5)
    log_text = scrolledtext.ScrolledText(log_frame, height=3, state='disabled', bg='#f0f0f0')
    log_text.pack(fill=tk.BOTH, expand=True)

    def write_log(msg):
        log_text.config(state='normal')
        log_text.insert(tk.END, msg + "\n")
        log_text.see(tk.END)
        log_text.config(state='disabled')

    learner = OnlineLearner(trained_dl_models['Ours (CNN-GL_LSTM-Attn)'], scaler, buffer_size=3, log_callback=write_log)
    write_log("双轨对比系统初始化成功。等待输入参数执行横向对比...")

    gui_history_buffer = deque(maxlen=SEQ_LEN)
    current_input_seq = None
    current_unscaled_pred = None

    def perform_prediction():
        nonlocal current_input_seq, current_unscaled_pred
        try:
            raw_vals = {col: float(input_vars[col].get()) for col in base_feature_cols}
            eps = 1e-6
            att = raw_vals['Tx_Power_dBm'] / (raw_vals['Distance_m']**2 + eps)
            cap = raw_vals['Frequency_MHz'] * raw_vals['Network_Load']
            dop = raw_vals['User_Speed_kmh'] * raw_vals['Frequency_MHz'] / 1000.0
            
            sel_svc = svc_var.get()
            eng_row = [raw_vals[c] for c in base_feature_cols] + [att, cap, dop]
            scaled_row = scaler.transform([eng_row])[0]
            
            gui_history_buffer.clear()
            for _ in range(SEQ_LEN): gui_history_buffer.append(scaled_row)
            X_input_dl = np.array([list(gui_history_buffer)])      
            current_input_seq = X_input_dl 
            
            # 1. 神经网络多输出推理
            preds_ours = trained_dl_models['Ours (CNN-GL_LSTM-Attn)'].predict(X_input_dl, verbose=0)
            pred_scaled = np.array([p[0][0] for p in preds_ours]).reshape(1, -1)
            pred_unscaled = y_scaler.inverse_transform(pred_scaled)[0]
            current_unscaled_pred = pred_unscaled # 缓存供校准使用
            
            p_sinr = pred_unscaled[target_cols_for_scaling.index('SINR_dB')]
            p_th   = pred_unscaled[target_cols_for_scaling.index('Throughput_Mbps')]
            p_lat  = pred_unscaled[target_cols_for_scaling.index('Latency_ms')]
            p_rel  = pred_unscaled[target_cols_for_scaling.index('Reliability')] if HAS_RELIABILITY else 0.99
            
            # 2. 提取神经网络【直接预测】的对应场景得分
            if sel_svc == "HD_Video": p_ai_score = pred_unscaled[target_cols_for_scaling.index('Score_Video')]
            elif sel_svc == "Voice_Chat": p_ai_score = pred_unscaled[target_cols_for_scaling.index('Score_Chat')]
            else: p_ai_score = pred_unscaled[target_cols_for_scaling.index('Score_Game')]
            p_ai_score = max(min(p_ai_score, 100.0), 0.0)

            # 3. 使用传统 AHP + 效用函数 【间接计算】效能得分
            u_th = 1.0 / (1.0 + np.exp(-0.01 * (p_th - 150)))
            u_lat = 1.0 / (1.0 + np.exp(0.08 * (p_lat - 30)))
            u_rel = p_rel ** 10
            
            if sel_svc == "HD_Video":
                p_ahp_score = (W_VIDEO[0]*u_th + W_VIDEO[1]*u_lat + W_VIDEO[2]*u_rel) * 100
            elif sel_svc == "Voice_Chat":
                p_ahp_score = (W_CHAT[0]*u_th + W_CHAT[1]*u_lat + W_CHAT[2]*u_rel) * 100
            else:
                p_ahp_score = (W_GAME[0]*u_th + W_GAME[1]*u_lat + W_GAME[2]*u_rel) * 100
            p_ahp_score = max(min(p_ahp_score, 100.0), 0.0)

            # 4. 更新 GUI 显示
            res_labels['SINR'].config(text=f"{p_sinr:.2f} dB")
            res_labels['Throughput'].config(text=f"{p_th:.2f} Mbps")
            res_labels['Latency'].config(text=f"{p_lat:.2f} ms")
            if HAS_RELIABILITY: res_labels['Reliability'].config(text=f"{p_rel:.2%}")
            
            res_labels['AHP_Score'].config(text=f"{p_ahp_score:.2f} 分 (基于硬编码权重)")
            res_labels['AI_Score'].config(text=f"{p_ai_score:.2f} 分 (神经网络直接映射)")
            
            # === 新增：基于通信领域专业学术术语的智能诊断与优化策略 ===
            # === 新增：基于“需求-短板-优化”三段论的深度闭环诊断系统 ===
            diag_msg = ""
            if sel_svc == "HD_Video":
                if p_th < 20:
                    diag_msg = (
                        "[业务需求] 高清视频流媒体(eMBB)依赖持续的大带宽传输以维持播放缓冲池。\n"
                        f"[短板与影响] 当前吞吐量仅为 {p_th:.2f} Mbps，未能满足高码率视频的下行载荷门限，将直接导致播放缓冲区下溢，用户主观体验表现为频繁卡顿与画质降级。\n"
                        "[底层优化建议] 1. 触发移动负载均衡(MLB)，将边缘用户切换至邻近低负载小区；2. 增加为该用户分配的物理资源块(PRB)数量；3. 调整基站天线下倾角以提升目标区域的覆盖电平(RSRP)。"
                    )
                elif p_lat > 150:
                    diag_msg = (
                        "[业务需求] 视频业务虽对传输时延具有一定容忍度，但过高的初始控制面时延会影响TCP握手与首帧加载速度。\n"
                        f"[短板与影响] 当前端到端时延高达 {p_lat:.2f} ms，会导致视频初始寻址与首画缓冲时间显著变长，增加用户跳出率。\n"
                        "[底层优化建议] 1. 引入多接入边缘计算(MEC)，将热门视频内容下沉至边缘节点缓存；2. 优化MAC层调度优先级，减少底层排队等待时间。"
                    )
                else:
                    diag_msg = (
                        "[系统状态] 增强型移动宽带(eMBB)链路健康，带宽与时延均满足高清流媒体传输基准。\n"
                        "[底层优化建议] 当前信道容量存在较大冗余，建议启用非连续接收(DRX)机制以降低终端功耗，或动态下调下行基站发射功率以优化全网能效比。"
                    )
                    
            elif sel_svc == "Voice_Chat":
                if p_lat > 80:
                    diag_msg = (
                        "[业务需求] 实时语音(VoNR)属典型的对称恒定码率业务，对端到端时延和抖动极其敏感。\n"
                        f"[短板与影响] 往返时延突破 {p_lat:.2f} ms，已越过实时交互的心理物理学边界。用户端将出现严重的“抢话”、“回音”及交互错位，语音通信质量(MOS分)断崖式下降。\n"
                        "[底层优化建议] 1. 提升该承载的5G QoS标识(5QI)优先级；2. 采用半持续调度(SPS)为其预留固定的周期性传输资源；3. 触发切换机制至传输负荷更轻的微基站。"
                    )
                elif p_th < 1.0:
                    diag_msg = (
                        "[业务需求] 即使是AMR-WB等高效语音编码，也需要基础的保底传输带宽以维持连续的语音帧发送。\n"
                        f"[短板与影响] 下行带宽严重压缩至 {p_th:.2f} Mbps，表明无线链路层发生严重拥塞，语音数据包在RLC层面临被丢弃的风险。\n"
                        "[底层优化建议] 1. 启动无线资源管理(RRM)拥塞控制，强制卸载或抢占非实时业务(如后台下载)的带宽资源；2. 动态降低语音自适应编码速率。"
                    )
                else:
                    diag_msg = (
                        "[系统状态] 实时通信会话链路连接可靠，低时延与低抖动特性维持良好。\n"
                        "[底层优化建议] 建议固化现有的半持续调度(SPS)策略，防范未知突发流量对当前语音承载链路的冲击。"
                    )
                    
            elif sel_svc == "URLLC_Gaming":
                if p_lat > 40 or p_rel < 0.99:
                    diag_msg = (
                        "[业务需求] 电竞与工业控制(URLLC)要求极其严苛的确定性低时延(通常<20-30ms)与极高可靠性(99.999%)，以保障端到端状态的瞬时同步。\n"
                        f"[短板与影响] 当前时延劣化至 {p_lat:.2f} ms 且可靠性降至 {p_rel*100:.2f}%。这种数据包延迟或丢失会导致游戏状态机失步(如操作无响应、人物瞬移)，体验评价直接归零。\n"
                        "[底层优化建议] 1. 立即实例化URLLC专属网络切片，实施绝对的物理层隔离；2. 降低调制编码策略(MCS)阶数以增加抗干扰冗余；3. 允许URLLC流量抢占(Puncturing)普通宽带业务的信道资源。"
                    )
                else:
                    diag_msg = (
                        "[系统状态] 极低时延与高可靠性物理信道维持稳定态，完美契合超可靠低延迟通信规范。\n"
                        "[底层优化建议] 当前策略最优。建议维持专属网络切片的物理资源隔离边界，持续监控空口信道质量指示(CQI)以应对潜在衰落。"
                    )

            # 更新 GUI 诊断文本框
            diag_text.config(state='normal')
            diag_text.delete(1.0, tk.END)
            diag_text.insert(tk.END, diag_msg)
            diag_text.config(state='disabled')
            # 更新 GUI 诊断文本框
            diag_text.config(state='normal')
            diag_text.delete(1.0, tk.END)
            diag_text.insert(tk.END, diag_msg)
            diag_text.config(state='disabled')
            # 更新 GUI 诊断文本框
            diag_text.config(state='normal')
            diag_text.delete(1.0, tk.END)
            diag_text.insert(tk.END, diag_msg)
            diag_text.config(state='disabled')
            
            cal_vars['SINR'].set(f"{p_sinr:.2f}")
            cal_vars['Throughput'].set(f"{p_th:.2f}")
            cal_vars['Latency'].set(f"{p_lat:.2f}")
            if HAS_RELIABILITY: cal_vars['Reliability'].set(f"{p_rel:.4f}")
                
            write_log(f"已完成 {sel_svc} 场景双轨评估。AI 分数 vs AHP 分数 对比已生成。")
            
        except Exception as e:
            messagebox.showerror("运行错误", str(e))
            traceback.print_exc()

    def perform_calibration():
        if current_input_seq is None:
            messagebox.showwarning("提示", "请先执行预测再进行校准！")
            return
        try:
            # 1. 读取用户输入的真实底层数据
            real_sinr = float(cal_vars['SINR'].get())
            real_th = float(cal_vars['Throughput'].get())
            real_lat = float(cal_vars['Latency'].get())
            real_rel = float(cal_vars['Reliability'].get()) if HAS_RELIABILITY else 0.99
            
            # 2. 模拟 MATLAB 的环境映射机制，反推真实的 QoE 分数
            s_vid = 0.7 * min(100, 30*np.log10(real_th+1)) + 0.3 * (100 - (100/(1+np.exp(-0.05*(real_lat-100)))))
            s_chat = 0.4 * min(100, real_th*50) + 0.6 * (100 - (100/(1+np.exp(-0.08*(real_lat-60)))))
            s_game = 0.1 * min(100, real_th*20) + 0.5 * (100 - (100/(1+np.exp(-0.2*(real_lat-40))))) + 0.4 * ((real_rel**50)*100)
            
            # 3. 按目标顺序拼装完整数组并 Scaling
            raw_target_array = np.zeros(len(target_cols_for_scaling))
            raw_target_array[target_cols_for_scaling.index('SINR_dB')] = real_sinr
            raw_target_array[target_cols_for_scaling.index('Throughput_Mbps')] = real_th
            raw_target_array[target_cols_for_scaling.index('Latency_ms')] = real_lat
            if HAS_RELIABILITY: raw_target_array[target_cols_for_scaling.index('Reliability')] = real_rel
            if HAS_SCORES:
                raw_target_array[target_cols_for_scaling.index('Score_Video')] = max(0, min(100, s_vid))
                raw_target_array[target_cols_for_scaling.index('Score_Chat')] = max(0, min(100, s_chat))
                raw_target_array[target_cols_for_scaling.index('Score_Game')] = max(0, min(100, s_game))
                
            scaled_targets = y_scaler.transform([raw_target_array])[0]
            
            # 4. 构建字典传递给在线学习器
            real_targets_dict = {}
            for i, col in enumerate(target_cols_for_scaling):
                if col == 'SINR_dB': real_targets_dict['sinr_out'] = scaled_targets[i]
                elif col == 'Throughput_Mbps': real_targets_dict['th_out'] = scaled_targets[i]
                elif col == 'Latency_ms': real_targets_dict['lat_out'] = scaled_targets[i]
                elif col == 'Reliability': real_targets_dict['rel_out'] = scaled_targets[i]
                elif col == 'Score_Video': real_targets_dict['score_video'] = scaled_targets[i]
                elif col == 'Score_Chat': real_targets_dict['score_chat'] = scaled_targets[i]
                elif col == 'Score_Game': real_targets_dict['score_game'] = scaled_targets[i]
            
            write_log("-> 正在编码多维度探测数据并送入在线优化器...")
            learner.add_sample(current_input_seq, real_targets_dict)
            
        except Exception as e:
            messagebox.showerror("运行错误", str(e))
    
    root.resizable(True, True) # 确保窗口是可以被鼠标拖动改变大小的
    root.mainloop()

if __name__ == "__main__":
    print("\n[系统启动] 数据处理与模型预训练完毕，即将启动对比评估可视化界面...")
    interactive_demo_gui()