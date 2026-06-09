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
candidate_paths = [
    '5G_Effectiveness_Dataset.csv',
    r'C:\Users\yang\Desktop\bysj\bs\5G_Effectiveness_Dataset.csv'
]

data_path = None
for path in candidate_paths:
    if os.path.exists(path):
        data_path = path
        break

if data_path is None:
    print(f"\n[错误] 找不到数据集文件。请检查路径。")
    sys.exit(1)

print(f"\n[系统] 正在读取数据集: {data_path} ...")
df_raw = pd.read_csv(data_path)

# --- 适配 AHP 业务需求切片特征 (One-Hot Encoding) ---
if 'Service_Type' in df_raw.columns:
    print("[系统] 识别到业务类型 (Service_Type) 列，正在进行独热编码...")
    df_raw['Svc_HD_Video'] = (df_raw['Service_Type'] == 'HD_Video').astype(float)
    df_raw['Svc_Voice_Chat'] = (df_raw['Service_Type'] == 'Voice_Chat').astype(float)
    df_raw['Svc_URLLC_Gaming'] = (df_raw['Service_Type'] == 'URLLC_Gaming').astype(float)
else:
    print("[警告] 未检测到 Service_Type 列，默认以 HD_Video 兼容处理。")
    df_raw['Svc_HD_Video'] = 1.0
    df_raw['Svc_Voice_Chat'] = 0.0
    df_raw['Svc_URLLC_Gaming'] = 0.0
    
svc_cols = ['Svc_HD_Video', 'Svc_Voice_Chat', 'Svc_URLLC_Gaming']

def engineer_features(df_in):
    df = df_in.copy()
    eps = 1e-6
    df['Signal_Attenuation'] = df['Tx_Power_dBm'] / (df['Distance_m']**2 + eps)
    df['Capacity_Potential'] = df['Frequency_MHz'] * df['Network_Load']
    df['Doppler_Risk'] = df['User_Speed_kmh'] * df['Frequency_MHz'] / 1000.0
    return df

df = engineer_features(df_raw)

base_feature_cols = ['Distance_m', 'Network_Load', 'Frequency_MHz', 'Tx_Power_dBm', 'User_Speed_kmh']
feature_cols = base_feature_cols + ['Signal_Attenuation', 'Capacity_Potential', 'Doppler_Risk'] + svc_cols

HAS_RELIABILITY = 'Reliability' in df.columns

X = df[feature_cols]

# [重构点] 保留 Effectiveness_Score 用于 Benchmark，但从神经网络预测目标中剥离
target_cols_for_scaling = ['SINR_dB', 'Throughput_Mbps', 'Latency_ms']
if HAS_RELIABILITY: target_cols_for_scaling.append('Reliability')
target_cols_for_scaling.append('Effectiveness_Score') 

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

# [重构点] 标签只输出纯物理指标
def get_labels_seq(indices_seq):
    real_idx = y_idx_arr[indices_seq]
    labels = {
        'sinr_out': y_scaled_mat[real_idx, 0],
        'th_out':   y_scaled_mat[real_idx, 1],
        'lat_out':  y_scaled_mat[real_idx, 2],
    }
    if HAS_RELIABILITY:
        labels['rel_out'] = y_scaled_mat[real_idx, 3]
    return labels

y_train_dict = get_labels_seq(idx_train_seq)
y_test_dict = get_labels_seq(idx_test_seq)

# [重构点] 彻底剥离效能得分 Loss，完全依靠物理指标拟合
LOSS_CONFIG = {
    'sinr_out': Huber(delta=1.0), 
    'th_out':   Huber(delta=1.0),  
    'lat_out':  Huber(delta=1.0)
}
LOSS_WEIGHTS = {'sinr_out': 1.0, 'th_out': 1.0, 'lat_out': 1.0}
if HAS_RELIABILITY:
    LOSS_CONFIG['rel_out'] = Huber(delta=1.0)
    LOSS_WEIGHTS['rel_out'] = 1.0

# ==========================================
# 1.5 [架构级前置] AHP 效能评估引擎引擎 (全局共享)
# ==========================================
def calculate_ahp_weights(matrix):
    eigvals, eigvecs = np.linalg.eig(matrix)
    max_idx = np.argmax(np.real(eigvals))
    w = np.real(eigvecs[:, max_idx])
    return w / np.sum(w)

# [吞吐量, 时延, 可靠性] 对比判断矩阵
A_video = np.array([[1, 5, 3], [1/5, 1, 1/2], [1/3, 2, 1]])
A_chat = np.array([[1, 1/3, 1/2], [3, 1, 2], [2, 1/2, 1]])
A_game = np.array([[1, 1/7, 1/5], [7, 1, 2], [5, 1/2, 1]])

W_VIDEO = calculate_ahp_weights(A_video)
W_CHAT = calculate_ahp_weights(A_chat)
W_GAME = calculate_ahp_weights(A_game)

# ==========================================
# 2. 定义各种神经网络层与架构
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
        if self.return_sequences:
            return output
        return K.sum(output, axis=1)

class PolyApproxLayer(layers.Layer):
    def __init__(self, units, degree=3, **kwargs):
        super(PolyApproxLayer, self).__init__(**kwargs)
        self.units = units
        self.degree = degree
        
    def build(self, input_shape):
        self.w = self.add_weight(shape=(input_shape[-1], self.units, self.degree),
                                 initializer='glorot_uniform', trainable=True)
        super(PolyApproxLayer, self).build(input_shape)
        
    def call(self, x):
        res = 0
        for d in range(1, self.degree + 1):
            x_power = K.pow(x, d)
            res += K.dot(x_power, self.w[:, :, d-1])
        return layers.Activation('swish')(res)

def GL_LSTM_Block(x, units, return_sequences=True):
    lstm_out = layers.LSTM(units, return_sequences=return_sequences, dropout=0.2)(x)
    norm_out = layers.LayerNormalization()(lstm_out)
    gate = layers.Dense(units, activation='sigmoid')(norm_out)
    return layers.Multiply()([norm_out, gate])

# [重构点] 仅附加物理层指标 Dense，斩断对 Effectiveness_Score 的依赖
def attach_multi_outputs(shared, name_prefix=""):
    out_sinr = layers.Dense(1, name=f'sinr_out')(shared)
    out_th   = layers.Dense(1, name=f'th_out')(shared)
    out_lat  = layers.Dense(1, name=f'lat_out')(shared)
    outputs = [out_sinr, out_th, out_lat]
    if HAS_RELIABILITY:
        out_rel = layers.Dense(1, name=f'rel_out')(shared)
        outputs.append(out_rel)
    return outputs

def build_ours(input_shape):
    inp = layers.Input(shape=input_shape)
    x = layers.Conv1D(64, kernel_size=2, activation='swish', padding='same', kernel_initializer='he_normal')(inp)
    x = layers.BatchNormalization()(x)
    attn_out = layers.MultiHeadAttention(num_heads=4, key_dim=64, dropout=0.1)(x, x)
    x = layers.Add()([x, attn_out])
    x = layers.LayerNormalization()(x)
    x = GL_LSTM_Block(x, 64, return_sequences=True)
    x = AttentionLayer(return_sequences=False)(x) 
    x = layers.Dropout(0.3)(x)
    shared = layers.Dense(64, activation='swish', kernel_initializer='he_normal', kernel_regularizer=regularizers.l2(1e-3))(x)
    return models.Model(inputs=inp, outputs=attach_multi_outputs(shared))

def build_ours_no_cnn(input_shape):
    inp = layers.Input(shape=input_shape)
    x = layers.Dense(64, activation='swish')(inp) 
    x = layers.BatchNormalization()(x)
    attn_out = layers.MultiHeadAttention(num_heads=4, key_dim=64, dropout=0.1)(x, x)
    x = layers.Add()([x, attn_out])
    x = layers.LayerNormalization()(x)
    x = GL_LSTM_Block(x, 64, return_sequences=True)
    x = AttentionLayer(return_sequences=False)(x) 
    x = layers.Dropout(0.3)(x)
    shared = layers.Dense(64, activation='swish', kernel_initializer='he_normal', kernel_regularizer=regularizers.l2(1e-3))(x)
    return models.Model(inputs=inp, outputs=attach_multi_outputs(shared))

def build_ours_no_attn(input_shape):
    inp = layers.Input(shape=input_shape)
    x = layers.Conv1D(64, kernel_size=2, activation='swish', padding='same', kernel_initializer='he_normal')(inp)
    x = layers.BatchNormalization()(x)
    x = GL_LSTM_Block(x, 64, return_sequences=False) 
    x = layers.Dropout(0.3)(x)
    shared = layers.Dense(64, activation='swish', kernel_initializer='he_normal', kernel_regularizer=regularizers.l2(1e-3))(x)
    return models.Model(inputs=inp, outputs=attach_multi_outputs(shared))

def build_ours_no_gl_lstm(input_shape):
    inp = layers.Input(shape=input_shape)
    x = layers.Conv1D(64, kernel_size=2, activation='swish', padding='same', kernel_initializer='he_normal')(inp)
    x = layers.BatchNormalization()(x)
    attn_out = layers.MultiHeadAttention(num_heads=4, key_dim=64, dropout=0.1)(x, x)
    x = layers.Add()([x, attn_out])
    x = layers.LayerNormalization()(x)
    x = layers.LSTM(64, return_sequences=True, dropout=0.2)(x) 
    x = AttentionLayer(return_sequences=False)(x) 
    x = layers.Dropout(0.3)(x)
    shared = layers.Dense(64, activation='swish', kernel_initializer='he_normal', kernel_regularizer=regularizers.l2(1e-3))(x)
    return models.Model(inputs=inp, outputs=attach_multi_outputs(shared))

def build_transformer(input_shape):
    inp = layers.Input(shape=input_shape)
    feature_embeddings = []
    for i in range(input_shape[0]):
        feat = inp[:, i:i+1, :]
        feat_emb = layers.Dense(32, activation='swish', kernel_initializer='he_normal')(feat)
        feature_embeddings.append(feat_emb)
    x_proj = layers.Concatenate(axis=1)(feature_embeddings)
    positions = tf.range(start=0, limit=input_shape[0], delta=1)
    pos_emb = layers.Embedding(input_dim=input_shape[0], output_dim=32)(positions)
    x_proj = x_proj + pos_emb
    x_norm1 = layers.LayerNormalization()(x_proj)
    attn_out = layers.MultiHeadAttention(num_heads=4, key_dim=32, dropout=0.2)(x_norm1, x_norm1)
    x = layers.Add()([x_proj, attn_out]) 
    x_norm2 = layers.LayerNormalization()(x)
    ffn_out = layers.Dense(64, activation='swish', kernel_initializer='he_normal')(x_norm2)
    ffn_out = layers.Dropout(0.2)(ffn_out)
    ffn_out = layers.Dense(32)(ffn_out)
    x = layers.Add()([x, ffn_out])
    x = layers.LayerNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    shared = layers.Dense(64, activation='swish', kernel_initializer='he_normal', kernel_regularizer=regularizers.l2(1e-3))(x)
    return models.Model(inputs=inp, outputs=attach_multi_outputs(shared))

def build_poly_net(input_shape):
    inp = layers.Input(shape=(input_shape[0],))
    x = PolyApproxLayer(64, degree=3)(inp)
    x = layers.LayerNormalization()(x) 
    x = layers.Dropout(0.2)(x) 
    shared = PolyApproxLayer(64, degree=3)(x)
    shared = layers.LayerNormalization()(shared)
    return models.Model(inputs=inp, outputs=attach_multi_outputs(shared))

def build_gl_lstm(input_shape):
    inp = layers.Input(shape=input_shape)
    x = GL_LSTM_Block(inp, 64, return_sequences=False)
    x = layers.Dropout(0.3)(x)
    shared = layers.Dense(64, activation='swish', kernel_initializer='he_normal', kernel_regularizer=regularizers.l2(1e-3))(x)
    return models.Model(inputs=inp, outputs=attach_multi_outputs(shared))

# ==========================================
# 3. 训练深度学习模型 (纯物理指标训练)
# ==========================================
dl_models = {
    'Ours (CNN-GL_LSTM-Attn)': build_ours((SEQ_LEN, len(feature_cols))),
    'Transformer (Time-Series)': build_transformer((SEQ_LEN, len(feature_cols))),
    'Poly-Net (Polynomial-Approximation)': build_poly_net((SEQ_LEN * len(feature_cols), )),
    'GL-LSTM (Gated-LayerNorm-LSTM)': build_gl_lstm((SEQ_LEN, len(feature_cols)))
}

ablation_models_dict = {
    'Ablation: w/o CNN': build_ours_no_cnn((SEQ_LEN, len(feature_cols))),
    'Ablation: w/o Attention': build_ours_no_attn((SEQ_LEN, len(feature_cols))),
    'Ablation: w/o GL-LSTM (LSTM)': build_ours_no_gl_lstm((SEQ_LEN, len(feature_cols)))
}

print("\n[训练阶段] 开始批量训练深度学习主模型 (仅锚定纯物理客观指标)...")
trained_dl_models = {}
model_histories = {} 
# [重构点] 监控总 Loss，而非效能分 Loss
early_stopper = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True, mode='min')
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=6, min_lr=1e-5, verbose=0, mode='min')

all_models_to_train = {**dl_models, **ablation_models_dict}

for name, mdl in all_models_to_train.items():
    if "Ablation" in name:
        print(f"\n---> [学术论证] 正在训练消融模型: {name}")
    else:
        print(f"\n---> 正在训练: {name}")
        
    opt = optimizers.Adam(learning_rate=0.001, amsgrad=True, clipnorm=1.0)
    mdl.compile(optimizer=opt, loss=LOSS_CONFIG, loss_weights=LOSS_WEIGHTS)
    
    train_input = X_train_flat if 'Poly-Net' in name else X_train_dl
    
    history = mdl.fit(
        train_input, y_train_dict,
        epochs=80, batch_size=64, verbose=0, 
        validation_split=0.2, callbacks=[early_stopper, lr_scheduler]
    )
    trained_dl_models[name] = mdl
    model_histories[name] = history 
    print(f"     {name} 训练完成！")

core_model_params = trained_dl_models['Ours (CNN-GL_LSTM-Attn)'].count_params()
print(f"\n[模型部署分析] Ours 核心模型总参数量 (Total Params): {core_model_params:,}")
print("[模型部署分析] 剥离效能分预测后架构更加轻量，满足边缘计算苛刻要求。")

def plot_loss(hist):
    plt.figure(figsize=(10, 6))
    if 'loss' in hist.history:
        plt.plot(hist.history['loss'], label='Train Total Physical Loss', color='#d62728', linewidth=2)
    if 'val_loss' in hist.history:
        plt.plot(hist.history['val_loss'], label='Val Total Physical Loss', color='#1f77b4', linestyle='--')
    plt.title('Total Physical Loss - Ours Core Model')
    plt.xlabel('Epoch'); plt.ylabel('Loss')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.savefig('Training_Loss.png', dpi=300)
    plt.close()
    print("\n>>> 单独的核心模型训练曲线已保存: Training_Loss.png")

plot_loss(model_histories['Ours (CNN-GL_LSTM-Attn)'])

# ==========================================
# 4. 训练传统机器学习基准 (RF & BP)
# ==========================================
y_list = [y_train_dict['sinr_out'], y_train_dict['th_out'], y_train_dict['lat_out']]
if HAS_RELIABILITY: y_list.append(y_train_dict['rel_out'])
y_train_mat = np.column_stack(y_list)

print("\n[对比] 训练 BP Neural Network...")
bp_model = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=800, random_state=42)
bp_model.fit(X_train_flat, y_train_mat)

print("[对比] 训练 Random Forest...")
rf_model = MultiOutputRegressor(RandomForestRegressor(n_estimators=50, random_state=42))
rf_model.fit(X_train_flat, y_train_mat)

# ==========================================
# 5. 全面深度评估与对比分析 (AHP 动态映射引擎)
# ==========================================
def evaluation_pipeline():
    print("\n" + "="*90)
    print("      5G 通信效能预测系统 - 极客终极评估报告 (物理剥离 + 动态 AHP 映射版)")
    print("="*90)
    
    # 提取真实的效能得分作为基准 Benchmark
    y_true_unscaled_mat = y_raw_df.iloc[y_idx_arr[idx_test_seq]].values
    y_true_eff = y_true_unscaled_mat[:, -1] 
    
    # [新增核心] 提取测试集序列最后一个时间步的真实业务切片特征
    idx_vid = feature_cols.index('Svc_HD_Video')
    idx_chat = feature_cols.index('Svc_Voice_Chat')
    idx_game = feature_cols.index('Svc_URLLC_Gaming')
    
    svc_vid_arr = X_test_raw_seq[:, -1, idx_vid]
    svc_chat_arr = X_test_raw_seq[:, -1, idx_chat]
    svc_game_arr = X_test_raw_seq[:, -1, idx_game]

    def compute_batch_ahp_effectiveness(th_arr, lat_arr, rel_arr):
        # 物理指标效用映射 (Utility Functions)
        u_th = 1.0 / (1.0 + np.exp(-0.01 * (th_arr - 150)))
        u_lat = 1.0 / (1.0 + np.exp(0.08 * (lat_arr - 30)))
        u_rel = rel_arr ** 10
        # 动态应用切片权重
        eff = (svc_vid_arr * (W_VIDEO[0]*u_th + W_VIDEO[1]*u_lat + W_VIDEO[2]*u_rel) +
               svc_chat_arr * (W_CHAT[0]*u_th + W_CHAT[1]*u_lat + W_CHAT[2]*u_rel) +
               svc_game_arr * (W_GAME[0]*u_th + W_GAME[1]*u_lat + W_GAME[2]*u_rel))
        return np.clip(eff, 0.0, 1.0)

    results = {}
    for name, mdl in trained_dl_models.items():
        test_input = X_test_flat if 'Poly-Net' in name else X_test_dl
        preds_list = mdl.predict(test_input, verbose=0)
        pred_scaled_mat = np.column_stack([p.flatten() for p in preds_list])
        
        # 补齐一个全 0 列代替 Effectiveness_Score，以适配之前基于 5 个列拟合的 Scaler
        dummy_eff = np.zeros((pred_scaled_mat.shape[0], 1))
        pred_scaled_mat_full = np.hstack((pred_scaled_mat, dummy_eff))
        pred_unscaled_mat = y_scaler.inverse_transform(pred_scaled_mat_full)
        
        # 提取模型预测的物理客观指标
        p_th = pred_unscaled_mat[:, 1]
        p_lat = pred_unscaled_mat[:, 2]
        p_rel = pred_unscaled_mat[:, 3] if HAS_RELIABILITY else np.full_like(p_th, 0.99)
        
        # 使用 AHP 结合业务场景切分，计算最终效能得分
        results[name] = compute_batch_ahp_effectiveness(p_th, p_lat, p_rel)
        
    # 对机器学习基准执行相同逻辑
    preds_bp_scaled = bp_model.predict(X_test_flat)
    preds_bp_scaled_full = np.hstack((preds_bp_scaled, np.zeros((preds_bp_scaled.shape[0], 1))))
    bp_unscaled = y_scaler.inverse_transform(preds_bp_scaled_full)
    results['BP Neural Net'] = compute_batch_ahp_effectiveness(bp_unscaled[:, 1], bp_unscaled[:, 2], bp_unscaled[:, 3] if HAS_RELIABILITY else np.full_like(bp_unscaled[:, 1], 0.99))
    
    preds_rf_scaled = rf_model.predict(X_test_flat)
    preds_rf_scaled_full = np.hstack((preds_rf_scaled, np.zeros((preds_rf_scaled.shape[0], 1))))
    rf_unscaled = y_scaler.inverse_transform(preds_rf_scaled_full)
    results['Random Forest'] = compute_batch_ahp_effectiveness(rf_unscaled[:, 1], rf_unscaled[:, 2], rf_unscaled[:, 3] if HAS_RELIABILITY else np.full_like(rf_unscaled[:, 1], 0.99))
    
    print(f"{'Method':<35} | {'RMSE':<10} | {'MAE':<10} | {'R2 Score':<10} | {'P99 (URLLC)':<10}")
    print("-" * 88)
    
    colors = ['#d62728', '#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#8c564b']
    
    for name, y_pred in results.items():
        abs_errs = np.abs(y_true_eff - y_pred)
        rmse = np.sqrt(mean_squared_error(y_true_eff, y_pred))
        mae = np.mean(abs_errs)
        r2 = r2_score(y_true_eff, y_pred)
        p99_err = np.percentile(abs_errs, 99) 
        print(f"{name:<35} | {rmse:<10.4f} | {mae:<10.4f} | {r2:<10.4f} | {p99_err:<10.4f}")

    main_model_names = [k for k in results.keys() if "Ablation" not in k]
    ablation_model_names = ['Ours (CNN-GL_LSTM-Attn)'] + [k for k in results.keys() if "Ablation" in k]

    plt.figure(figsize=(8, 7))
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5) 
    for i, name in enumerate(main_model_names):
        color = colors[i % len(colors)]
        plt.scatter(y_true_eff[:300], results[name][:300], alpha=0.4, label=name, color=color, s=15)
    plt.title('Ground Truth vs Prediction (Effectiveness) - Main Models')
    plt.xlabel('True Effectiveness Score')
    plt.ylabel('Predicted Effectiveness Score')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.gca().set_aspect('equal')
    plt.tight_layout()
    plt.savefig('Eval_1_Scatter_MultiModels.png', dpi=300)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(y_true_eff[:50], 'k-', linewidth=3, label='Ground Truth')
    for i, name in enumerate(main_model_names):
        color = colors[i % len(colors)]
        lw = 2.5 if 'Ours' in name else 1.2
        ls = '-' if 'Ours' in name else '--'
        plt.plot(results[name][:50], linestyle=ls, linewidth=lw, label=name, color=color)
    plt.title('Prediction Trend (Top 50 Samples) - Main Models')
    plt.xlabel('Sample Index')
    plt.ylabel('Effectiveness Score')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left') 
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('Eval_2_Trend_MultiModels.png', dpi=300)
    plt.close()

    plt.figure(figsize=(10, 6))
    for i, name in enumerate([k for k in dl_models.keys()]):
        hist = model_histories[name]
        color = colors[i % len(colors)]
        if 'val_loss' in hist.history:
            val_loss = hist.history['val_loss']
            lw = 2.5 if 'Ours' in name else 1.5
            plt.plot(val_loss, label=name, color=color, linewidth=lw)
    plt.title('Validation Total Physical Loss (Scaled) Over Epochs')
    plt.xlabel('Epoch'); plt.ylabel('Validation Loss')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('Eval_3_Loss_MultiModels.png', dpi=300)
    plt.close()

    print("\n[分析] 正在生成模型误差与架构拟合深度对比图表 (已按要求拆分成两张图)...")
    abs_errors = {name: np.abs(y_true_eff - results[name]) for name in main_model_names}
    
    # === 拆分出的图一：箱体图 ===
    fig4a, ax_box = plt.subplots(figsize=(10, 7))
    box_data = [abs_errors[name] for name in main_model_names]
    bplot = ax_box.boxplot(box_data, patch_artist=True, tick_labels=main_model_names)
    for i, patch in enumerate(bplot['boxes']):
        patch.set_facecolor(colors[i % len(colors)])
        patch.set_alpha(0.6)
    ax_box.set_title('Absolute Prediction Error Distribution (Main Models)')
    ax_box.set_ylabel('Absolute Error |True - Pred|')
    ax_box.tick_params(axis='x', rotation=45)
    ax_box.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('Eval_4a_Error_Boxplot.png', dpi=300)
    plt.close()
    
    # === 拆分出的图二：柱状图 ===
    fig4b, ax_bar = plt.subplots(figsize=(10, 7))
    x = np.arange(len(main_model_names))
    width = 0.25
    rmse_list = [np.sqrt(mean_squared_error(y_true_eff, results[name])) for name in main_model_names]
    mae_list = [mean_absolute_error(y_true_eff, results[name]) for name in main_model_names]
    r2_list = [r2_score(y_true_eff, results[name]) for name in main_model_names]
    ax_bar.bar(x - width, rmse_list, width, label='RMSE', color='#1f77b4')
    ax_bar.bar(x, mae_list, width, label='MAE', color='#ff7f0e')
    ax_bar.bar(x + width, r2_list, width, label='R2 Score', color='#2ca02c')
    ax_bar.set_title('Architecture Fitting Metrics Comparison')
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(main_model_names, rotation=45)
    ax_bar.legend()
    ax_bar.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('Eval_4b_Error_Comparison.png', dpi=300)
    plt.close()

    print("[分析] 正在生成核心算法消融实验对比图 (Ablation Study)...")
    plt.figure(figsize=(10, 6))
    abl_x = np.arange(len(ablation_model_names))
    abl_rmse = [np.sqrt(mean_squared_error(y_true_eff, results[n])) for n in ablation_model_names]
    abl_mae = [mean_absolute_error(y_true_eff, results[n]) for n in ablation_model_names]
    
    plt.bar(abl_x - 0.2, abl_rmse, 0.4, label='RMSE', color='#d62728', alpha=0.8)
    plt.bar(abl_x + 0.2, abl_mae, 0.4, label='MAE', color='#1f77b4', alpha=0.8)
    
    plt.axhline(y=abl_rmse[0], color='#d62728', linestyle='--', alpha=0.5, label='Ours RMSE Baseline')
    plt.axhline(y=abl_mae[0], color='#1f77b4', linestyle='--', alpha=0.5, label='Ours MAE Baseline')
    
    plt.title('Ablation Study: Impact of Model Components (Lower is Better)')
    plt.ylabel('Error Metric')
    plt.xticks(abl_x, ablation_model_names, rotation=15)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('Eval_5_Ablation_Study.png', dpi=300)
    plt.close()
    print("[图表] 消融实验报告图已保存: Eval_5_Ablation_Study.png")

# ==========================================
# 6. 推理延迟计算 (Inference Latency)
# ==========================================
def latency_analysis():
    print("\n" + "="*80)
    print("      [附加优化] 5G 边缘部署可行性分析：单样本推理延迟测试 (Inference Latency)")
    print("="*80)
    
    latency_results = {}
    num_warmup = 10 
    num_test = 100  
    
    sample_dl = X_test_dl[0:1] 
    sample_flat = X_test_flat[0:1] 
    
    main_models = [k for k in trained_dl_models.keys() if "Ablation" not in k]
    for name in main_models:
        mdl = trained_dl_models[name]
        inp = sample_flat if 'Poly-Net' in name else sample_dl
        for _ in range(num_warmup):
            _ = mdl.predict(inp, verbose=0)
        start_time = time.perf_counter()
        for _ in range(num_test):
            _ = mdl.predict(inp, verbose=0)
        end_time = time.perf_counter()
        
        avg_latency_ms = ((end_time - start_time) / num_test) * 1000
        latency_results[name] = avg_latency_ms

    for _ in range(num_warmup):
        _ = rf_model.predict(sample_flat)
    start_time = time.perf_counter()
    for _ in range(num_test):
        _ = rf_model.predict(sample_flat)
    end_time = time.perf_counter()
    latency_results['Random Forest'] = ((end_time - start_time) / num_test) * 1000
    
    for _ in range(num_warmup):
        _ = bp_model.predict(sample_flat)
    start_time = time.perf_counter()
    for _ in range(num_test):
        _ = bp_model.predict(sample_flat)
    end_time = time.perf_counter()
    latency_results['BP Neural Net'] = ((end_time - start_time) / num_test) * 1000

    print(f"{'Method':<35} | {'Avg Latency (ms)':<15}")
    print("-" * 55)
    for name, lat in sorted(latency_results.items(), key=lambda x: x[1]):
        print(f"{name:<35} | {lat:<15.4f}")
        
    plt.figure(figsize=(10, 6))
    names = list(latency_results.keys())
    lats = list(latency_results.values())
    
    colors = ['#d62728', '#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#8c564b']
    bars = plt.bar(names, lats, color=colors[:len(names)], alpha=0.8)
    
    plt.axhline(y=10.0, color='r', linestyle='--', alpha=0.6, label='5G URLLC Target (<10ms)')
    
    plt.title('Single Sample Inference Latency Comparison (Edge Device Feasibility)')
    plt.ylabel('Latency (Milliseconds, ms)')
    plt.xticks(rotation=25, ha='right')
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + (yval * 0.05), f'{yval:.2f} ms', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('Eval_6_Inference_Latency.png', dpi=300)
    plt.close()
    print("[图表] 推理延迟评估报告图已保存: Eval_6_Inference_Latency.png")

# ==========================================
# 7. 可解释性分析 (SHAP 适配纯物理映射)
# ==========================================
def shap_analysis():
    if SHAP_AVAILABLE:
        print("\n[分析] 正在针对核心模型生成 SHAP 可解释性报告...")
        try:
            core_model = trained_dl_models['Ours (CNN-GL_LSTM-Attn)']
            idx_vid = feature_cols.index('Svc_HD_Video')
            idx_chat = feature_cols.index('Svc_Voice_Chat')
            idx_game = feature_cols.index('Svc_URLLC_Gaming')
            
            def model_predict_wrapper(data):
                data_r = data.reshape((data.shape[0], SEQ_LEN, len(feature_cols)))
                preds = core_model.predict(data_r, verbose=0)
                pred_scaled_mat = np.column_stack([p.flatten() for p in preds])
                
                dummy_eff = np.zeros((pred_scaled_mat.shape[0], 1))
                pred_scaled_mat_full = np.hstack((pred_scaled_mat, dummy_eff))
                pred_unscaled_mat = y_scaler.inverse_transform(pred_scaled_mat_full)
                
                p_th = pred_unscaled_mat[:, 1]
                p_lat = pred_unscaled_mat[:, 2]
                p_rel = pred_unscaled_mat[:, 3] if HAS_RELIABILITY else np.full_like(p_th, 0.99)
                
                # 反解出输入数据的业务类型特征用于AHP计算
                X_unscaled = scaler.inverse_transform(data).reshape(data_r.shape)
                s_vid = X_unscaled[:, -1, idx_vid]
                s_chat = X_unscaled[:, -1, idx_chat]
                s_game = X_unscaled[:, -1, idx_game]
                
                u_th = 1.0 / (1.0 + np.exp(-0.01 * (p_th - 150)))
                u_lat = 1.0 / (1.0 + np.exp(0.08 * (p_lat - 30)))
                u_rel = p_rel ** 10
                
                eff = (s_vid * (W_VIDEO[0]*u_th + W_VIDEO[1]*u_lat + W_VIDEO[2]*u_rel) +
                       s_chat * (W_CHAT[0]*u_th + W_CHAT[1]*u_lat + W_CHAT[2]*u_rel) +
                       s_game * (W_GAME[0]*u_th + W_GAME[1]*u_lat + W_GAME[2]*u_rel))
                return np.clip(eff, 0.0, 1.0)

            background = shap.kmeans(X_train_flat, 20) 
            explainer = shap.KernelExplainer(model_predict_wrapper, background)
            shap_values = explainer.shap_values(X_test_flat[:50])
            
            time_feature_names = []
            for step in range(SEQ_LEN):
                time_label = f"t-{SEQ_LEN - 1 - step}" if step < SEQ_LEN - 1 else "t (Current)"
                for col in feature_cols:
                    time_feature_names.append(f"{col} [{time_label}]")
            
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X_test_flat[:50], feature_names=time_feature_names, show=False)
            plt.title("Feature Importance (SHAP) - Ours Model")
            plt.tight_layout()
            plt.savefig('SHAP_Explanation.png', dpi=300)
            plt.close()
            print("[图表] SHAP 可解释性分析图已保存: SHAP_Explanation.png")
        except Exception as e:
            print(f"[警告] SHAP 分析运行时出错: {e}")
            traceback.print_exc()

# ==========================================
# 8. 在线学习管理器 (纯物理底层微调)
# ==========================================
class OnlineLearner:
    def __init__(self, model, scaler, buffer_size=32, batch_size=16, replay_size=1000, log_callback=None):
        self.model = model
        self.scaler = scaler
        self.buffer_size = buffer_size
        self.memory = [] 
        self.replay_pool = deque(maxlen=replay_size) 
        self.batch_size = batch_size 
        self.update_count = 0
        self.log_callback = log_callback
        
        for layer in self.model.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
        
        # [重构点] 剔除 eff_out
        FINETUNE_LOSS_WEIGHTS = {
            'sinr_out': 1.0, 
            'th_out': 1.0, 
            'lat_out': 1.0 
        }
        if 'rel_out' in LOSS_WEIGHTS:
            FINETUNE_LOSS_WEIGHTS['rel_out'] = 1.0
            
        finetune_opt = optimizers.Adam(learning_rate=0.00001, amsgrad=True, clipnorm=1.0) 
        self.model.compile(optimizer=finetune_opt, loss=LOSS_CONFIG, loss_weights=FINETUNE_LOSS_WEIGHTS)

    def log(self, msg):
        print(msg)
        if self.log_callback:
            self.log_callback(msg)

    def add_sample(self, x_seq, real_targets_dict):
        try:
            lat_val = real_targets_dict.get('lat_out', 0)
            th_val = real_targets_dict.get('th_out', 0)
            if abs(lat_val) > 4.0 or abs(th_val) > 4.0:
                self.log(f"   [安全拦截] 检测到极端传感器异常值 (偏差>4σ)。拒绝入库，防止模型权重崩溃！")
                return
        except Exception:
            pass

        self.memory.append((x_seq, real_targets_dict))
        self.replay_pool.append({'data': (x_seq, real_targets_dict), 'weight': 1.0}) 
        self.log(f"   [Buffer] 物理样本已安全捕获。缓冲池: {len(self.memory)}/{self.buffer_size} | 经验池: {len(self.replay_pool)}")
        
        if len(self.memory) >= self.buffer_size:
            self.trigger_update()

    def trigger_update(self):
        self.log("\n   >>>  触发在线自适应更新 (结合优先级抽样) ...")
        try:
            new_data = list(self.memory)
            num_old_samples = min(len(self.replay_pool) - len(new_data), self.batch_size - len(new_data))
            num_old_samples = max(0, num_old_samples)
            
            old_pool = list(self.replay_pool)[:-len(new_data)] 
            if num_old_samples > 0 and len(old_pool) >= num_old_samples:
                weights = [item['weight'] for item in old_pool]
                sampled_items = random.choices(old_pool, weights=weights, k=num_old_samples)
                old_data = [item['data'] for item in sampled_items]
                for item in sampled_items:
                    item['weight'] *= 0.8 
            else:
                old_data = []
                
            batch_data = new_data + old_data
            random.shuffle(batch_data)
            
            batch_x = np.vstack([item[0] for item in batch_data])
            
            y_list = [
                np.array([item[1]['sinr_out'] for item in batch_data]),
                np.array([item[1]['th_out'] for item in batch_data]),
                np.array([item[1]['lat_out'] for item in batch_data])
            ]
            if HAS_RELIABILITY:
                y_list.append(np.array([item[1]['rel_out'] for item in batch_data]))
            
            results = self.model.train_on_batch(batch_x, y_list, return_dict=True)
            self.update_count += 1
            self.memory.clear() 
            
            loss_val = results.get('loss', 0.0)
            self.log(f"   >>>  底层物理规律自适应微调完成 (Step {self.update_count}). 纯物理 Loss: {loss_val:.4f}")

        except Exception:
            self.log("[警告] 在线更新异常")
            traceback.print_exc()
            self.memory.clear()

# ==========================================
# 9. GUI 交互演示
# ==========================================
def interactive_demo_gui():
    root = tk.Tk()
    root.title(f"5G 效能预测系统 - 架构重构纯物理预测版 (时窗 {SEQ_LEN})")
    root.geometry("680x820")
    
    style = ttk.Style()
    style.theme_use('clam')
    
    main_frame = ttk.Frame(root, padding="15")
    main_frame.pack(fill=tk.BOTH, expand=True)

    input_frame = ttk.LabelFrame(main_frame, text=" [第一步] 请输入当前环境参数与业务需求 ", padding="10")
    input_frame.pack(fill=tk.X, pady=5)
    
    input_vars = {}
    default_vals = {'Distance_m': 500.0, 'Network_Load': 0.5, 'Frequency_MHz': 3500.0, 'Tx_Power_dBm': 40.0, 'User_Speed_kmh': 30.0}
    labels_cn = ['1. 基站距离 (m):', '2. 网络负载 (0-1):', '3. 工作频率 (MHz):', '4. 发射功率 (dBm):', '5. 用户移速 (km/h):']
    
    for idx, col in enumerate(base_feature_cols):
        ttk.Label(input_frame, text=labels_cn[idx]).grid(row=idx, column=0, sticky=tk.W, pady=2, padx=5)
        var = tk.StringVar(value=str(default_vals[col]))
        input_vars[col] = var
        ttk.Entry(input_frame, textvariable=var, width=15).grid(row=idx, column=1, pady=2, padx=5)

    ttk.Label(input_frame, text="6. 业务场景类型:").grid(row=5, column=0, sticky=tk.W, pady=2, padx=5)
    svc_var = tk.StringVar(value="HD_Video")
    svc_combo = ttk.Combobox(input_frame, textvariable=svc_var, values=["HD_Video", "Voice_Chat", "URLLC_Gaming"], state='readonly', width=13)
    svc_combo.grid(row=5, column=1, pady=2, padx=5)

    predict_btn = ttk.Button(input_frame, text="执行 AI 预测 (底层物理感知 + 高层 AHP 决策)", command=lambda: perform_prediction())
    predict_btn.grid(row=6, column=0, columnspan=2, pady=10) 

    res_frame = ttk.LabelFrame(main_frame, text=" >>> 预测结果 ", padding="10")
    res_frame.pack(fill=tk.X, pady=5)
    
    res_labels = {}
    res_keys = ['SINR', 'Throughput', 'Latency', 'Effectiveness']
    if HAS_RELIABILITY: res_keys.insert(3, 'Reliability')
    
    for i, key in enumerate(res_keys):
        ttk.Label(res_frame, text=f"{key}:", font=('Arial', 10, 'bold')).grid(row=i, column=0, sticky=tk.W, pady=2)
        res_label = ttk.Label(res_frame, text="等待预测...", foreground="blue")
        res_label.grid(row=i, column=1, sticky=tk.W, padx=10, pady=2)
        res_labels[key] = res_label

    cal_frame = ttk.LabelFrame(main_frame, text=" [第二步] 真实底层物理指标校准 (无需效能得分) ", padding="10")
    cal_frame.pack(fill=tk.X, pady=5)
    
    cal_vars = {}
    cal_keys = [k for k in res_keys if k != 'Effectiveness']
    for i, key in enumerate(cal_keys):
        ttk.Label(cal_frame, text=f"真实 {key}:").grid(row=i//2, column=(i%2)*2, sticky=tk.E, pady=2, padx=5)
        var = tk.StringVar()
        cal_vars[key] = var
        ttk.Entry(cal_frame, textvariable=var, width=12).grid(row=i//2, column=(i%2)*2+1, pady=2, padx=5)

    cal_btn = ttk.Button(cal_frame, text="使用真实物理标签微调核心模型", command=lambda: perform_calibration())
    cal_btn.grid(row=3, column=0, columnspan=4, pady=10)

    log_frame = ttk.LabelFrame(main_frame, text=" 系统日志 (在线半监督学习监控) ", padding="5")
    log_frame.pack(fill=tk.BOTH, expand=True, pady=5)
    
    log_text = scrolledtext.ScrolledText(log_frame, height=8, state='disabled', bg='#f0f0f0')
    log_text.pack(fill=tk.BOTH, expand=True)

    def write_log(msg):
        log_text.config(state='normal')
        log_text.insert(tk.END, msg + "\n")
        log_text.see(tk.END)
        log_text.config(state='disabled')

    learner = OnlineLearner(trained_dl_models['Ours (CNN-GL_LSTM-Attn)'], scaler, buffer_size=3, batch_size=16, replay_size=1000, log_callback=write_log)
    write_log(f"系统初始化成功。时窗队列大小: {SEQ_LEN}。等待首次数据输入...")

    gui_history_buffer = deque(maxlen=SEQ_LEN)
    current_input_seq = None

    def perform_prediction():
        nonlocal current_input_seq
        try:
            raw_vals = {col: float(input_vars[col].get()) for col in base_feature_cols}
            
            eps = 1e-6
            att = raw_vals['Tx_Power_dBm'] / (raw_vals['Distance_m']**2 + eps)
            cap = raw_vals['Frequency_MHz'] * raw_vals['Network_Load']
            dop = raw_vals['User_Speed_kmh'] * raw_vals['Frequency_MHz'] / 1000.0
            
            sel_svc = svc_var.get()
            s_vid = 1.0 if sel_svc == "HD_Video" else 0.0
            s_chat = 1.0 if sel_svc == "Voice_Chat" else 0.0
            s_game = 1.0 if sel_svc == "URLLC_Gaming" else 0.0
            
            eng_row = [
                raw_vals['Distance_m'], raw_vals['Network_Load'], raw_vals['Frequency_MHz'], 
                raw_vals['Tx_Power_dBm'], raw_vals['User_Speed_kmh'], att, cap, dop,
                s_vid, s_chat, s_game 
            ]
            
            scaled_row = scaler.transform([eng_row])[0]
            
            gui_history_buffer.clear()
            for _ in range(SEQ_LEN):
                gui_history_buffer.append(scaled_row)
                    
            X_input_dl = np.array([list(gui_history_buffer)])      
            current_input_seq = X_input_dl 
            
            preds_ours = trained_dl_models['Ours (CNN-GL_LSTM-Attn)'].predict(X_input_dl, verbose=0)
            
            # [重构点] 还原物理指标，并由前端引擎独立进行业务效能结算
            pred_scaled = np.array([p[0][0] for p in preds_ours]).reshape(1, -1)
            dummy_eff = np.array([[0.0]])
            pred_scaled_full = np.hstack((pred_scaled, dummy_eff))
            
            pred_unscaled = y_scaler.inverse_transform(pred_scaled_full)[0]
            
            p_sinr = pred_unscaled[0]
            p_th   = pred_unscaled[1]
            p_lat  = pred_unscaled[2]
            if HAS_RELIABILITY:
                p_rel = pred_unscaled[3]
            else:
                p_rel = 0.99  
            
            # 本地 AHP 引擎实时计算
            u_th = 1.0 / (1.0 + np.exp(-0.01 * (p_th - 150)))
            u_lat = 1.0 / (1.0 + np.exp(0.08 * (p_lat - 30)))
            u_rel = p_rel ** 10
            
            if sel_svc == "HD_Video":
                p_eff = W_VIDEO[0]*u_th + W_VIDEO[1]*u_lat + W_VIDEO[2]*u_rel
            elif sel_svc == "Voice_Chat":
                p_eff = W_CHAT[0]*u_th + W_CHAT[1]*u_lat + W_CHAT[2]*u_rel
            elif sel_svc == "URLLC_Gaming":
                p_eff = W_GAME[0]*u_th + W_GAME[1]*u_lat + W_GAME[2]*u_rel
            else:
                p_eff = 0.0
            
            p_eff = max(min(p_eff, 1.0), 0.0)
            
            res_labels['SINR'].config(text=f"{p_sinr:.2f} dB")
            res_labels['Throughput'].config(text=f"{p_th:.2f} Mbps")
            res_labels['Latency'].config(text=f"{p_lat:.2f} ms")
            res_labels['Effectiveness'].config(text=f"{p_eff:.4f}")
            
            cal_vars['SINR'].set(f"{p_sinr:.2f}")
            cal_vars['Throughput'].set(f"{p_th:.2f}")
            cal_vars['Latency'].set(f"{p_lat:.2f}")
            
            if HAS_RELIABILITY:
                res_labels['Reliability'].config(text=f"{p_rel:.2%}")
                cal_vars['Reliability'].set(f"{p_rel:.4f}")
                
            write_log(f"环境稳态预测完成 ({sel_svc} 模式)，底层模型已成功卸载效能核算任务。")
            
        except ValueError:
            messagebox.showerror("输入错误", "请确保所有环境参数均为合法数字！")
        except Exception as e:
            messagebox.showerror("运行时错误", str(e))

    def perform_calibration():
        if current_input_seq is None:
            messagebox.showwarning("提示", "请先执行预测生成完整时窗结构，再进行校准！")
            return
        try:
            real_targets_raw = [
                float(cal_vars['SINR'].get()),
                float(cal_vars['Throughput'].get()),
                float(cal_vars['Latency'].get())
            ]
            if HAS_RELIABILITY:
                real_targets_raw.append(float(cal_vars['Reliability'].get()))
            
            # [重构点] 末尾补充占位 0.0 用以适配具有 5 个原始维度的 Standard Scaler
            real_targets_raw.append(0.0) 
            
            scaled_targets = y_scaler.transform([real_targets_raw])[0]
            
            real_targets_dict = {
                'sinr_out': scaled_targets[0],
                'th_out': scaled_targets[1],
                'lat_out': scaled_targets[2]
            }
            if HAS_RELIABILITY:
                real_targets_dict['rel_out'] = scaled_targets[3]
                
            write_log("-> 正在编码物理探测数据并送入在线优化器...")
            learner.add_sample(current_input_seq, real_targets_dict)
            
        except ValueError:
            messagebox.showerror("校准错误", "校准框内的数值不合法，请确保是数字！")
        except Exception as e:
            messagebox.showerror("运行时错误", str(e))

    root.mainloop()

if __name__ == "__main__":
    evaluation_pipeline()
    latency_analysis() 
    shap_analysis() 
    print("\n[提示] 双向归一化与消融实验分析完成！")
    print("[提示] 即将启动图形化交互界面...")
    interactive_demo_gui()