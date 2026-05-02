"""
mpi_load_forecasting.py
=======================
Multi-Scale Electricity Load Forecasting — MPI Parallel Version
Authors: Laiba Iftikhar 23i-0099 · Kaiwan Shahid 23i-2513 · Abdullah Sufiyan 23i-0082

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PARALLELISATION DESIGN  (Embarrassingly Parallel / Shared-Nothing)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

The UCI dataset has 370 independent client time-series.
Training a model on client i has nothing to do with client j.

Round-robin assignment: client i goes to rank (i % world_size)

    world_size=1: rank 0 trains ALL clients  (sequential baseline)
    world_size=2: rank 0 trains even clients, rank 1 trains odd clients
    world_size=4: rank 0→0,4,8... rank 1→1,5,9... rank 2→2,6,10... rank 3→3,7,11...

Each rank:
  1. Loads full dataset from disk (no MPI — shared filesystem)
  2. Preprocesses & trains models for its assigned clients only
  3. No gradient sharing / no model sync / no inter-rank comms during training
  4. After training: MPI_Barrier → MPI_Gather → rank 0 reports results

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHAT MODELS ARE TRAINED PER CLIENT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
For EACH assigned client, every rank trains TWO models:
  • Proposed_MultiScale  — your architecture (multi-scale + FFT attention)
  • B1_ETASR_CNN_GRU     — baseline (CNN-GRU per Table I of ETASR 2025)

This gives you:
  T_sequential (baseline) = sum of all per-client times when P=1
  T_proposed   (baseline) = sum of proposed-model times when P=1
  T_sequential (parallel) = wall-clock when P=2 or P=4
  Speedup S(P) = T_sequential(P=1) / T_parallel(P)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HOW TO RUN
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  pip install mpi4py tensorflow numpy pandas scipy scikit-learn matplotlib

  # 1. Sequential baseline — get T(1)
  mpirun -np 1 python mpi_load_forecasting.py

  # 2. Parallel with 2 processes — get T(2)
  mpirun -np 2 python mpi_load_forecasting.py

  # 3. Parallel with 4 processes — get T(4)
  mpirun -np 4 python mpi_load_forecasting.py

Outputs go to:  ./mpi_results/
  scalability_P<N>.json     speedup, efficiency, load balance
  per_client_results_P<N>.csv   per-client RMSE/MAE/R for both models
  model_summary_P<N>.csv    mean metrics across all clients
  speedup_P<N>.png          T(1) vs T(P) bar chart
  error_metrics_P<N>.png    Proposed vs ETASR comparison

NOTE: Run P=1 FIRST to establish T(1). Then P=2 and P=4.
NOTE: Set N_CLIENTS_TO_USE to the SAME value for all runs.
"""

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MPI INIT — must happen before any other import that touches threads
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
from mpi4py import MPI

comm = MPI.COMM_WORLD        # global communicator
rank = comm.Get_rank()       # 0 = master, 1,2,... = workers
size = comm.Get_size()       # total number of MPI processes

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# THREAD ALLOCATION  (OpenMP-equivalent for TensorFlow / CPU)
# Give each MPI rank its fair share of CPU cores.
# This prevents ranks from fighting over all cores simultaneously.
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
import os
import multiprocessing

total_cores      = multiprocessing.cpu_count()
threads_per_rank = max(1, total_cores // size)

os.environ['TF_CPP_MIN_LOG_LEVEL']    = '3'
os.environ['PYTHONHASHSEED']          = str(42 + rank)
os.environ['OMP_NUM_THREADS']         = str(threads_per_rank)  # OpenMP threads
os.environ['TF_NUM_INTRAOP_THREADS']  = str(threads_per_rank)  # TF intra-op
os.environ['TF_NUM_INTEROP_THREADS']  = '1'                    # TF inter-op

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STANDARD IMPORTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
import time
import warnings
import json
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')   # no display needed — safe for headless / MPI
import matplotlib.pyplot as plt

from scipy.signal  import savgol_filter
from scipy.stats   import pearsonr
from sklearn.preprocessing import MinMaxScaler

import tensorflow as tf
from tensorflow.keras import Model, Input, regularizers
from tensorflow.keras.layers import (
    Conv1D, SeparableConv1D, BatchNormalization, Dropout,
    GRU, LSTM, Bidirectional, Dense, Concatenate, Reshape,
    GlobalAveragePooling1D, AveragePooling1D,
    ZeroPadding1D, MaxPooling1D, Layer, Lambda, Add
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Different seed per rank — models don't start from identical weights
tf.keras.utils.set_random_seed(42 + rank)
np.random.seed(42 + rank)


def log(msg):
    """Rank-labelled print for clean multi-process output."""
    print(f'[Rank {rank}/{size}] {msg}', flush=True)


log(f'Started. CPU cores={total_cores}, threads_per_rank={threads_per_rank}')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CONFIGURATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# !! UPDATE: path to LD2011_2014.txt on your machine !!
DATA_PATH = 'LD2011_2014.txt'

OUT_DIR = 'mpi_results'
os.makedirs(OUT_DIR, exist_ok=True)

# Number of clients to train on.
# Use 20 for quick scalability experiments (runs in minutes).
# Use 370 for full experiment (runs in hours).
# MUST be identical for ALL runs (P=1, P=2, P=4) to compare T(1) vs T(P).
N_CLIENTS_TO_USE = 20

CFG = dict(
    data_path        = DATA_PATH,
    n_clients        = 370,           # total columns in dataset (fixed)
    n_clients_use    = N_CLIENTS_TO_USE,
    lookback         = 168,
    horizon          = 24,
    train_frac       = 0.70,
    val_frac         = 0.15,
    epochs           = 100,           # keep low for scalability experiments
    batch_size       = 32,
    lr               = 3e-4,
    patience         = 20,
    noise_std_frac   = 0.01,
    backbone_filters = 64,
    branch_filters   = 32,
    gru_units        = 128,
    dropout          = 0.3,
    l2_reg           = 1e-4,
    savgol_window    = 11,
    savgol_order     = 2,
    out_dir          = OUT_DIR,
)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CLIENT PARTITIONING  (Round-robin)
# client i → rank (i % size)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
total_clients    = N_CLIENTS_TO_USE
assigned_clients = [i for i in range(total_clients) if i % size == rank]

log(f'Assigned {len(assigned_clients)} clients: '
    f'{assigned_clients[:6]}{"..." if len(assigned_clients) > 6 else ""}')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SECTION 1 — DATA LOADING
# Each rank loads the full file independently.
# No MPI during loading — pure local I/O.
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def find_best_window_and_load(cfg):
    """
    Load UCI ElectricityLoadDiagrams file.
    Find the 8760-row (1 year) window where most clients are simultaneously active.
    Returns numpy array shape (8760, 370).
    """
    path = cfg['data_path']
    log(f'Reading {path} ...')
    df = pd.read_csv(path, sep=';', header=None, index_col=0, low_memory=False)
    df.index = pd.to_datetime(df.index, errors='coerce')
    df = df.sort_index()
    df = df.apply(lambda c: c.astype(str).str.replace(',', '.', regex=False))
    df = df.apply(pd.to_numeric, errors='coerce').fillna(0)
    df = df[df.index.notna()]
    df = df.iloc[:, :370]

    TARGET_WINDOW = 8760
    n_rec = min(TARGET_WINDOW, len(df))

    from numpy.lib.stride_tricks import sliding_window_view
    active     = (df.values > 0).sum(axis=1)
    sufficient = (active >= 350).astype(int)
    if len(sufficient) >= n_rec:
        wins       = sliding_window_view(sufficient, n_rec)
        win_score  = wins.sum(axis=1)
        mean_act   = sliding_window_view(active, n_rec).mean(axis=1)
        best_start = int(np.argmax(win_score * 10000 + mean_act))
    else:
        best_start = 0

    df_final = df.iloc[best_start: best_start + n_rec].copy()
    log(f'Window: {df_final.index[0]} → {df_final.index[-1]}  '
        f'shape={df_final.shape}')
    return df_final.values.astype(np.float32)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SECTION 2 — PER-CLIENT PREPROCESSING
# Called once per client in the main training loop.
# Scaler is ALWAYS fitted on training rows only — no data leakage.
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def preprocess_one_client(raw_data, client_col, cfg):
    """
    Preprocess data for ONE client.

    X: shape (N, L, C) — all 370 client histories as model context
    y: shape (N, H)    — next 24h for THIS client only

    Steps (identical to notebook):
      1. IQR cap + Savitzky-Golay smoothing on target column
      2. Sliding windows
      3. Chronological 70/15/15 split BEFORE scaling
      4. MinMaxScaler fitted on TRAINING rows only
      5. Gaussian noise augmentation on training set only

    Returns X_train, y_train, X_val, y_val, X_test, y_test, y_scaler
    """
    T, C   = raw_data.shape
    L, H   = cfg['lookback'], cfg['horizon']
    sw, so = cfg['savgol_window'], cfg['savgol_order']

    # ── Smooth target column only (preprocessing logic unchanged from notebook)
    col = pd.Series(raw_data[:, client_col]).ffill().bfill().values.astype(np.float32)
    q1, q3 = np.percentile(col, 25), np.percentile(col, 75)
    col = np.clip(col, q1 - 1.5*(q3-q1), q3 + 1.5*(q3-q1))
    win = sw if len(col) > sw else max(so+2, 5)
    win = win if win % 2 == 1 else win + 1
    col = savgol_filter(col, window_length=win, polyorder=so)

    # ── Build sliding windows
    N_samples = T - L - H
    X = raw_data[np.arange(N_samples)[:, None] + np.arange(L)]  # (N, L, C)
    y = np.stack([col[i+L: i+L+H] for i in range(N_samples)])   # (N, H)

    # ── Chronological split — NO shuffling
    N = N_samples
    t = int(cfg['train_frac'] * N)
    v = int(cfg['val_frac']   * N)
    X_tr_r, X_v_r, X_te_r = X[:t], X[t:t+v], X[t+v:]
    y_tr_r, y_v_r, y_te_r = y[:t], y[t:t+v], y[t+v:]

    # ── Scale X: fit MinMaxScaler on training rows only
    train_rows = raw_data[:t + L]
    X_tr = np.zeros_like(X_tr_r)
    X_v  = np.zeros_like(X_v_r)
    X_te = np.zeros_like(X_te_r)
    for c in range(C):
        sc = MinMaxScaler()
        sc.fit(train_rows[:, c].reshape(-1, 1))
        X_tr[:, :, c] = sc.transform(X_tr_r[:,:,c].reshape(-1,1)).reshape(t, L)
        X_v [:, :, c] = sc.transform(X_v_r [:,:,c].reshape(-1,1)).reshape(v, L)
        X_te[:, :, c] = sc.transform(X_te_r[:,:,c].reshape(-1,1)).reshape(N-t-v, L)
    X_tr = np.clip(X_tr, 0, 1).astype(np.float32)
    X_v  = np.clip(X_v,  0, 1).astype(np.float32)
    X_te = np.clip(X_te, 0, 1).astype(np.float32)

    # ── Scale y: fit on training portion only
    y_sc = MinMaxScaler()
    y_sc.fit(y_tr_r.reshape(-1, 1))
    y_tr = np.clip(y_sc.transform(y_tr_r.reshape(-1,1)).reshape(t, H),      0,1).astype(np.float32)
    y_v  = np.clip(y_sc.transform(y_v_r .reshape(-1,1)).reshape(v, H),      0,1).astype(np.float32)
    y_te = np.clip(y_sc.transform(y_te_r.reshape(-1,1)).reshape(N-t-v, H),  0,1).astype(np.float32)

    # ── Gaussian noise augmentation (training only)
    ns      = cfg['noise_std_frac'] * float(X_tr.std())
    X_noisy = np.clip(X_tr + np.random.normal(0, ns, X_tr.shape).astype(np.float32), 0, 1)
    X_tr    = np.concatenate([X_tr, X_noisy], axis=0)
    y_tr    = np.concatenate([y_tr, y_tr],    axis=0)

    return X_tr, y_tr, X_v, y_v, X_te, y_te, y_sc


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SECTION 3 — MODEL ARCHITECTURES
# Identical to notebook — architecture unchanged.
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def count_params(model):
    return int(np.sum([np.prod(v.shape) for v in model.trainable_weights]))


class DynamicScaleFusion(Layer):
    """FFT-gated soft attention over three branch outputs. Unchanged from notebook."""
    def __init__(self, units=128, **kwargs):
        super().__init__(**kwargs)
        self.units        = units
        self.W_query      = Dense(units, activation='tanh', name='dsf_query')
        self.W_score      = Dense(1,                        name='dsf_score')
        self.energy_scale = Dense(3, activation='sigmoid',  name='dsf_egate')

    def call(self, inputs, training=False):
        branch_list, raw_input = inputs
        sig      = tf.reduce_mean(raw_input, axis=-1)
        fft_mag  = tf.abs(tf.signal.rfft(sig))
        total_e  = tf.reduce_sum(fft_mag, axis=-1, keepdims=True) + 1e-8
        daily_e     = tf.reduce_sum(fft_mag[:, 6:9], axis=-1, keepdims=True) / total_e
        weekly_e    = tf.reduce_sum(fft_mag[:, 0:2], axis=-1, keepdims=True) / total_e
        subweekly_e = tf.reduce_sum(fft_mag[:, 2:6], axis=-1, keepdims=True) / total_e
        energy_vec  = tf.concat([daily_e, weekly_e, subweekly_e], axis=-1)
        gate    = self.energy_scale(energy_vec)
        stacked = tf.stack(branch_list, axis=1)
        query   = self.W_query(stacked)
        scores  = tf.squeeze(self.W_score(query), axis=-1)
        scores  = scores * gate
        weights = tf.nn.softmax(scores, axis=-1)
        fused   = tf.reduce_sum(stacked * tf.expand_dims(weights, -1), axis=1)
        return fused, weights

    def get_config(self):
        c = super().get_config(); c['units'] = self.units; return c


def ds_block(x, filters, kernel_size, dilation_rate=1, prefix='ds'):
    """Causal depthwise-separable conv block. Unchanged from notebook."""
    pad = (kernel_size - 1) * dilation_rate
    x = ZeroPadding1D((pad, 0), name=f'{prefix}_pad')(x)
    x = SeparableConv1D(filters, kernel_size, padding='valid',
                        dilation_rate=dilation_rate, activation='relu',
                        name=f'{prefix}_sep')(x)
    x = SeparableConv1D(filters, 1, padding='valid', activation='relu',
                        name=f'{prefix}_proj')(x)
    return x


def build_proposed_model(cfg, client_col):
    """
    Proposed multi-scale model.
    Input:  (batch, L, C=370) — all client histories as context
    Output: (batch, H=24)     — next 24h for THIS client only

    Architecture identical to notebook.
    Single-client output is used here (not Dense(H*C)) because in the
    MPI design each rank trains ONE model PER client — a client-specific
    model is cleaner and uses less memory per rank.
    """
    L, C, H = cfg['lookback'], cfg['n_clients'], cfg['horizon']
    bf, br  = cfg['backbone_filters'], cfg['branch_filters']
    gu, dr  = cfg['gru_units'], cfg['dropout']
    l2      = regularizers.l2(cfg['l2_reg'])

    inp = Input(shape=(L, C), name='input')

    # Shared backbone — 3 × (CausalConv1D + BN)
    x = Conv1D(bf, 3, padding='causal', activation='relu', kernel_regularizer=l2, name='bb_conv1')(inp)
    x = BatchNormalization(name='bb_bn1')(x)
    x = Conv1D(bf, 3, padding='causal', activation='relu', kernel_regularizer=l2, name='bb_conv2')(x)
    x = BatchNormalization(name='bb_bn2')(x)
    x = Conv1D(bf, 3, padding='causal', activation='relu', kernel_regularizer=l2, name='bb_conv3')(x)
    x = BatchNormalization(name='bb_bn3')(x)
    x = Dropout(dr, name='bb_drop')(x)

    # Daily branch  RF=24h
    d = ds_block(x, br, 24, 1,  'daily')
    d = GlobalAveragePooling1D(name='daily_gap')(d)
    d = Dense(128, activation='relu', name='daily_dense')(d)

    # Weekly branch RF=145h
    w = ds_block(x, br, 7,  24, 'weekly')
    w = GlobalAveragePooling1D(name='weekly_gap')(w)
    w = Dense(128, activation='relu', name='weekly_dense')(w)

    # Seasonal branch RF=73h + GRU
    s = ds_block(x, br, 7,  12, 'seasonal')
    s = AveragePooling1D(4, name='seasonal_pool')(s)
    s = GRU(128, return_sequences=False, name='seasonal_gru')(s)
    s = Dense(128, activation='relu', name='seasonal_dense')(s)

    # FFT-gated scale fusion
    sfa           = DynamicScaleFusion(units=128, name='scale_fusion')
    fused, attn_w = sfa([[d, w, s], inp])

    # Compact GRU
    g = GRU(gu, return_sequences=False, name='compact_gru')(x)
    g = Dropout(dr, name='gru_drop')(g)

    # Head — single client output
    h = Concatenate(name='merge')([fused, g])
    h = Dense(256, activation='relu', kernel_regularizer=l2, name='head1')(h)
    h = Dropout(dr,     name='head_drop1')(h)
    h = Dense(128, activation='relu', kernel_regularizer=l2, name='head2')(h)
    h = Dropout(dr*0.5, name='head_drop2')(h)
    raw_out = Dense(H, name='output_raw')(h)

    # Residual skip for this specific client
    last_h = Lambda(lambda z: z[:, -H:, client_col], name='target_skip')(inp)
    out    = Add(name='residual_out')([raw_out, last_h])

    return Model(inp, out, name='Proposed_MultiScale')


def build_etasr_cnn_gru(cfg, client_col):
    """
    ETASR baseline. Architecture from Table I of Zairi & Freihat 2025.
    kernel=5, dropout=0.2, residual skip added for training stability
    (same treatment as proposed model — fair comparison).
    """
    L, C, H = cfg['lookback'], cfg['n_clients'], cfg['horizon']

    inp = Input(shape=(L, C), name='b1_input')
    x = Conv1D(32, 5, activation='relu', padding='same')(inp)
    x = MaxPooling1D(2)(x)
    x = Conv1D(32, 5, activation='relu', padding='same')(x)
    x = MaxPooling1D(2)(x)
    x = Dropout(0.2)(x)
    x = GRU(400, return_sequences=True)(x)
    x = GRU(400, return_sequences=False)(x)
    x = Dropout(0.2)(x)
    raw_out = Dense(H)(x)
    last_h  = Lambda(lambda z: z[:, -H:, client_col], name='b1_skip')(inp)
    out     = Add(name='b1_residual')([raw_out, last_h])

    return Model(inp, out, name='B1_ETASR_CNN_GRU')


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SECTION 4 — METRICS
# Identical to notebook.
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def compute_metrics(y_true_sc, y_pred_sc, scaler):
    """Inverse-transform then compute Pearson R, RMSE, NRMSE, MAE, MAPE."""
    N, H = y_true_sc.shape
    yt = scaler.inverse_transform(y_true_sc.reshape(-1,1)).reshape(N,H).flatten()
    yp = scaler.inverse_transform(y_pred_sc.reshape(-1,1)).reshape(N,H).flatten()
    r, _  = pearsonr(yt, yp)
    rmse  = float(np.sqrt(np.mean((yt-yp)**2)))
    nrmse = float(rmse / (np.mean(yt) + 1e-8))
    mae   = float(np.mean(np.abs(yt-yp)))
    mask  = np.abs(yt) > 0.01 * np.max(np.abs(yt))
    mape  = float(np.mean(np.abs((yt[mask]-yp[mask])/yt[mask]))*100) if mask.sum()>0 else float('nan')
    return dict(Pearson_R=round(r,4), RMSE=round(rmse,4),
                NRMSE=round(nrmse,4), MAE=round(mae,4), MAPE=round(mape,2))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SECTION 5 — TRAIN ONE MODEL ON ONE CLIENT
# Pure local computation — zero MPI calls inside.
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def train_one_model(model, model_name, client_col,
                    X_tr, y_tr, X_v, y_v, cfg):
    """
    Train a single model on a single client's preprocessed data.
    Returns (model, history, elapsed_seconds).
    No MPI calls. No gradient sharing. Pure local training.
    """
    model.compile(optimizer=Adam(cfg['lr']), loss='mse')
    cbs = [
        EarlyStopping(monitor='val_loss', patience=cfg['patience'],
                      restore_best_weights=True, verbose=0),
        ReduceLROnPlateau(monitor='val_loss', patience=cfg['patience']//2,
                          factor=0.5, min_lr=1e-6, verbose=0),
    ]
    t0   = time.time()
    hist = model.fit(
        X_tr, y_tr,
        validation_data=(X_v, y_v),
        epochs=cfg['epochs'],
        batch_size=cfg['batch_size'],
        callbacks=cbs,
        verbose=0,
    )
    elapsed  = round(time.time() - t0, 2)
    best_val = round(min(hist.history['val_loss']), 6)
    log(f'  {model_name} | client={client_col} | {elapsed}s | val={best_val}')
    return model, hist.history, elapsed


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MAIN — wrapped in if __name__ == '__main__' as required
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == '__main__':

    # ── Sync all ranks before starting the main clock ─────────────────────────
    # MPI_Barrier ensures wall_start is the same moment across all ranks.
    comm.Barrier()
    wall_start = MPI.Wtime()   # high-res MPI timer (more accurate than time.time)

    # ── Load dataset — each rank reads independently, no MPI ──────────────────
    raw_data = find_best_window_and_load(CFG)

    # ── Per-rank storage ──────────────────────────────────────────────────────
    # local_metrics: one dict per (client, model) trained on THIS rank
    # local_times:   cumulative training seconds per model on THIS rank
    local_metrics = []
    local_times   = {
        'Proposed_MultiScale': 0.0,
        'B1_ETASR_CNN_GRU'   : 0.0,
    }

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # MAIN PARALLEL TRAINING LOOP
    # Each rank loops over ONLY its assigned clients.
    # ❌ NO gradient sharing
    # ❌ NO model synchronisation
    # ❌ NO inter-rank communication during training
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    for client_col in assigned_clients:
        log(f'=== Client {client_col} ({assigned_clients.index(client_col)+1}'
            f'/{len(assigned_clients)}) ===')

        # Preprocess this client's data
        X_tr, y_tr, X_v, y_v, X_te, y_te, y_sc = preprocess_one_client(
            raw_data, client_col, CFG)

        # ── Train Proposed model ──────────────────────────────────────────────
        proposed = build_proposed_model(CFG, client_col)
        proposed, _, t_p = train_one_model(
            proposed, 'Proposed_MultiScale', client_col,
            X_tr, y_tr, X_v, y_v, CFG)

        pred_p = proposed.predict(X_te, verbose=0)
        mets_p = compute_metrics(y_te, pred_p, y_sc)
        mets_p.update({'client': client_col,
                       'model':  'Proposed_MultiScale',
                       'train_s': t_p,
                       'rank':    rank,
                       'params':  count_params(proposed)})
        local_metrics.append(mets_p)
        local_times['Proposed_MultiScale'] += t_p

        # Free GPU/CPU memory before next model
        del proposed
        tf.keras.backend.clear_session()

        # ── Train ETASR baseline ──────────────────────────────────────────────
        etasr = build_etasr_cnn_gru(CFG, client_col)
        etasr, _, t_e = train_one_model(
            etasr, 'B1_ETASR_CNN_GRU', client_col,
            X_tr, y_tr, X_v, y_v, CFG)

        pred_e = etasr.predict(X_te, verbose=0)
        mets_e = compute_metrics(y_te, pred_e, y_sc)
        mets_e.update({'client': client_col,
                       'model':  'B1_ETASR_CNN_GRU',
                       'train_s': t_e,
                       'rank':    rank,
                       'params':  count_params(etasr)})
        local_metrics.append(mets_e)
        local_times['B1_ETASR_CNN_GRU'] += t_e

        del etasr
        tf.keras.backend.clear_session()

    # ── Record this rank's total wall time ────────────────────────────────────
    local_wall = MPI.Wtime() - wall_start
    log(f'All clients done. Wall time={local_wall:.1f}s  '
        f'Proposed={local_times["Proposed_MultiScale"]:.1f}s  '
        f'ETASR={local_times["B1_ETASR_CNN_GRU"]:.1f}s')

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # MPI COMMUNICATION  —  only here, after all training is done
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # MPI_Barrier: wait until ALL ranks have finished training
    comm.Barrier()

    # MPI_Gather: send per-client metrics, per-model times, wall times to rank 0
    all_metrics_g = comm.gather(local_metrics, root=0)   # list[list[dict]]
    all_times_g   = comm.gather(local_times,   root=0)   # list[dict]
    all_walls_g   = comm.gather(local_wall,    root=0)   # list[float]

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # RANK 0 — AGGREGATION, SPEEDUP CALCULATION, PLOTS
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    if rank == 0:
        print('\n' + '='*65)
        print(f'AGGREGATING RESULTS  P={size}  clients={total_clients}')
        print('='*65)

        # Flatten gathered metrics
        all_flat = [m for rl in all_metrics_g for m in rl]
        df = pd.DataFrame(all_flat)
        df.to_csv(os.path.join(OUT_DIR, f'per_client_results_P{size}.csv'),
                  index=False)

        # ── Summary table per model ───────────────────────────────────────────
        summary_rows = []
        for model_name in ['Proposed_MultiScale', 'B1_ETASR_CNN_GRU']:
            sub = df[df['model'] == model_name]
            if len(sub) == 0:
                continue
            t_total = sub['train_s'].sum()
            row = {
                'Model'          : model_name,
                'Clients'        : len(sub),
                'Mean_Pearson_R' : round(sub['Pearson_R'].mean(), 4),
                'Mean_RMSE'      : round(sub['RMSE'].mean(), 4),
                'Mean_MAE'       : round(sub['MAE'].mean(), 4),
                'Mean_MAPE'      : round(sub['MAPE'].mean(), 2),
                'Total_Train_s'  : round(t_total, 1),
                'Params'         : sub['params'].iloc[0],
            }
            summary_rows.append(row)
            print(f'\n{model_name}:')
            for k, v in row.items():
                print(f'  {k:<20}: {v}')

        if summary_rows:
            pd.DataFrame(summary_rows).to_csv(
                os.path.join(OUT_DIR, f'model_summary_P{size}.csv'), index=False)

        # ── Scalability metrics ───────────────────────────────────────────────
        #
        # T(1) = sum of all per-client training times across all ranks.
        #        This is what the total time WOULD be if running sequentially.
        #        For the sequential baseline run (P=1), this equals T_wall exactly.
        #        For parallel runs, T(1) > T_wall because ranks trained in parallel.
        #
        # T(P) = wall-clock time of the SLOWEST rank.
        #        This is the actual elapsed time of the parallel run.
        #
        # Speedup  S(P) = T(1) / T(P)
        # Efficiency E(P) = S(P) / P   (ideal = 1.0)
        #
        T1_proposed = sum(t['Proposed_MultiScale'] for t in all_times_g)
        T1_etasr    = sum(t['B1_ETASR_CNN_GRU']    for t in all_times_g)
        T1_total    = T1_proposed + T1_etasr

        Tp = max(all_walls_g)    # wall-clock = slowest rank

        S_total    = round(T1_total    / Tp, 3) if Tp > 0 else 1.0
        S_proposed = round(T1_proposed / Tp, 3) if Tp > 0 else 1.0
        S_etasr    = round(T1_etasr    / Tp, 3) if Tp > 0 else 1.0
        E_total    = round(S_total / size, 3)

        imbalance = round(
            float(np.std(all_walls_g) / np.mean(all_walls_g)) * 100, 2
        ) if len(all_walls_g) > 1 else 0.0

        comm_overhead_s   = max(0.0, Tp - T1_total / size)
        comm_overhead_pct = round(comm_overhead_s / Tp * 100, 2) if Tp > 0 else 0.0

        scalability = {
            'n_ranks'                        : size,
            'n_clients'                      : total_clients,
            # Sequential time (what P=1 would show)
            'T1_proposed_s'                  : round(T1_proposed, 2),
            'T1_etasr_s'                     : round(T1_etasr, 2),
            'T1_total_s'                     : round(T1_total, 2),
            # Parallel wall time
            'Tp_wall_s'                      : round(Tp, 2),
            # Speedup
            'speedup_S_total'                : S_total,
            'speedup_S_proposed_only'        : S_proposed,
            'speedup_S_etasr_only'           : S_etasr,
            # Efficiency
            'efficiency_E'                   : E_total,
            # Load balance
            'load_imbalance_pct'             : imbalance,
            'per_rank_wall_times_s'          : [round(t,2) for t in all_walls_g],
            # Communication overhead (MPI_Gather + MPI_Barrier after training)
            'comm_overhead_s'                : round(comm_overhead_s, 2),
            'comm_overhead_pct'              : comm_overhead_pct,
        }

        print('\n' + '='*65)
        print('SCALABILITY METRICS')
        print('='*65)
        print(f'  Processes P              : {size}')
        print(f'  Total clients            : {total_clients}')
        print()
        print(f'  T(1) sequential — Proposed: {T1_proposed:.1f}s')
        print(f'  T(1) sequential — ETASR   : {T1_etasr:.1f}s')
        print(f'  T(1) sequential — TOTAL   : {T1_total:.1f}s')
        print()
        print(f'  T({size}) parallel wall      : {Tp:.1f}s  (slowest rank)')
        print()
        print(f'  Speedup  S({size}) total     : {S_total}')
        print(f'  Speedup  S({size}) proposed  : {S_proposed}  (proposed model only)')
        print(f'  Speedup  S({size}) ETASR     : {S_etasr}  (baseline only)')
        print(f'  Efficiency E({size})          : {E_total}  (ideal=1.0)')
        print()
        print(f'  Load imbalance           : {imbalance}%  (ideal=0%)')
        print(f'  Comm overhead            : {comm_overhead_pct}%')
        print(f'  Per-rank wall times      : {[round(t,1) for t in all_walls_g]}s')

        # Amdahl serial fraction estimate
        if size > 1 and S_total > 0:
            f_est = max(0.0, min(1.0, (1.0/S_total - 1.0/size) / (1.0 - 1.0/size)))
            print(f'\n  Amdahl serial fraction f ≈ {f_est:.4f}')
            if f_est > 0:
                print(f'  Theoretical max speedup  = {1.0/f_est:.1f}x  (as P→∞)')

        with open(os.path.join(OUT_DIR, f'scalability_P{size}.json'), 'w') as fh:
            json.dump(scalability, fh, indent=2)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # PLOTS
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        out = OUT_DIR

        # ── Plot 1: Sequential vs Parallel — total time ────────────────────────
        fig, ax = plt.subplots(figsize=(8, 5))
        labels_bars = [
            'Proposed\nSeq T(1)',
            f'Proposed\nPar T({size})',
            'ETASR\nSeq T(1)',
            f'ETASR\nPar T({size})',
        ]
        vals   = [T1_proposed, T1_proposed/S_proposed if S_proposed>0 else Tp,
                  T1_etasr,    T1_etasr   /S_etasr    if S_etasr   >0 else Tp]
        colors = ['#e76f51','#f4a261','#457b9d','#a8dadc']
        bars   = ax.bar(labels_bars, vals, color=colors, alpha=0.85, width=0.5)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2,
                    bar.get_height() + max(vals)*0.01,
                    f'{val:.1f}s', ha='center', fontsize=10, fontweight='bold')
        ax.set_ylabel('Training time (seconds)')
        ax.set_title(f'Sequential vs Parallel Training Time\n'
                     f'P={size} processes | {total_clients} clients | '
                     f'Speedup S({size})={S_total}  Efficiency={E_total}')
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out, f'speedup_P{size}.png'), dpi=150)
        plt.close()

        # ── Plot 2: Per-rank wall time (load balance) ──────────────────────────
        fig, ax = plt.subplots(figsize=(max(5, size+2), 4))
        ax.bar([f'Rank {r}' for r in range(size)],
               all_walls_g, color='steelblue', alpha=0.85)
        ax.axhline(np.mean(all_walls_g), color='red', linestyle='--',
                   label=f'Mean={np.mean(all_walls_g):.1f}s')
        ax.set_ylabel('Wall time (s)')
        ax.set_title(f'Per-Rank Wall Time (P={size}) — load imbalance={imbalance}%')
        ax.legend(); ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out, f'load_balance_P{size}.png'), dpi=150)
        plt.close()

        # ── Plot 3: Error metrics (Proposed vs ETASR) ─────────────────────────
        if summary_rows:
            sumdf = pd.DataFrame(summary_rows).set_index('Model')
            fig, axes = plt.subplots(1, 3, figsize=(14, 4))

            # RMSE
            ax = axes[0]
            b  = ax.bar(sumdf.index, sumdf['Mean_RMSE'],
                        color=['#e76f51','#457b9d'], alpha=0.85)
            ax.bar_label(b, fmt='%.3f')
            ax.set_title('Mean RMSE (lower is better)')
            ax.set_xticklabels(sumdf.index, rotation=10, ha='right')
            ax.grid(axis='y', alpha=0.3)

            # MAE
            ax = axes[1]
            b  = ax.bar(sumdf.index, sumdf['Mean_MAE'],
                        color=['#e76f51','#457b9d'], alpha=0.85)
            ax.bar_label(b, fmt='%.3f')
            ax.set_title('Mean MAE (lower is better)')
            ax.set_xticklabels(sumdf.index, rotation=10, ha='right')
            ax.grid(axis='y', alpha=0.3)

            # Pearson R
            ax = axes[2]
            b  = ax.bar(sumdf.index, sumdf['Mean_Pearson_R'],
                        color=['#e76f51','#457b9d'], alpha=0.85)
            ax.bar_label(b, fmt='%.3f')
            ax.set_ylim(-0.1, 1.1)
            ax.set_title('Mean Pearson R (higher is better)')
            ax.set_xticklabels(sumdf.index, rotation=10, ha='right')
            ax.grid(axis='y', alpha=0.3)

            plt.suptitle(f'Model Accuracy — {total_clients} clients, P={size}',
                         fontsize=11)
            plt.tight_layout()
            plt.savefig(os.path.join(out, f'error_metrics_P{size}.png'), dpi=150)
            plt.close()

        # ── Plot 4: Per-client RMSE distribution ──────────────────────────────
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        for ax, mn, col in zip(axes,
                                ['Proposed_MultiScale', 'B1_ETASR_CNN_GRU'],
                                ['#e76f51', '#457b9d']):
            sub = df[df['model'] == mn]['RMSE'].dropna()
            if len(sub) == 0: continue
            ax.hist(sub, bins=min(15, len(sub)), color=col, alpha=0.8, edgecolor='white')
            ax.axvline(sub.mean(), color='black', linestyle='--',
                       label=f'mean={sub.mean():.3f}')
            ax.set_xlabel('RMSE'); ax.set_ylabel('Count')
            ax.set_title(f'{mn}\nPer-Client RMSE (P={size})')
            ax.legend(); ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out, f'per_client_rmse_P{size}.png'), dpi=150)
        plt.close()

        # ── List outputs ───────────────────────────────────────────────────────
        print(f'\nOutputs saved to: {out}/')
        for fn in sorted(os.listdir(out)):
            fp = os.path.join(out, fn)
            print(f'  {fn}  ({os.path.getsize(fp)/1024:.1f} KB)')
        print('\n=== DONE ===')

    # Final barrier — all ranks exit cleanly together
    comm.Barrier()
