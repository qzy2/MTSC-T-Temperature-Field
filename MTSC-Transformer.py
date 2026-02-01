import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import onnxruntime as ort
import scipy.special

# Set random seed for reproducibility
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# --- Configuration ---
DATASET_PATH = 'one-hot_dataset.csv'
TEMP_INPUT_PATH = 'TempInput.csv'
BEST_MODEL_PATH = 'best_transformer_model_test.pth'
ONNX_MODEL_PATH = 'transformer_model_test.onnx'
PROBABILITIES_OUTPUT_PATH = 'Transformer_predictions.csv'
TRAINING_HISTORY_PATH = 'training_history.csv'
TRAIN = 1

NUM_CLASSES = 31
LABEL_SMOOTHING_ALPHA = 0.1

# Transformer Hyperparameters
D_MODEL = 512
NHEAD = 8
NUM_ENCODER_LAYERS = 8
DIM_FEEDFORWARD = 1024
DROPOUT = 0.3

# Training Configuration
BATCH_SIZE = 256
EPOCHS = 500
LEARNING_RATE = 1e-4
EARLY_STOP_PATIENCE = 50

# Data Split Ratios
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# Multi-scale Training Configuration
USE_MULTISCALE = True  # Set to True to enable multi-scale training
MULTISCALE_INTERVALS = [1, 2, 4, 8, 10, 50]  # List of time intervals to use
BALANCE_SCALES = False  # Whether to balance sample counts across scales
ADD_INTERVAL_FEATURE = False  # Whether to add time interval as an extra feature (optional)

# Time Modeling Upgrade Switches
ADD_DELTA_TIME = False          # Whether to add Δt feature (calculated based on raw time column, first element 0)
USE_TIME_AWARE_PE = True       # Whether to use continuous position encoding based on real-time timestamps

# Dynamic Learning Rate Configuration
USE_LR_SCHEDULER = True
# Options: 'cosine' (annealing per epoch), 'plateau' (reduce on validation loss plateau), 'none'
LR_SCHEDULER_TYPE = 'plateau'
# CosineAnnealingLR parameters
SCHEDULER_ETA_MIN = 1e-6
# ReduceLROnPlateau parameters
PLATEAU_FACTOR = 0.5
PLATEAU_PATIENCE = 10
MIN_LR = 1e-6

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

SEQ_LEN = 3
TARGET_TIME_INTERVAL = 4

# --- Data Loading & Preprocessing ---
print("\n" + "="*70)
print("✓ Normalization Strategy: Z-Score (mean/std) on all features; if Δt enabled, Δt is also Z-Scored")
print("="*70)
print("Loading data...")
df = pd.read_csv(DATASET_PATH, skiprows=1, header=None)

TIME_COL_IDX = 0
LABEL_COL_IDX = df.shape[1] - 1

# Calculate sampling step
sample_times = df.iloc[:5, TIME_COL_IDX].astype(float).values
if len(sample_times) > 1:
    raw_interval = sample_times[1] - sample_times[0]
    sample_step = max(1, int(round(TARGET_TIME_INTERVAL / raw_interval)))
else:
    sample_step = 4
print(f"Sequence step: {sample_step}")

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values
NUM_FEATURES = X.shape[1]
print(f"Features: {NUM_FEATURES}, Samples: {len(y)}")

# Validate label range
valid_indices = (y >= 1) & (y <= NUM_CLASSES)
X = X[valid_indices]
y = y[valid_indices]

# --- Construct Time Series Samples ---
def create_sequences_grouped_with_metadata(features_with_time_and_label, seq_len):
    """
    Create sequence metadata (variable intervals)
    Returns: start index, label, and group sequence length for each sample
    """
    time_idx = 0
    label_idx = features_with_time_and_label.shape[1] - 1
    
    sequence_metadata = []  # Store (group_data, start_idx, label)
    
    cols = list(range(features_with_time_and_label.shape[1]))
    tmp_df = pd.DataFrame(features_with_time_and_label, columns=cols)
    
    for label_val, g in tmp_df.groupby(label_idx, sort=False):
        g_sorted = g.sort_values(by=time_idx)
        g_values = g_sorted.values
        feats = g_values[:, :-1]  # Remove label column
        
        # Record all possible start positions for this group
        for start in range(len(feats)):
            sequence_metadata.append({
                'features': feats,  # Data for the whole group
                'start_idx': start,
                'label': int(label_val) - 1,
                'max_len': len(feats)
            })
    
    return sequence_metadata


class MultiScaleSequenceDataset(Dataset):
    """
    Dataset supporting multi-scale training
    Randomly selects a time interval each time a sample is retrieved
    """
    def __init__(self, sequence_metadata, seq_len, intervals, scale_mean_std=None):
        self.sequence_metadata = sequence_metadata
        self.seq_len = seq_len
        self.intervals = intervals
        self.scale_mean_std = scale_mean_std
        
        # Pre-filter available sample indices per interval
        self.valid_samples_per_interval = {}
        for interval in intervals:
            min_len = (seq_len - 1) * interval + 1
            valid_indices = [
                i for i, meta in enumerate(sequence_metadata)
                if meta['max_len'] - meta['start_idx'] >= min_len
            ]
            self.valid_samples_per_interval[interval] = valid_indices
        
        # Use union of all intervals as valid samples
        all_valid = set()
        for indices in self.valid_samples_per_interval.values():
            all_valid.update(indices)
        self.valid_indices = sorted(list(all_valid))
        
    def __len__(self):
        return len(self.valid_indices)
    
    def __getitem__(self, idx):
        actual_idx = self.valid_indices[idx]
        meta = self.sequence_metadata[actual_idx]
        
        # Randomly select an available time interval
        available_intervals = [
            interval for interval in self.intervals
            if actual_idx in self.valid_samples_per_interval[interval]
        ]
        interval = np.random.choice(available_intervals)
        
        # Construct sequence (Causal alignment + Left padding, aligned with inference window)
        feats = meta['features']  # shape: (max_len, F)
        max_len = meta['max_len']
        # Randomly select current time point as window end in [0, max_len-1]
        end_idx = np.random.randint(0, max_len)
        # Sample backwards with interval, pad with index 0 (repeat first sample) if insufficient
        back_indices = [max(0, end_idx - k * interval) for k in range(self.seq_len)]
        back_indices.reverse()  # Time order: Old to New
        sequence = feats[back_indices, :]
        raw_time = sequence[:, 0].copy()

        # Append Δt feature (Calculated from raw time, first element 0)
        if ADD_DELTA_TIME:
            dt = np.zeros((self.seq_len, 1), dtype=sequence.dtype)
            if self.seq_len > 1:
                dt[1:, 0] = np.diff(raw_time)
            sequence = np.concatenate([sequence, dt], axis=1)

        # Normalization: Z-Score on all features (including Δt if appended)
        if self.scale_mean_std is not None:
            train_mean, train_std = self.scale_mean_std
            train_mean = np.asarray(train_mean)
            train_std = np.asarray(train_std)
            std = train_std.copy()
            std[std == 0] = 1.0
            sequence = (sequence - train_mean) / std
        
        return torch.tensor(sequence, dtype=torch.float32), torch.tensor(meta['label'], dtype=torch.long)


# (Fallback) Single-scale sequence construction and dataset wrapper for USE_MULTISCALE=False
def create_sequences_grouped(features_with_time_and_label, seq_len, step):
    """
    Construct equal-interval sequence samples based on fixed step size.
    Note: Time interval comes from raw data time column (col 1), no resampling.
    Returns X_seq: (num_samples, seq_len, num_features), y_seq: (num_samples,)
    """
    time_idx = 0
    label_idx = features_with_time_and_label.shape[1] - 1
    cols = list(range(features_with_time_and_label.shape[1]))
    tmp_df = pd.DataFrame(features_with_time_and_label, columns=cols)

    X_list = []
    y_list = []
    for label_val, g in tmp_df.groupby(label_idx, sort=False):
        g_sorted = g.sort_values(by=time_idx)
        g_values = g_sorted.values
        feats = g_values[:, :-1]
        max_start = len(feats) - (seq_len - 1) * step
        for start in range(0, max_start):
            indices = [start + k * step for k in range(seq_len)]
            X_list.append(feats[indices, :])
            y_list.append(int(label_val) - 1)

    if len(X_list) == 0:
        return np.empty((0, seq_len, features_with_time_and_label.shape[1]-1)), np.empty((0,), dtype=int)

    return np.array(X_list, dtype=float), np.array(y_list, dtype=int)


class SequenceDataset(Dataset):
    """Simple tensor wrapper dataset for single-scale training"""
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# Construct sequence metadata
Xy_full = np.concatenate([X, y.reshape(-1, 1)], axis=1)

if USE_MULTISCALE:
    print("\n" + "="*70)
    print("Using dynamic multi-scale training mode")
    print("="*70)
    
    # Create sequence metadata (variable intervals)
    sequence_metadata = create_sequences_grouped_with_metadata(Xy_full, SEQ_LEN)
    print(f"Total sequence metadata: {len(sequence_metadata)}")
    
    # Split Train/Val/Test (at metadata level)
    labels_for_split = np.array([meta['label'] for meta in sequence_metadata])
    
    meta_train_val, meta_test, y_train_val, y_test = train_test_split(
        sequence_metadata, labels_for_split, 
        test_size=TEST_RATIO, stratify=labels_for_split, random_state=42
    )
    
    relative_val_ratio = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    meta_train, meta_val, y_train, y_val = train_test_split(
        meta_train_val, y_train_val, 
        test_size=relative_val_ratio, random_state=42, stratify=y_train_val
    )
    
    print(f"\nDataset Split:")
    print(f"  Train metadata: {len(meta_train)}")
    print(f"  Val metadata: {len(meta_val)}")
    print(f"  Test metadata: {len(meta_test)}")
    print(f"  Multi-scale intervals: {MULTISCALE_INTERVALS}")
    print(f"  Randomly selecting sample interval per epoch")
    print(f"  Training window construction: Causal alignment + Left padding (matching inference)")
    
    # Calculate normalization params (from train set), covering all features; include Δt if enabled
    temp_samples_ext = []
    sample_metas = meta_train[:min(400, len(meta_train))]
    for meta in sample_metas:
        # Try to cover multiple intervals
        selected = False
        for interval in MULTISCALE_INTERVALS:
            min_len = (SEQ_LEN - 1) * interval + 1
            if meta['max_len'] - meta['start_idx'] >= min_len:
                start = meta['start_idx']
                indices = [start + k * interval for k in range(SEQ_LEN)]
                seq = meta['features'][indices, :]
                if ADD_DELTA_TIME:
                    raw_time_s = seq[:, 0].copy()
                    dt = np.zeros((SEQ_LEN, 1), dtype=seq.dtype)
                    if SEQ_LEN > 1:
                        dt[1:, 0] = np.diff(raw_time_s)
                    seq = np.concatenate([seq, dt], axis=1)
                temp_samples_ext.append(seq)
                selected = True
                break
        if not selected:
            # Fallback: try interval 1
            start = meta['start_idx']
            if meta['max_len'] - start >= SEQ_LEN:
                indices = [start + k for k in range(SEQ_LEN)]
                seq = meta['features'][indices, :]
                if ADD_DELTA_TIME:
                    raw_time_s = seq[:, 0].copy()
                    dt = np.zeros((SEQ_LEN, 1), dtype=seq.dtype)
                    if SEQ_LEN > 1:
                        dt[1:, 0] = np.diff(raw_time_s)
                        
                    seq = np.concatenate([seq, dt], axis=1)
                temp_samples_ext.append(seq)
    
    if len(temp_samples_ext) > 0:
        feat_total = NUM_FEATURES + (1 if ADD_DELTA_TIME else 0)
        temp_array = np.stack(temp_samples_ext).reshape(-1, feat_total)
        train_mean = temp_array.mean(axis=0)
        train_std = temp_array.std(axis=0, ddof=0)
    else:
        # If sampling fails, use entire dataset (Δt mean/std approximated based on time)
        base_max = X.max(axis=0)
        base_min = X.min(axis=0)
        base_mean = X.mean(axis=0)
        base_std = X.std(axis=0, ddof=0)
        if ADD_DELTA_TIME:
            t_max = base_max[0]
            t_min = base_min[0]
            dt_mean = max(0.0, float((t_max - t_min))) / max(1, SEQ_LEN - 1)
            dt_std = max(1e-6, float(t_max - t_min) / max(1, SEQ_LEN - 1))
            train_mean = np.concatenate([base_mean, np.array([dt_mean])])
            train_std = np.concatenate([base_std, np.array([dt_std])])
        else:
            train_mean = base_mean
            train_std = base_std
    
    # Save normalization parameters (mean/std)
    TRAIN_MEAN_STD_PATH = 'train_mean_std.csv'
    with open(TRAIN_MEAN_STD_PATH, 'w', encoding='utf-8') as f:
        f.write(",".join(map(str, train_mean)) + "\n")
        f.write(",".join(map(str, train_std)) + "\n")
    
    # Create dynamic multi-scale datasets (Z-Score params)
    scale_params = (train_mean, train_std)
    train_dataset = MultiScaleSequenceDataset(meta_train, SEQ_LEN, MULTISCALE_INTERVALS, scale_params)
    val_dataset = MultiScaleSequenceDataset(meta_val, SEQ_LEN, MULTISCALE_INTERVALS, scale_params)
    test_dataset = MultiScaleSequenceDataset(meta_test, SEQ_LEN, MULTISCALE_INTERVALS, scale_params)
    
    print(f"\nValid Samples:")
    print(f"  Train: {len(train_dataset)}")
    print(f"  Val: {len(val_dataset)}")
    print(f"  Test: {len(test_dataset)}")
    feat_total = NUM_FEATURES + (1 if ADD_DELTA_TIME else 0)
    print(f"  ✓ Normalization: Z-Score on all {feat_total} input features")
    if ADD_DELTA_TIME:
        print(f"  ✓ Δt feature enabled (appended as last column), model input dimension +1")
    if USE_TIME_AWARE_PE:
        print(f"  ✓ Time-aware continuous positional encoding enabled (using time column as position)")
    print("="*70)
    
    # Create DataLoader
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Create variables for compatibility
    X_train_scaled = None
    X_val_scaled = None
    X_test_scaled = None
    
else:
    # Single-scale training (original logic)
    print("\nUsing single-scale training mode")
    X_seq, y_seq = create_sequences_grouped(Xy_full, SEQ_LEN, sample_step)
    print(f"Sequence samples: {len(X_seq)}, shape: {X_seq.shape[1:]}")
    
    # Dataset Split
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X_seq, y_seq, test_size=TEST_RATIO, stratify=y_seq, random_state=42
    )
    relative_val_ratio = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=relative_val_ratio, random_state=42, stratify=y_train_val
    )
    
    # === Z-Score normalization on all features; include Δt if enabled ===
    X_train_reshape = X_train.reshape(-1, NUM_FEATURES)
    train_mean = X_train_reshape.mean(axis=0)
    train_std = X_train_reshape.std(axis=0, ddof=0)

    std = train_std.copy()
    std[std == 0] = 1.0
    X_train_scaled = (X_train - train_mean) / std
    X_val_scaled = (X_val - train_mean) / std
    X_test_scaled = (X_test - train_mean) / std

    # Δt processing (calculated from raw time, normalized and appended)
    if ADD_DELTA_TIME:
        def compute_dt(arr):
            N, L, _ = arr.shape
            dt = np.zeros((N, L, 1), dtype=arr.dtype)
            if L > 1:
                dt[:, 1:, 0] = arr[:, 1:, 0] - arr[:, :-1, 0]
            return dt
        dt_train = compute_dt(X_train)
        dt_val = compute_dt(X_val)
        dt_test = compute_dt(X_test)

        dt_train_flat = dt_train.reshape(-1, 1)
        dt_mean = dt_train_flat.mean(axis=0)
        dt_std = dt_train_flat.std(axis=0, ddof=0)
        dt_std[dt_std == 0] = 1.0

        dt_train_scaled = (dt_train - dt_mean) / dt_std
        dt_val_scaled = (dt_val - dt_mean) / dt_std
        dt_test_scaled = (dt_test - dt_mean) / dt_std

        X_train_scaled = np.concatenate([X_train_scaled, dt_train_scaled], axis=2)
        X_val_scaled = np.concatenate([X_val_scaled, dt_val_scaled], axis=2)
        X_test_scaled = np.concatenate([X_test_scaled, dt_test_scaled], axis=2)

        # Extend saved mean/std (for ONNX use)
        train_mean = np.concatenate([train_mean, dt_mean])
        train_std = np.concatenate([train_std, dt_std])
    
    # Save normalization parameters (all features, +1 length if Δt included): mean/std
    TRAIN_MEAN_STD_PATH = 'train_mean_std.csv'
    with open(TRAIN_MEAN_STD_PATH, 'w', encoding='utf-8') as f:
        f.write(",".join(map(str, train_mean)) + "\n")
        f.write(",".join(map(str, train_std)) + "\n")
    
    print(f"Train: {len(X_train_scaled)}, Val: {len(X_val_scaled)}, Test: {len(X_test_scaled)}")
    feat_total = NUM_FEATURES + (1 if ADD_DELTA_TIME else 0)
    print(f"✓ Z-Score normalization on all {feat_total} features (Δt={ADD_DELTA_TIME})")
    
    # Create Dataset and DataLoader
    train_dataset = SequenceDataset(X_train_scaled, y_train)
    val_dataset = SequenceDataset(X_val_scaled, y_val)
    test_dataset = SequenceDataset(X_test_scaled, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


# --- Transformer Model Definition ---

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class TimePositionalEncoding(nn.Module):
    """
    Continuous Time Positional Encoding: Uses real-time timestamps `positions` (normalized) to generate sin/cos encoding.
    - Input positions: shape (B, L) or (B, L, 1)
    - Output: Same shape as x, added to x (Zero encoding added for CLS token first)
    """
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model

    def forward(self, x, positions):
        # x: (B, L+1, D) where x[:,0,:] is CLS; positions: (B, L) or (B, L, 1)
        if positions.dim() == 3:
            positions = positions.squeeze(-1)
        B, L_plus_1, D = x.shape
        L = L_plus_1 - 1
        positions = positions[:, :L]

        device = x.device
        positions = positions.to(x.dtype).to(device)  # (B, L)
        # Construct div_term, same frequency strategy as standard Transformer
        div_indices = torch.arange(0, D, 2, device=device, dtype=x.dtype)
        div_term = torch.exp(div_indices * (-torch.log(torch.tensor(10000.0, dtype=x.dtype, device=device)) / D))

        # pe for tokens (excluding CLS)
        # pe_tok: (B, L, D)
        pe_tok = torch.zeros(B, L, D, dtype=x.dtype, device=device)
        sinus = positions.unsqueeze(-1) * div_term  # (B, L, D/2)
        pe_tok[:, :, 0::2] = torch.sin(sinus)
        pe_tok[:, :, 1::2] = torch.cos(sinus)

        # Add zero encoding for CLS position, then concatenate
        pe_cls = torch.zeros(B, 1, D, dtype=x.dtype, device=device)
        pe_full = torch.cat([pe_cls, pe_tok], dim=1)  # (B, L+1, D)
        x = x + pe_full
        return self.dropout(x)


class TransformerClassifier(nn.Module):
    def __init__(self, num_features, num_classes, d_model, nhead, num_encoder_layers, dim_feedforward, dropout=0.1, use_time_pe=False):
        super().__init__()
        self.d_model = d_model
        self.use_time_pe = use_time_pe
        self.projection = nn.Linear(num_features, d_model)
        if self.use_time_pe:
            self.pos_encoder = TimePositionalEncoding(d_model, dropout)
        else:
            self.pos_encoder = PositionalEncoding(d_model, dropout, max_len=SEQ_LEN + 1)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_encoder_layers)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x):
        batch_size = x.size(0)
        # x: (B, L, F), where x[..., 0] is time feature (normalized by training set min-max)
        x_proj = self.projection(x)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x_proj = torch.cat((cls_tokens, x_proj), dim=1)
        if self.use_time_pe:
            time_positions = x[:, :, 0]  # Use time column in input as continuous position
            x_pos = self.pos_encoder(x_proj, time_positions)
        else:
            x_pos = self.pos_encoder(x_proj)
        x_enc = self.transformer_encoder(x_pos)
        cls_output = x_enc[:, 0, :]
        cls_output = self.norm(cls_output)
        logits = self.classifier(cls_output)
        return logits

# Adjust model input feature count based on Δt configuration
MODEL_NUM_FEATURES = NUM_FEATURES + (1 if ADD_DELTA_TIME else 0)
model = TransformerClassifier(MODEL_NUM_FEATURES, NUM_CLASSES, D_MODEL, NHEAD, NUM_ENCODER_LAYERS, DIM_FEEDFORWARD, DROPOUT, use_time_pe=USE_TIME_AWARE_PE).to(DEVICE)
criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING_ALPHA)
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
scheduler = None
if USE_LR_SCHEDULER and LR_SCHEDULER_TYPE.lower() != 'none':
    if LR_SCHEDULER_TYPE.lower() == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=EPOCHS, eta_min=SCHEDULER_ETA_MIN
        )
        print(f"[LR] Using CosineAnnealingLR: T_max={EPOCHS}, eta_min={SCHEDULER_ETA_MIN}")
    elif LR_SCHEDULER_TYPE.lower() == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=PLATEAU_FACTOR, patience=PLATEAU_PATIENCE, min_lr=MIN_LR
        )
        print(f"[LR] Using ReduceLROnPlateau: factor={PLATEAU_FACTOR}, patience={PLATEAU_PATIENCE}, min_lr={MIN_LR}")
    else:
        print(f"[LR] Unknown LR_SCHEDULER_TYPE='{LR_SCHEDULER_TYPE}', scheduler disabled.")

# --- Training Loop ---
if TRAIN:
    def calculate_accuracy_and_loss(loader, model, criterion, device):
        model.eval()
        correct = 0
        total = 0
        total_loss = 0
        with torch.no_grad():
            for features, labels in loader:
                features, labels = features.to(device), labels.to(device)
                logits = model(features)
                loss = criterion(logits, labels)
                total_loss += loss.item()
                _, predicted = torch.max(logits.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        return correct / total, total_loss / len(loader)

    print("Starting training...")
    best_val_acc = 0.0
    epochs_no_improve = 0
    best_model_state = None
    training_history = []

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        correct_train = 0
        total_train = 0

        for features, labels in train_loader:
            features, labels = features.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            _, predicted = torch.max(logits.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

        train_acc = correct_train / total_train
        avg_train_loss = total_loss / len(train_loader)
        val_acc, val_loss = calculate_accuracy_and_loss(val_loader, model, criterion, DEVICE)

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1}/{EPOCHS} | LR: {current_lr:.6g} | Loss: {avg_train_loss:.4f}/{val_loss:.4f} | Acc: {train_acc:.4f}/{val_acc:.4f}")

        # Learning rate scheduling (by policy)
        if scheduler is not None:
            if LR_SCHEDULER_TYPE.lower() == 'plateau':
                scheduler.step(val_loss)
            else:
                scheduler.step()

        training_history.append({
            'epoch': epoch + 1, 'lr': current_lr, 'train_loss': avg_train_loss, 'val_loss': val_loss,
            'train_acc': train_acc, 'val_acc': val_acc
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_no_improve = 0
            best_model_state = model.state_dict()
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= EARLY_STOP_PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                break

    pd.DataFrame(training_history).to_csv(TRAINING_HISTORY_PATH, index=False)
    if best_model_state:
        torch.save(best_model_state, BEST_MODEL_PATH)
        print(f"Model saved to {BEST_MODEL_PATH}")


# --- Evaluation on Test Set ---
print("\nEvaluating test set...")
model.load_state_dict(torch.load(BEST_MODEL_PATH))
model.to(DEVICE)
model.eval()

all_labels = []
all_predicted = []
soft_cm_counts = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=float)

with torch.no_grad():
    for features, labels in test_loader:
        features, labels = features.to(DEVICE), labels.to(DEVICE)
        logits = model(features)
        probs = torch.softmax(logits/2, dim=1)
        _, predicted = torch.max(probs.data, 1)
        labels_np = labels.cpu().numpy()
        preds_np = predicted.cpu().numpy()
        all_labels.extend(labels_np)
        all_predicted.extend(preds_np)
        probs_np = probs.cpu().numpy()
        for t, p in zip(labels_np, probs_np):
            soft_cm_counts[t, :] += p

test_acc = (np.array(all_predicted) == np.array(all_labels)).sum() / len(all_labels)
print(f"Test Accuracy: {test_acc:.4f}")

# Save confusion matrix
cm_counts = confusion_matrix(all_labels, all_predicted, labels=np.arange(NUM_CLASSES)).astype(int)
cm_true = confusion_matrix(all_labels, all_predicted, labels=np.arange(NUM_CLASSES), normalize='true')

pd.DataFrame(cm_counts, index=np.arange(NUM_CLASSES)+1, columns=np.arange(NUM_CLASSES)+1).to_csv(
    'transformer_confusion_matrix_counts.csv', encoding='utf-8-sig')
pd.DataFrame(cm_true, index=np.arange(NUM_CLASSES)+1, columns=np.arange(NUM_CLASSES)+1).to_csv(
    'transformer_confusion_matrix_normalized_true.csv', encoding='utf-8-sig')

soft_row_sums = soft_cm_counts.sum(axis=1, keepdims=True)
soft_row_sums[soft_row_sums == 0] = 1.0
soft_cm_true = soft_cm_counts / soft_row_sums
pd.DataFrame(soft_cm_counts, index=np.arange(NUM_CLASSES)+1, columns=np.arange(NUM_CLASSES)+1).to_csv(
    'confusion_matrix_soft_counts.csv', encoding='utf-8-sig')
pd.DataFrame(soft_cm_true, index=np.arange(NUM_CLASSES)+1, columns=np.arange(NUM_CLASSES)+1).to_csv(
    'confusion_matrix_soft_normalized_true.csv', encoding='utf-8-sig')
print("Confusion matrices saved.")

# Plot confusion matrix
def plot_confusion_matrix(cm, class_labels, normalize=True, fname=None):
    fig, ax = plt.subplots(figsize=(14, 12), dpi=300)
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues', aspect='auto')
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Proportion' if normalize else 'Count', rotation=270, labelpad=12)
    ticks = np.arange(len(class_labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_labels, fontsize=7, rotation=90)
    ax.set_yticklabels(class_labels, fontsize=7)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    fig.tight_layout()
    if fname:
        fig.savefig(fname, dpi=300, bbox_inches='tight')
    plt.close(fig)

labels_1based = [str(i) for i in range(1, NUM_CLASSES+1)]
plot_confusion_matrix(cm_true, labels_1based, normalize=True, fname='confusion_matrix_normalized.png')
plot_confusion_matrix(cm_counts, labels_1based, normalize=False, fname='confusion_matrix_counts.png')
print("Confusion matrix figures saved.")


# --- Export to ONNX ---
print("\nExporting to ONNX...")
model.load_state_dict(torch.load(BEST_MODEL_PATH))
model.to('cpu')
model.eval()

dummy_input = torch.randn(1, SEQ_LEN, MODEL_NUM_FEATURES, dtype=torch.float32)

class ProbabilityModel(nn.Module):
    def __init__(self, transformer_classifier):
        super().__init__()
        self.transformer_classifier = transformer_classifier

    def forward(self, x):
        return self.transformer_classifier(x)

prob_model = ProbabilityModel(model)
prob_model.eval()

torch.onnx.export(
    prob_model, dummy_input, ONNX_MODEL_PATH,
    input_names=['input'], output_names=['logits'],
    dynamic_axes={'input': {0: 'batch_size'}, 'logits': {0: 'batch_size'}},
    opset_version=17
)
print(f"ONNX model saved to {ONNX_MODEL_PATH}")


# --- ONNX Inference ---
print("\nRunning ONNX inference...")

# Load normalization parameters (mean/std)
with open('train_mean_std.csv', 'r', encoding='utf-8') as f:
    lines = f.readlines()
    loaded_mean = np.array([float(x) for x in lines[0].strip().split(',')])
    loaded_std = np.array([float(x) for x in lines[1].strip().split(',')])

# Load inference data
# TempInput.csv Format Description:
# Row 1: Column ID + Time points (4, 8, 12, 16, ...)
# Row 2+: Feature Name + Feature values at each time point
df_input = pd.read_csv(TEMP_INPUT_PATH, header=None)

print(f"\nTempInput.csv raw shape: {df_input.shape}")

# Extract time points (1st row, starting from 2nd col)
time_points = df_input.iloc[0, 1:].values.astype(float)  # [4, 8, 12, 16, ...]
n_timesteps = len(time_points)

# Extract feature data (from 2nd row, starting from 2nd col)
feature_data = df_input.iloc[1:, 1:].values.astype(float)  # shape: (n_features-1, n_timesteps)
feature_names = df_input.iloc[1:, 0].values

n_features_without_time = feature_data.shape[0]

print(f"\nData Parsing:")
print(f"  Time points: {n_timesteps}")
print(f"  Features (excluding time): {n_features_without_time}")

# Add time points as the first feature
# Time row: shape (1, n_timesteps)
time_row = time_points.reshape(1, -1)

# Merge: Time feature + Other features (Δt calculated dynamically within window and appended later)
input_data_for_onnx = np.vstack([time_row, feature_data])  # shape: (n_features(without Δt), n_timesteps)

n_features_temp = input_data_for_onnx.shape[0]
print(f"  Total features after adding time: {n_features_temp}")

# Validate feature count
if n_features_temp != NUM_FEATURES:
     raise ValueError(f"Feature count mismatch: Input {n_features_temp} != Model {NUM_FEATURES}")

print(f"✓ Feature count validation passed")

# Check time intervals
if len(time_points) > 1:
    avg_inference_interval = np.mean(np.diff(time_points))
    print(f"  Avg inference interval: {avg_inference_interval:.2f}")

# ONNX Inference Session
session = ort.InferenceSession(ONNX_MODEL_PATH, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# Inference using Causal Sliding Window
all_group_logits = []
all_group_probs = []
prediction_time_labels = []

print(f"\nStarting inference (Causal Sliding Window, Sequence Length={SEQ_LEN})...")
expected_model_features = NUM_FEATURES + (1 if ADD_DELTA_TIME else 0)

for current_idx in range(n_timesteps):
    # Construct historical window
    if current_idx < SEQ_LEN - 1:
        n_repeats = SEQ_LEN - current_idx - 1
        repeated_first = np.tile(input_data_for_onnx[:, 0:1], (1, n_repeats))
        historical_data = input_data_for_onnx[:, 0:current_idx+1]
        sequence_data = np.concatenate([repeated_first, historical_data], axis=1)
    else:
        start_idx = current_idx - SEQ_LEN + 1
        end_idx = current_idx + 1
        sequence_data = input_data_for_onnx[:, start_idx:end_idx]
    
    # Transpose to (SEQ_LEN, n_features)
    sequence_features = sequence_data.T  # shape: (SEQ_LEN, NUM_FEATURES)

    # === Execute Z-Score Normalization on all features (including Δt) ===
    loaded_mean = np.asarray(loaded_mean)
    loaded_std = np.asarray(loaded_std)
    if loaded_mean.shape[0] not in (NUM_FEATURES, expected_model_features):
        raise ValueError(f"train_mean_std.csv length ({loaded_mean.shape[0]}) mismatch expected ({expected_model_features}).")

    # Original feature normalization (first NUM_FEATURES columns)
    std = loaded_std[:NUM_FEATURES].copy()
    std[std == 0] = 1.0
    normalized_features = (sequence_features - loaded_mean[:NUM_FEATURES]) / std

    # If Δt enabled: Calculate based on raw time (unnormalized), append as last column (and normalize)
    if ADD_DELTA_TIME:
        seq_time_raw = sequence_features[:, 0]
        dt = np.zeros((SEQ_LEN, 1), dtype=normalized_features.dtype)
        if SEQ_LEN > 1:
            dt[1:, 0] = np.diff(seq_time_raw)
        if loaded_mean.shape[0] == expected_model_features:
            dt_std = loaded_std[-1]
            if dt_std == 0:
                dt_std = 1.0
            dt = (dt - loaded_mean[-1]) / dt_std
        else:
             print("[!] Δt mean/std not detected. Δt will not be Z-Scored during inference. Suggest retraining.")
        normalized_features = np.concatenate([normalized_features, dt], axis=1)  # (SEQ_LEN, NUM_FEATURES+1)
    
    reshaped_features = normalized_features.reshape(1, SEQ_LEN, expected_model_features).astype(np.float32)
    
    # ONNX Inference
    ort_outputs = session.run([output_name], {input_name: reshaped_features})
    logits_output = ort_outputs[0][0]
    probabilities = scipy.special.softmax(logits_output)
    
    all_group_logits.append(logits_output)
    all_group_probs.append(probabilities)
    prediction_time_labels.append(time_points[current_idx])

print(f"✓ Completed predictions for {len(all_group_probs)} time points")

# Save Inference Results
output_df_probs = pd.DataFrame(all_group_probs, columns=[f'Condition_{j+1}' for j in range(NUM_CLASSES)])
output_df_probs.index = prediction_time_labels
output_df_probs = output_df_probs.T
output_df_probs.index.name = 'Class'
output_df_probs.to_csv(PROBABILITIES_OUTPUT_PATH, encoding='utf-8-sig')

output_df_logits = pd.DataFrame(all_group_logits, columns=[f'Class_{j+1}_Logit' for j in range(NUM_CLASSES)])
output_df_logits.index = prediction_time_labels
output_df_logits = output_df_logits.T
output_df_logits.index.name = 'Class'
output_df_logits.to_csv('case_probabilities_logits.csv', encoding='utf-8-sig')
print(f"✓ Results saved to {PROBABILITIES_OUTPUT_PATH}")
print(f"  Format: Rows=Class({NUM_CLASSES}), Cols=TimePoints({n_timesteps})")

# --- Single Sample Test ---
print("\nTesting random sample...")
if USE_MULTISCALE:
    print("Multi-scale mode: using dynamic sampling, skipping single sample test")
elif len(X_test_scaled) > 0:
    model.load_state_dict(torch.load(BEST_MODEL_PATH))
    model.to(DEVICE)
    model.eval()

    random_idx = np.random.randint(0, len(X_test_scaled))
    sample_features = X_test_scaled[random_idx]
    sample_true_label_idx = y_test[random_idx]
    sample_tensor = torch.tensor(sample_features, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(sample_tensor)
        probabilities = torch.softmax(logits, dim=1)
        predicted_idx = torch.argmax(probabilities, dim=1).item()

    print(f"Sample {random_idx}: Predicted={predicted_idx+1}, True={sample_true_label_idx+1}")

print("\nFinished.")