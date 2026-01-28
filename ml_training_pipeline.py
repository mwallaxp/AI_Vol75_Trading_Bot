import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime, timedelta
import logging
from pathlib import Path
import json
import joblib
import warnings
warnings.filterwarnings('ignore')

# Deep Learning
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim

# Traditional ML
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import xgboost as xgb
import lightgbm as lgb

# Time series specific
from sklearn.model_selection import TimeSeriesSplit

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('ml_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# ============================================
# Feature Engineering
# ============================================

class FeatureEngineer:
    """Create informative trading features from OHLCV data"""
    
    @staticmethod
    def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Add comprehensive technical indicators and derived features
        
        Args:
            df: DataFrame with columns: ['open', 'high', 'low', 'close', 'volume']
        """
        df = df.copy()
        
        # 1. Price-based features
        logger.info("Creating price-based features...")
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        df['high_low_ratio'] = df['high'] / df['low']
        df['close_open_ratio'] = df['close'] / df['open']
        df['body_ratio'] = (df['close'] - df['open']) / (df['high'] - df['low']).replace(0, 1e-10)
        
        # 2. Volume features
        logger.info("Creating volume-based features...")
        df['volume_change'] = df['volume'].pct_change()
        df['volume_sma_5'] = df['volume'].rolling(5).mean()
        df['volume_sma_20'] = df['volume'].rolling(20).mean()
        df['volume_ratio_5'] = df['volume'] / df['volume_sma_5']
        df['volume_ratio_20'] = df['volume'] / df['volume_sma_20']
        df['volume_price_trend'] = df['volume'] * df['returns']
        
        # 3. Moving Averages - CREATE THESE FIRST
        logger.info("Creating moving averages...")
        for period in [5, 10, 12, 20, 26, 50]:  # Added 12 and 26 for MACD
            df[f'sma_{period}'] = df['close'].rolling(period).mean()
            df[f'ema_{period}'] = df['close'].ewm(span=period).mean()
            df[f'price_sma_ratio_{period}'] = df['close'] / df[f'sma_{period}']
        
        # 4. Momentum Indicators
        logger.info("Creating momentum features...")
        df['momentum_5'] = df['close'].pct_change(5)
        df['momentum_10'] = df['close'].pct_change(10)
        df['momentum_20'] = df['close'].pct_change(20)
        
        # 5. Volatility Features
        if 'volume' in df.columns:
            df['volume_change'] = df['volume'].pct_change()
            df['volume_sma_5'] = df['volume'].rolling(5).mean()
            df['volume_sma_20'] = df['volume'].rolling(20).mean()
            df['volume_ratio_5'] = df['volume'] / df['volume_sma_5']
            df['volume_ratio_20'] = df['volume'] / df['volume_sma_20']
            df['volume_price_trend'] = df['volume'] * df['returns']
        else:
            logger.warning("Volume column not found – skipping volume features")
        
        # 6. Support/Resistance Levels
        logger.info("Creating support/resistance levels...")
        df['high_5'] = df['high'].rolling(5).max()
        df['low_5'] = df['low'].rolling(5).min()
        df['high_20'] = df['high'].rolling(20).max()
        df['low_20'] = df['low'].rolling(20).min()
        df['price_position_5'] = (df['close'] - df['low_5']) / (df['high_5'] - df['low_5']).replace(0, 1e-10)
        df['price_position_20'] = (df['close'] - df['low_20']) / (df['high_20'] - df['low_20']).replace(0, 1e-10)
        
        # 7. RSI
        logger.info("Creating RSI...")
        df['rsi_14'] = FeatureEngineer.calculate_rsi(df['close'], 14)
        
        # 8. MACD - NOW ema_12 and ema_26 EXIST
        logger.info("Creating MACD...")
        df['macd'] = df['ema_12'] - df['ema_26']
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # 9. Bollinger Bands
        logger.info("Creating Bollinger Bands...")
        bb_std = df['close'].rolling(20).std()
        df['bb_upper'] = df['sma_20'] + (bb_std * 2)
        df['bb_lower'] = df['sma_20'] - (bb_std * 2)
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower']).replace(0, 1e-10)
        
        # 10. Price Patterns
        logger.info("Creating price patterns...")
        df['three_day_trend'] = df['close'].diff(3) / df['close'].shift(3)
        df['gap_up'] = (df['open'] > df['close'].shift(1)).astype(int)
        df['gap_down'] = (df['open'] < df['close'].shift(1)).astype(int)
        
        # 11. Time-based features (if index is datetime)
        if hasattr(df.index, 'hour'):
            df['hour'] = df.index.hour
            df['day_of_week'] = df.index.dayofweek
            df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        # Remove NaN values
        initial_len = len(df)
        df = df.dropna()
        final_len = len(df)
        logger.info(f"Dropped {initial_len - final_len} rows with NaN values")
        
        return df
    
    @staticmethod
    def calculate_rsi(prices, period=14):
        """Calculate Relative Strength Index"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    @staticmethod
    def calculate_atr(df, period=14):
        """Calculate Average True Range"""
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        atr = true_range.rolling(period).mean()
        return atr
    
    @staticmethod
    def create_labels(df: pd.DataFrame, horizon: int = 3, buy_threshold: float = 0.015, 
                     sell_threshold: float = -0.015) -> pd.Series:
        """
        Create trading labels based on future returns
        
        Args:
            df: DataFrame with 'close' price
            horizon: Number of periods ahead to predict
            buy_threshold: Minimum return for buy signal (e.g., 1.5%)
            sell_threshold: Maximum return for sell signal (e.g., -1.5%)
            
        Returns:
            Series with labels: 0 (sell), 1 (hold), 2 (buy)
        """
        # Calculate future returns
        future_returns = df['close'].shift(-horizon) / df['close'] - 1
        
        # Create labels based on thresholds
        labels = pd.Series(1, index=df.index)  # Default: hold
        
        # Buy if return > buy_threshold
        labels[future_returns > buy_threshold] = 2
        
        # Sell if return < sell_threshold
        labels[future_returns < sell_threshold] = 0
        
        # Remove NaN from labels
        labels = labels.dropna()
        
        logger.info(f"Label distribution: {labels.value_counts().to_dict()}")
        logger.info(f"Label percentages: {labels.value_counts(normalize=True).to_dict()}")
        
        return labels


# ============================================
# Data Preprocessing
# ============================================

class DataPreprocessor:
    """Preprocess data for ML models"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.target_col = 'target'
    
    def preprocess_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and scale features
        
        Args:
            X: Raw feature DataFrame
        """
        X = X.copy()
        
        # 1. Handle infinity values
        X = X.replace([np.inf, -np.inf], np.nan)
        
        # 2. Fill NaN values with forward fill (time series)
        X = X.fillna(method='ffill').fillna(method='bfill')
        
        # 3. Remove columns with zero variance
        zero_variance_cols = X.columns[X.std() == 0]
        if len(zero_variance_cols) > 0:
            logger.warning(f"Removing zero variance columns: {list(zero_variance_cols)}")
            X = X.drop(columns=zero_variance_cols)
        
        # 4. Remove highly correlated features
        X = self.remove_highly_correlated_features(X, threshold=0.95)
        
        # 5. Scale features
        self.feature_names = X.columns.tolist()
        X_scaled = self.scaler.fit_transform(X)
        
        return pd.DataFrame(X_scaled, columns=self.feature_names, index=X.index)
    
    @staticmethod
    def remove_highly_correlated_features(X: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
        """Remove features with correlation above threshold"""
        corr_matrix = X.corr().abs()
        upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [column for column in upper_tri.columns if any(upper_tri[column] > threshold)]
        
        if len(to_drop) > 0:
            logger.info(f"Removing {len(to_drop)} highly correlated features: {to_drop}")
            X = X.drop(columns=to_drop)
        
        return X
    
    def prepare_data(self, X: pd.DataFrame, y: pd.Series, 
                    test_size: float = 0.2, val_size: float = 0.1) -> Tuple:
        """
        Prepare data for training with time series split
        
        Args:
            X: Feature DataFrame
            y: Target Series
            test_size: Proportion for test set
            val_size: Proportion for validation set
            
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        # Ensure alignment
        common_idx = X.index.intersection(y.index)
        X = X.loc[common_idx]
        y = y.loc[common_idx]
        
        # Calculate split indices (time series order)
        n_samples = len(X)
        train_end = int(n_samples * (1 - test_size - val_size))
        val_end = int(n_samples * (1 - test_size))
        
        # Split data
        X_train = X.iloc[:train_end]
        X_val = X.iloc[train_end:val_end]
        X_test = X.iloc[val_end:]
        
        y_train = y.iloc[:train_end]
        y_val = y.iloc[train_end:val_end]
        y_test = y.iloc[val_end:]
        
        logger.info(f"Data split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
        logger.info(f"Class distribution - Train: {y_train.value_counts().to_dict()}")
        logger.info(f"Class distribution - Val: {y_val.value_counts().to_dict()}")
        logger.info(f"Class distribution - Test: {y_test.value_counts().to_dict()}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test


# ============================================
# PyTorch Datasets
# ============================================

class TimeSeriesDataset(Dataset):
    """PyTorch dataset for time series data"""
    
    def __init__(self, features: np.ndarray, labels: np.ndarray, sequence_length: int = 10):
        """
        Args:
            features: Feature array (samples, features)
            labels: Label array (samples,)
            sequence_length: Length of sequences for RNN models
        """
        self.features = features
        self.labels = labels
        self.sequence_length = sequence_length
        
        if len(features) < sequence_length:
            logger.warning(f"Insufficient samples for sequence length {sequence_length}")
    
    def __len__(self):
        return max(0, len(self.features) - self.sequence_length + 1)
    
    def __getitem__(self, idx):
        X = self.features[idx:idx + self.sequence_length]
        y = self.labels[idx + self.sequence_length - 1]
        return torch.FloatTensor(X), torch.LongTensor([y])


# ============================================
# Neural Network Models
# ============================================

class LSTMModel(nn.Module):
    """LSTM model for time series classification"""
    
    def __init__(self, input_size: int, hidden_size: int = 64, 
                 num_layers: int = 2, num_classes: int = 3, dropout: float = 0.2):
        super(LSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),  # *2 for bidirectional
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes)
        )
        
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, 1),
            nn.Tanh()
        )
    
    def forward(self, x):
        # x shape: (batch, seq_len, features)
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden_size*2)
        
        # Attention mechanism
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context_vector = torch.sum(attention_weights * lstm_out, dim=1)
        
        # Classification
        output = self.fc(context_vector)
        
        return output


class GRUModel(nn.Module):
    """GRU model for time series classification"""
    
    def __init__(self, input_size: int, hidden_size: int = 64,
                 num_layers: int = 2, num_classes: int = 3, dropout: float = 0.2):
        super(GRUModel, self).__init__()
        
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes)
        )
    
    def forward(self, x):
        gru_out, _ = self.gru(x)
        last_output = gru_out[:, -1, :]
        output = self.fc(last_output)
        return output


class TransformerModel(nn.Module):
    """Transformer model for time series"""
    
    def __init__(self, input_size: int, d_model: int = 64, nhead: int = 4,
                 num_layers: int = 2, num_classes: int = 3, dropout: float = 0.2):
        super(TransformerModel, self).__init__()
        
        self.input_projection = nn.Linear(input_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes)
        )
    
    def forward(self, x):
        # Project input to d_model dimensions
        x = self.input_projection(x)
        x = self.pos_encoder(x)
        
        # Transformer encoding
        transformer_out = self.transformer(x)
        
        # Global average pooling
        pooled = transformer_out.mean(dim=1)
        
        # Classification
        output = self.fc(pooled)
        
        return output


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ============================================
# Training Pipeline
# ============================================

class ModelTrainer:
    """Unified training pipeline for all models"""
    
    def __init__(self, model_type: str = 'lightgbm', config: Dict = None):
        """
        Args:
            model_type: 'lstm', 'gru', 'transformer', 'xgboost', 'lightgbm', 'rf', 'gradient_boosting'
            config: Model configuration
        """
        self.model_type = model_type
        
        # Merge default config with user config
        self.config = self._get_default_config()
        if config:
            for key, value in config.items():
                self.config[key] = value
                
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
        self.class_weights = None
        
        # Create models directory
        Path('models').mkdir(exist_ok=True)
        
        logger.info(f"Initialized {model_type} trainer on {self.device}")
    
    def _get_default_config(self) -> Dict:
        """Get default configuration"""
        base_config = {
            # Neural network configs
            'hidden_size': 64,
            'num_layers': 2,
            'dropout': 0.2,
            'sequence_length': 20,
            'batch_size': 32,
            'learning_rate': 0.001,
            'num_epochs': 100,
            'early_stopping_patience': 15,
            
            # Traditional ML configs
            'n_estimators': 300,
            'max_depth': 7,
            'learning_rate_boost': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            
            # LightGBM specific
            'num_leaves': 31,
            'min_child_samples': 20,
            'reg_alpha': 0.1,
            'reg_lambda': 0.1,
            
            # XGBoost specific
            'max_leaves': 31,
            'gamma': 0.1,
            'min_child_weight': 1,
            
            # General
            'num_classes': 3,
            'use_class_weights': True,
            'random_state': 42,
        }
        
        # Adjust based on model type
        if self.model_type == 'lightgbm':
            base_config.update({
                'n_estimators': 500,
                'learning_rate_boost': 0.05,
                'num_leaves': 31,
                'max_depth': 6
            })
        elif self.model_type == 'xgboost':
            base_config.update({
                'n_estimators': 300,
                'learning_rate_boost': 0.05,
                'max_depth': 6,
                'max_leaves': 31
            })
        elif self.model_type in ['lstm', 'gru', 'transformer']:
            base_config.update({
                'batch_size': 16,
                'num_epochs': 50,
                'hidden_size': 32 if self.model_type == 'transformer' else 64
            })
        
        return base_config
    
    def _calculate_class_weights(self, y: np.ndarray) -> Dict:
        """Calculate class weights for imbalanced datasets"""
        from sklearn.utils.class_weight import compute_class_weight
        
        unique_classes = np.unique(y)
        class_weights = compute_class_weight(
            class_weight='balanced',
            classes=unique_classes,
            y=y
        )
        
        weight_dict = {int(cls): weight for cls, weight in zip(unique_classes, class_weights)}
        logger.info(f"Class weights: {weight_dict}")
        return weight_dict
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series, 
              X_val: pd.DataFrame, y_val: pd.Series) -> Dict:
        """Train model"""
        
        # Calculate class weights for imbalanced data
        if self.config['use_class_weights']:
            self.class_weights = self._calculate_class_weights(y_train)
        
        if self.model_type in ['lstm', 'gru', 'transformer']:
            return self._train_neural_network(X_train, y_train, X_val, y_val)
        else:
            return self._train_traditional_ml(X_train, y_train, X_val, y_val)
    
    def _train_neural_network(self, X_train, y_train, X_val, y_val) -> Dict:
        """Train neural network models"""
        input_size = X_train.shape[1]
        
        # ──────────────────────────────────────────────────────────────
        # FIXED: Diagnostics + dynamic sequence length adjustment
        # ──────────────────────────────────────────────────────────────
        logger.info("=" * 60)
        logger.info("NEURAL NETWORK TRAINING DIAGNOSTICS")
        logger.info(f"X_train shape: {X_train.shape}")
        logger.info(f"X_val shape: {X_val.shape}")
        logger.info(f"Configured sequence_length: {self.config['sequence_length']}")
        
        seq_len = self.config['sequence_length']
        
        # Adjust if insufficient data
        if len(X_train) < seq_len:
            seq_len = max(5, len(X_train) // 2)
            logger.warning(
                f"Reducing sequence_length from {self.config['sequence_length']} "
                f"to {seq_len} due to insufficient training samples ({len(X_train)})"
            )
        
        # Same for val if needed
        if len(X_val) < seq_len:
            logger.warning(f"Validation samples {len(X_val)} < seq_len {seq_len} - metrics may be unreliable")
        
        # Create datasets with adjusted seq_len
        train_dataset = TimeSeriesDataset(
            X_train.values, y_train.values, 
            sequence_length=seq_len
        )
        val_dataset = TimeSeriesDataset(
            X_val.values, y_val.values, 
            sequence_length=seq_len
        )
        
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.config['batch_size'],
            shuffle=True,
            drop_last=True if len(train_dataset) > self.config['batch_size'] else False
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False
        )
        
        logger.info(f"Train dataset len: {len(train_dataset)}")
        logger.info(f"Train loader len (batches): {len(train_loader)}")
        logger.info(f"Val dataset len: {len(val_dataset)}")
        logger.info(f"Val loader len (batches): {len(val_loader)}")
        
        # FIXED: Guard against empty loader
        if len(train_loader) == 0:
            logger.error("Training DataLoader is empty. Cannot train neural network.")
            return {
                'model_type': self.model_type,
                'error': 'empty_train_loader',
                'train_samples': len(X_train),
                'seq_len_used': seq_len
            }
        
        # Initialize model
        if self.model_type == 'lstm':
            self.model = LSTMModel(
                input_size=input_size,
                hidden_size=self.config['hidden_size'],
                num_layers=self.config['num_layers'],
                num_classes=self.config['num_classes'],
                dropout=self.config['dropout']
            )
        elif self.model_type == 'gru':
            self.model = GRUModel(
                input_size=input_size,
                hidden_size=self.config['hidden_size'],
                num_layers=self.config['num_layers'],
                num_classes=self.config['num_classes'],
                dropout=self.config['dropout']
            )
        elif self.model_type == 'transformer':
            self.model = TransformerModel(
                input_size=input_size,
                d_model=self.config['hidden_size'],
                nhead=4,
                num_layers=self.config['num_layers'],
                num_classes=self.config['num_classes'],
                dropout=self.config['dropout']
            )
        
        self.model = self.model.to(self.device)
        
        # Handle class weights in loss
        if self.class_weights:
            weights_tensor = torch.FloatTensor(
                [self.class_weights.get(i, 1.0) for i in range(self.config['num_classes'])]
            ).to(self.device)
            criterion = nn.CrossEntropyLoss(weight=weights_tensor)
        else:
            criterion = nn.CrossEntropyLoss()
        
        optimizer = optim.Adam(self.model.parameters(), lr=self.config['learning_rate'])
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', patience=5, factor=0.5
        )
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        for epoch in range(self.config['num_epochs']):
            # Training phase
            self.model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device).squeeze()
                
                optimizer.zero_grad()
                outputs = self.model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += y_batch.size(0)
                train_correct += predicted.eq(y_batch).sum().item()
            
            # FIXED: Safe average calculation
            avg_train_loss = train_loss / len(train_loader) if len(train_loader) > 0 else float('nan')
            
            # Validation phase
            self.model.eval()
            val_loss = 0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch = X_batch.to(self.device)
                    y_batch = y_batch.to(self.device).squeeze()
                    
                    outputs = self.model(X_batch)
                    loss = criterion(outputs, y_batch)
                    
                    val_loss += loss.item()
                    _, predicted = outputs.max(1)
                    val_total += y_batch.size(0)
                    val_correct += predicted.eq(y_batch).sum().item()
            
            # FIXED: Safe average
            avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else float('nan')
            
            train_acc = 100. * train_correct / train_total if train_total > 0 else 0
            val_acc = 100. * val_correct / val_total if val_total > 0 else 0
            
            # Update history
            self.history['train_loss'].append(avg_train_loss)
            self.history['val_loss'].append(avg_val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            
            # Learning rate scheduling
            scheduler.step(avg_val_loss)
            
            # Log progress
            if (epoch + 1) % 5 == 0:
                logger.info(
                    f"Epoch {epoch+1}/{self.config['num_epochs']} - "
                    f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}% - "
                    f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%"
                )
            
            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
                if patience_counter >= self.config['early_stopping_patience']:
                    logger.info(f"Early stopping triggered at epoch {epoch+1}")
                    break
        
        # Load best model
        if best_model_state:
            self.model.load_state_dict(best_model_state)
        
        return {
            'model_type': self.model_type,
            'best_val_loss': best_val_loss,
            'best_val_acc': max(self.history['val_acc']) if self.history['val_acc'] else 0,
            'history': self.history
        }
    
    def _train_traditional_ml(self, X_train, y_train, X_val, y_val) -> Dict:
        """Train traditional ML models"""
        
        # Check for class imbalance
        class_counts = np.bincount(y_train)
        logger.info(f"Training class distribution: {dict(enumerate(class_counts))}")
        
        if self.model_type == 'xgboost':
            self.model = xgb.XGBClassifier(
                n_estimators=self.config['n_estimators'],
                max_depth=self.config['max_depth'],
                learning_rate=self.config['learning_rate_boost'],
                subsample=self.config['subsample'],
                colsample_bytree=self.config['colsample_bytree'],
                max_leaves=self.config['max_leaves'],
                gamma=self.config['gamma'],
                min_child_weight=self.config['min_child_weight'],
                use_label_encoder=False,
                eval_metric='mlogloss',
                random_state=self.config['random_state'],
                verbosity=0
            )
            
            # Use validation set for early stopping
            if len(X_val) > 0 and len(y_val) > 0:
                logger.info("Training XGBoost with early stopping...")
                self.model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    eval_metric='mlogloss',
                    early_stopping_rounds=50,
                    verbose=False
                )
            else:
                self.model.fit(X_train, y_train)
                
        elif self.model_type == 'lightgbm':
            self.model = lgb.LGBMClassifier(
                n_estimators=self.config['n_estimators'],
                max_depth=self.config['max_depth'],
                learning_rate=self.config['learning_rate_boost'],
                num_leaves=self.config['num_leaves'],
                min_child_samples=self.config['min_child_samples'],
                reg_alpha=self.config['reg_alpha'],
                reg_lambda=self.config['reg_lambda'],
                subsample=self.config['subsample'],
                colsample_bytree=self.config['colsample_bytree'],
                random_state=self.config['random_state'],
                verbose=-1,
                class_weight='balanced' if self.config['use_class_weights'] else None
            )
            
            # Use validation set for early stopping
            if len(X_val) > 0 and len(y_val) > 0:
                logger.info("Training LightGBM with early stopping...")
                self.model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    eval_metric='multi_logloss',
                    callbacks=[lgb.early_stopping(50, verbose=False)]
                )
            else:
                self.model.fit(X_train, y_train)
                
        elif self.model_type == 'rf':
            self.model = RandomForestClassifier(
                n_estimators=self.config['n_estimators'],
                max_depth=self.config['max_depth'],
                random_state=self.config['random_state'],
                class_weight='balanced' if self.config['use_class_weights'] else None,
                n_jobs=-1
            )
            self.model.fit(X_train, y_train)
            
        elif self.model_type == 'gradient_boosting':
            self.model = GradientBoostingClassifier(
                n_estimators=self.config['n_estimators'],
                learning_rate=self.config['learning_rate_boost'],
                max_depth=self.config['max_depth'],
                subsample=self.config['subsample'],
                random_state=self.config['random_state']
            )
            self.model.fit(X_train, y_train)
        
        logger.info(f"Training completed for {self.model_type}")
        
        # Evaluate on validation set if available
        if len(X_val) > 0:
            val_metrics = self._evaluate(X_val, y_val, "Validation")
        else:
            val_metrics = {}
        
        return {
            'model_type': self.model_type,
            'val_metrics': val_metrics,
            'feature_importances': self._get_feature_importances(X_train.columns)
        }
    
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """Evaluate model on test set"""
        return self._evaluate(X_test, y_test, "Test")
    
    def _evaluate(self, X: pd.DataFrame, y: pd.Series, dataset_name: str = "Test") -> Dict:
        """Internal evaluation method"""
        
        if self.model is None:
            logger.error("Model not trained yet")
            return {}
        
        # For neural networks, need to create sequences
        if self.model_type in ['lstm', 'gru', 'transformer']:
            dataset = TimeSeriesDataset(
                X.values, y.values, 
                self.config['sequence_length']
            )
            
            if len(dataset) == 0:
                logger.warning(f"No sequences available for {dataset_name} set")
                return {}
            
            dataloader = DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=False)
            
            self.model.eval()
            all_preds = []
            all_labels = []
            
            with torch.no_grad():
                for X_batch, y_batch in dataloader:
                    X_batch = X_batch.to(self.device)
                    y_batch = y_batch.to(self.device).squeeze()
                    
                    outputs = self.model(X_batch)
                    _, predicted = outputs.max(1)
                    
                    all_preds.extend(predicted.cpu().numpy())
                    all_labels.extend(y_batch.cpu().numpy())
            
            y_pred = np.array(all_preds)
            y_true = np.array(all_labels)
            
        else:
            # Traditional ML models
            y_pred = self.model.predict(X)
            y_true = y.values
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_true, y_pred)
        
        logger.info(f"{dataset_name} Metrics for {self.model_type}:")
        for metric, value in metrics.items():
            if isinstance(value, (int, float)):
                logger.info(f"  {metric}: {value:.4f}")
        
        return metrics
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """Calculate comprehensive evaluation metrics"""
        
        n_classes = len(np.unique(y_true))
        
        if n_classes == 2:
            # Binary classification
            average = 'binary'
            try:
                y_proba = self.model.predict_proba(X_test)[:, 1]
                roc_auc_score = roc_auc_score(y_true, y_proba, multi_class='ovr', average='macro')
            except:
                auc_roc = 0.0
        else:
            # Multi-class classification
            average = 'weighted'
            try:
                auc_roc = roc_auc_score(y_true, y_pred, multi_class='ovr', average=average)
            except:
                auc_roc = 0.0
        
        try:
            metrics = {
                'accuracy': accuracy_score(y_true, y_pred),
                'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
                'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
                'f1': f1_score(y_true, y_pred, average=average, zero_division=0),
                'auc_roc': auc_roc,
                'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
            }
        except Exception as e:
            logger.error(f"Error calculating metrics: {e}")
            metrics = {
                'accuracy': 0,
                'precision': 0,
                'recall': 0,
                'f1': 0,
                'auc_roc': 0,
                'confusion_matrix': []
            }
        
        # Add class-specific metrics
        try:
            metrics['classification_report'] = classification_report(
                y_true, y_pred, output_dict=True, zero_division=0
            )
        except:
            metrics['classification_report'] = {}
        
        return metrics
    
    def _get_feature_importances(self, feature_names: List[str]) -> Dict:
        """Get feature importances if available"""
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            importance_dict = dict(zip(feature_names, importances))
            # Sort by importance
            sorted_importances = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
            return dict(sorted_importances[:20])  # Top 20 features
        elif hasattr(self.model, 'coef_'):
            # For linear models
            importances = np.abs(self.model.coef_).mean(axis=0)
            importance_dict = dict(zip(feature_names, importances))
            sorted_importances = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
            return dict(sorted_importances[:20])
        else:
            return {}
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions"""
        if self.model is None:
            logger.error("Model not trained yet")
            return np.array([])
        
        if self.model_type in ['lstm', 'gru', 'transformer']:
            # For sequence models
            dataset = TimeSeriesDataset(
                X.values, np.zeros(len(X)),  # Dummy labels
                self.config['sequence_length']
            )
            
            if len(dataset) == 0:
                return np.array([])
            
            dataloader = DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=False)
            
            self.model.eval()
            all_preds = []
            
            with torch.no_grad():
                for X_batch, _ in dataloader:
                    X_batch = X_batch.to(self.device)
                    outputs = self.model(X_batch)
                    _, predicted = outputs.max(1)
                    all_preds.extend(predicted.cpu().numpy())
            
            # Pad the beginning with the first prediction
            padding = np.full(self.config['sequence_length'] - 1, all_preds[0])
            return np.concatenate([padding, all_preds])
        else:
            # Traditional ML models
            return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict probabilities"""
        if self.model is None:
            logger.error("Model not trained yet")
            return np.array([])
        
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        else:
            logger.warning(f"{self.model_type} does not support predict_proba")
            return np.array([])
    
    def save_model(self, name: str):
        """Save model and configuration"""
        model_dir = Path('models')
        model_dir.mkdir(exist_ok=True)
        
        if self.model_type in ['lstm', 'gru', 'transformer']:
            # Save PyTorch model
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'config': self.config,
                'history': self.history,
                'class_weights': self.class_weights
            }, model_dir / f'{name}.pth')
        else:
            # Save traditional ML model
            joblib.dump(self.model, model_dir / f'{name}.pkl')
        
        # Save config separately
        with open(model_dir / f'{name}_config.json', 'w') as f:
            json.dump(self.config, f, indent=2)
        
        logger.info(f"Model saved as {name}")
    
    def load_model(self, name: str):
        """Load saved model"""
        model_path = Path('models') / f'{name}.pth'
        
        if model_path.exists() and self.model_type in ['lstm', 'gru', 'transformer']:
            checkpoint = torch.load(model_path, map_location=self.device)
            self.config = checkpoint['config']
            self.history = checkpoint['history']
            self.class_weights = checkpoint.get('class_weights')
            
            # Initialize model
            if self.model_type == 'lstm':
                self.model = LSTMModel(
                    input_size=self.config.get('input_size', 1),
                    hidden_size=self.config['hidden_size'],
                    num_layers=self.config['num_layers'],
                    num_classes=self.config['num_classes'],
                    dropout=self.config['dropout']
                )
            elif self.model_type == 'gru':
                self.model = GRUModel(
                    input_size=self.config.get('input_size', 1),
                    hidden_size=self.config['hidden_size'],
                    num_layers=self.config['num_layers'],
                    num_classes=self.config['num_classes'],
                    dropout=self.config['dropout']
                )
            elif self.model_type == 'transformer':
                self.model = TransformerModel(
                    input_size=self.config.get('input_size', 1),
                    d_model=self.config['hidden_size'],
                    nhead=4,
                    num_layers=self.config['num_layers'],
                    num_classes=self.config['num_classes'],
                    dropout=self.config['dropout']
                )
            
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model = self.model.to(self.device)
            logger.info(f"Loaded neural network model from {name}")
            
        elif Path('models') / f'{name}.pkl'.exists():
            # Load traditional ML model
            self.model = joblib.load(Path('models') / f'{name}.pkl')
            logger.info(f"Loaded traditional ML model from {name}")
        else:
            logger.error(f"Model file not found: {name}")


# ============================================
# Diagnostic Tools
# ============================================

class ModelDiagnostics:
    """Diagnostic tools for model evaluation"""
    
    @staticmethod
    def run_data_diagnostics(X: pd.DataFrame, y: pd.Series):
        """Run comprehensive data diagnostics"""
        logger.info("=" * 60)
        logger.info("DATA DIAGNOSTICS")
        logger.info("=" * 60)
        
        # Basic info
        logger.info(f"Total samples: {len(X)}")
        logger.info(f"Number of features: {X.shape[1]}")
        logger.info(f"Feature names: {list(X.columns)[:10]}...")
        
        # Check for NaN/Inf
        nan_count = X.isna().sum().sum()
        inf_count = np.isinf(X.values).sum()
        logger.info(f"NaN values in features: {nan_count}")
        logger.info(f"Inf values in features: {inf_count}")
        
        # Feature statistics
        logger.info("\nFeature Statistics:")
        logger.info(f"  Mean range: [{X.mean().min():.4f}, {X.mean().max():.4f}]")
        logger.info(f"  Std range: [{X.std().min():.4f}, {X.std().max():.4f}]")
        
        # Check constant features
        constant_features = X.columns[X.std() == 0]
        if len(constant_features) > 0:
            logger.warning(f"Constant features found: {list(constant_features)}")
        
        # Target distribution
        unique, counts = np.unique(y, return_counts=True)
        logger.info(f"\nTarget Distribution:")
        for cls, count in zip(unique, counts):
            percentage = count / len(y) * 100
            logger.info(f"  Class {cls}: {count} samples ({percentage:.1f}%)")
        
        # Check class imbalance
        if len(unique) > 1:
            max_count = max(counts)
            min_count = min(counts)
            imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
            if imbalance_ratio > 10:
                logger.warning(f"Severe class imbalance detected: ratio = {imbalance_ratio:.1f}")
        
        # Feature-target correlations
        logger.info("\nFeature-Target Correlations (top 10):")
        correlations = []
        for col in X.columns:
            try:
                corr = np.corrcoef(X[col], y)[0, 1]
                correlations.append((col, corr))
            except:
                pass
        
        correlations.sort(key=lambda x: abs(x[1]), reverse=True)
        for col, corr in correlations[:10]:
            logger.info(f"  {col}: {corr:.4f}")
        
        # Run baseline models
        logger.info("\n" + "=" * 60)
        logger.info("BASELINE MODEL PERFORMANCE")
        logger.info("=" * 60)
        
        from sklearn.dummy import DummyClassifier
        
        # Simple train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Most frequent baseline
        baseline_mf = DummyClassifier(strategy='most_frequent')
        baseline_mf.fit(X_train, y_train)
        mf_acc = baseline_mf.score(X_test, y_test)
        logger.info(f"Most Frequent Baseline Accuracy: {mf_acc:.4f}")
        
        # Stratified baseline
        baseline_strat = DummyClassifier(strategy='stratified')
        baseline_strat.fit(X_train, y_train)
        strat_acc = baseline_strat.score(X_test, y_test)
        logger.info(f"Stratified Baseline Accuracy: {strat_acc:.4f}")
        
        # Simple Decision Tree
        from sklearn.tree import DecisionTreeClassifier
        dt = DecisionTreeClassifier(max_depth=3, random_state=42)
        dt.fit(X_train, y_train)
        dt_acc = dt.score(X_test, y_test)
        logger.info(f"Simple Decision Tree Accuracy: {dt_acc:.4f}")
        
        # Check if model beats baseline
        if dt_acc > mf_acc:
            logger.info("✓ Data shows predictive potential (DT beats baseline)")
            return True
        else:
            logger.warning("⚠ Data may not be predictable (DT doesn't beat baseline)")
            return False
    
    @staticmethod
    def plot_training_history(trainer: ModelTrainer, save_path: str = None):
        """Plot training history for neural networks"""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            sns.set_style("whitegrid")
            
            history = trainer.history
            
            if not history['train_loss']:
                logger.warning("No training history to plot")
                return
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            
            # Plot loss
            axes[0].plot(history['train_loss'], label='Train Loss')
            if history['val_loss']:
                axes[0].plot(history['val_loss'], label='Val Loss')
            axes[0].set_xlabel('Epoch')
            axes[0].set_ylabel('Loss')
            axes[0].set_title(f'{trainer.model_type} Training Loss')
            axes[0].legend()
            axes[0].grid(True)
            
            # Plot accuracy
            axes[1].plot(history['train_acc'], label='Train Acc')
            if history['val_acc']:
                axes[1].plot(history['val_acc'], label='Val Acc')
            axes[1].set_xlabel('Epoch')
            axes[1].set_ylabel('Accuracy (%)')
            axes[1].set_title(f'{trainer.model_type} Training Accuracy')
            axes[1].legend()
            axes[1].grid(True)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=100, bbox_inches='tight')
                logger.info(f"Training history plot saved to {save_path}")
            plt.show()
            
        except ImportError:
            logger.warning("Matplotlib not installed. Skipping plots.")
    
    @staticmethod
    def plot_feature_importance(trainer: ModelTrainer, feature_names: List[str], 
                               top_n: int = 20, save_path: str = None):
        """Plot feature importance"""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            sns.set_style("whitegrid")
            
            if not hasattr(trainer.model, 'feature_importances_'):
                logger.warning("Model doesn't have feature importances")
                return
            
            importances = trainer.model.feature_importances_
            indices = np.argsort(importances)[-top_n:][::-1]
            
            plt.figure(figsize=(10, 6))
            plt.title(f"Feature Importance - {trainer.model_type}")
            plt.barh(range(top_n), importances[indices][:top_n][::-1])
            plt.yticks(range(top_n), [feature_names[i] for i in indices[:top_n][::-1]])
            plt.xlabel('Importance')
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=100, bbox_inches='tight')
                logger.info(f"Feature importance plot saved to {save_path}")
            plt.show()
            
        except ImportError:
            logger.warning("Matplotlib not installed. Skipping plots.")


# ============================================
# Main Execution
# ============================================

def main():
    """Main training pipeline"""
    logger.info("=" * 60)
    logger.info("VOL75 TRADING BOT - ML TRAINING PIPELINE")
    logger.info("=" * 60)
    
    # Step 1: Load your data
    logger.info("\nStep 1: Loading data...")
    
    # Replace this with your actual data loading code
    # Example: Load OHLCV data
    try:
        # Try to load from parquet
        df = pd.read_parquet('data/ohlcv_data.parquet')
    except:
        # Try CSV as fallback
        try:
            df = pd.read_csv('data/ohlcv_data.csv', index_col=0, parse_dates=True)
        except Exception as e:
            logger.error(f"Failed to load data: {e}")
            logger.info("Creating sample data for demonstration...")
            # Create sample data if no data file exists
            np.random.seed(42)
            dates = pd.date_range('2023-01-01', periods=1000, freq='5min')
            df = pd.DataFrame({
                'open': np.random.randn(1000).cumsum() + 100,
                'high': np.random.randn(1000).cumsum() + 101,
                'low': np.random.randn(1000).cumsum() + 99,
                'close': np.random.randn(1000).cumsum() + 100,
                'volume': np.random.randint(1000, 10000, 1000)
            }, index=dates)
    
    logger.info(f"Loaded data shape: {df.shape}")
    logger.info(f"Data columns: {list(df.columns)}")
    
    # Step 2: Feature Engineering
    logger.info("\nStep 2: Feature engineering...")
    feature_engineer = FeatureEngineer()
    df_features = feature_engineer.engineer_features(df)
    
    logger.info(f"Features after engineering: {df_features.shape[1]}")
    logger.info(f"Feature names: {list(df_features.columns)[:10]}...")
    
    # Step 3: Create Labels
    logger.info("\nStep 3: Creating labels...")
    labels = feature_engineer.create_labels(
        df, 
        horizon=3, 
        buy_threshold=0.015,  # 1.5%
        sell_threshold=-0.015  # -1.5%
    )
    
    # Align features with labels
    common_idx = df_features.index.intersection(labels.index)
    X = df_features.loc[common_idx]
    y = labels.loc[common_idx]
    
    logger.info(f"Final data shape: X={X.shape}, y={y.shape}")
    
    # Step 4: Data Preprocessing
    logger.info("\nStep 4: Data preprocessing...")
    preprocessor = DataPreprocessor()
    X_processed = preprocessor.preprocess_features(X)
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.prepare_data(
        X_processed, y, test_size=0.2, val_size=0.1
    )
    
    # Step 5: Run Diagnostics
    logger.info("\nStep 5: Running data diagnostics...")
    diagnostics = ModelDiagnostics()
    data_ok = diagnostics.run_data_diagnostics(X_train, y_train)
    
    if not data_ok:
        logger.warning("Data diagnostics suggest poor predictive potential.")
        logger.warning("Consider improving feature engineering or collecting more data.")
        response = input("Continue training anyway? (y/n): ")
        if response.lower() != 'y':
            logger.info("Training aborted.")
            return
    
    # Step 6: Train Models
    logger.info("\n" + "=" * 60)
    logger.info("MODEL TRAINING")
    logger.info("=" * 60)
    
    # Define models to train
    models_to_train = [
        ('lightgbm', {
            'n_estimators': 500,
            'learning_rate_boost': 0.05,
            'num_leaves': 31,
            'max_depth': 6,
            'reg_alpha': 0.1,
            'reg_lambda': 0.1,
            'min_child_samples': 10
        }),
        ('xgboost', {
            'n_estimators': 300,
            'learning_rate_boost': 0.05,
            'max_depth': 6,
            'subsample': 0.8,
            'colsample_bytree': 0.8
        }),
        ('rf', {
            'n_estimators': 200,
            'max_depth': 10,
            'class_weight': 'balanced'
        }),
        ('lstm', {
            'hidden_size': 32,
            'num_layers': 2,
            'sequence_length': 20,
            'batch_size': 16,
            'num_epochs': 50
        })
    ]
    
    results = {}
    best_model = None
    best_score = -1
    
    for model_type, config in models_to_train:
        logger.info(f"\nTraining {model_type.upper()}...")
        
        try:
            # Create trainer
            trainer = ModelTrainer(model_type, config)
            
            # Train model
            train_results = trainer.train(X_train, y_train, X_val, y_val)
            
            # Evaluate on test set
            test_metrics = trainer.evaluate(X_test, y_test)
            
            # Save results
            results[model_type] = {
                'train_results': train_results,
                'test_metrics': test_metrics,
                'trainer': trainer
            }
            
            logger.info(f"{model_type.upper()} Test Accuracy: {test_metrics.get('accuracy', 0):.4f}")
            
            # Track best model
            if test_metrics.get('accuracy', 0) > best_score:
                best_score = test_metrics.get('accuracy', 0)
                best_model = trainer
            
            # Save model
            trainer.save_model(f'vol75_{model_type}_v1')
            
            # Plot training history for neural networks
            if model_type in ['lstm', 'gru', 'transformer']:
                diagnostics.plot_training_history(
                    trainer, 
                    save_path=f'models/vol75_{model_type}_training.png'
                )
            
            # Plot feature importance for tree-based models
            if model_type in ['lightgbm', 'xgboost', 'rf']:
                diagnostics.plot_feature_importance(
                    trainer,
                    X_train.columns.tolist(),
                    save_path=f'models/vol75_{model_type}_importance.png'
                )
                
        except Exception as e:
            logger.error(f"Error training {model_type}: {e}")
            continue
    
    # Step 7: Summary Report
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING SUMMARY")
    logger.info("=" * 60)
    
    for model_type, result in results.items():
        metrics = result['test_metrics']
        logger.info(f"\n{model_type.upper()}:")
        logger.info(f"  Accuracy:  {metrics.get('accuracy', 0):.4f}")
        logger.info(f"  Precision: {metrics.get('precision', 0):.4f}")
        logger.info(f"  Recall:    {metrics.get('recall', 0):.4f}")
        logger.info(f"  F1 Score:  {metrics.get('f1', 0):.4f}")
        logger.info(f"  AUC-ROC:   {metrics.get('auc_roc', 0):.4f}")
    
    # Step 8: Save Best Model
    if best_model:
        logger.info(f"\nBest model: {best_model.model_type} with accuracy: {best_score:.4f}")
        best_model.save_model('vol75_best_model')
        logger.info("Best model saved as 'vol75_best_model'")
    
    # Step 9: Generate predictions
    logger.info("\n" + "=" * 60)
    logger.info("GENERATING PREDICTIONS")
    logger.info("=" * 60)
    
    if best_model:
        # Predict on test set
        predictions = best_model.predict(X_test)
        
        # Create prediction DataFrame
        pred_df = pd.DataFrame({
            'actual': y_test.values,
            'predicted': predictions,
            'timestamp': X_test.index
        }).set_index('timestamp')
        
        # Save predictions
        pred_df.to_csv('models/predictions.csv')
        logger.info(f"Predictions saved to 'models/predictions.csv'")
        
        # Calculate accuracy per class
        if len(np.unique(y_test)) > 1:
            for cls in np.unique(y_test):
                mask = y_test == cls
                if mask.any():
                    cls_acc = accuracy_score(y_test[mask], predictions[mask])
                    logger.info(f"  Class {cls} accuracy: {cls_acc:.4f}")
    
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE!")
    logger.info("=" * 60)


# ============================================
# Command Line Interface
# ============================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Vol75 Trading Bot ML Training')
    parser.add_argument('--model', type=str, default='all',
                       choices=['all', 'lightgbm', 'xgboost', 'rf', 'lstm', 'gru', 'transformer'],
                       help='Model type to train')
    parser.add_argument('--data', type=str, default='data/ohlcv_data.parquet',
                       help='Path to data file')
    parser.add_argument('--horizon', type=int, default=3,
                       help='Prediction horizon')
    parser.add_argument('--buy-threshold', type=float, default=0.015,
                       help='Buy threshold for labeling')
    parser.add_argument('--sell-threshold', type=float, default=-0.015,
                       help='Sell threshold for labeling')
    
    args = parser.parse_args()
    
    # You can modify main() to accept these arguments
    # For now, we'll just run the main function
    main()