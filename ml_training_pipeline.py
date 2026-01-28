"""
ML Training Pipeline for Vol75 Trading Bot
Supports multiple model types: LSTM, GRU, Transformer, XGBoost, LightGBM
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime, timedelta
import logging
from pathlib import Path
import json
import joblib
import os

# Deep Learning
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim

# Traditional ML
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb
import lightgbm as lgb

# Time series specific
from sklearn.model_selection import TimeSeriesSplit

logger = logging.getLogger(__name__)


# ============================================
# PyTorch Datasets
# ============================================
class TimeSeriesDataset(Dataset):
    """PyTorch dataset for time series data"""
    
    def __init__(self, features: np.ndarray, labels: np.ndarray, sequence_length: int = 60):
        """
        Args:
            features: Feature array (samples, features)
            labels: Label array (samples,)
            sequence_length: Length of sequences for RNN models
        """
        self.features = features
        self.labels = labels
        self.sequence_length = sequence_length
        
        # Ensure we have enough samples for at least one sequence
        if len(features) < sequence_length:
            logger.warning(f"Not enough samples for sequence length {sequence_length}. "
                          f"Available: {len(features)}, Required: {sequence_length}")
    
    def __len__(self):
        # Ensure we return at least 0
        return max(0, len(self.features) - self.sequence_length)
    
    def __getitem__(self, idx):
        # Get sequence
        X = self.features[idx:idx + self.sequence_length]
        y = self.labels[idx + self.sequence_length - 1]
        
        return torch.FloatTensor(X), torch.LongTensor([y])


# ============================================
# Neural Network Models
# ============================================

class LSTMModel(nn.Module):
    """LSTM model for time series classification"""
    
    def __init__(self, input_size: int, hidden_size: int = 128, 
                 num_layers: int = 2, num_classes: int = 3, dropout: float = 0.2):
        super(LSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes)
        )
    
    def forward(self, x):
        # x shape: (batch, seq_len, features)
        lstm_out, _ = self.lstm(x)
        
        # Take the last output
        last_output = lstm_out[:, -1, :]
        
        # Fully connected layers
        output = self.fc(last_output)
        
        return output


class GRUModel(nn.Module):
    """GRU model for time series classification"""
    
    def __init__(self, input_size: int, hidden_size: int = 128,
                 num_layers: int = 2, num_classes: int = 3, dropout: float = 0.2):
        super(GRUModel, self).__init__()
        
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Sequential(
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
    
    def __init__(self, input_size: int, d_model: int = 128, nhead: int = 8,
                 num_layers: int = 3, num_classes: int = 3, dropout: float = 0.2):
        super(TransformerModel, self).__init__()
        
        self.input_projection = nn.Linear(input_size, d_model)
        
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
        
        # Transformer encoding
        transformer_out = self.transformer(x)
        
        # Global average pooling
        pooled = transformer_out.mean(dim=1)
        
        # Classification
        output = self.fc(pooled)
        
        return output


# ============================================
# Training Pipeline
# ============================================

class ModelTrainer:
    """Unified training pipeline for all models"""
    
    def __init__(self, model_type: str = 'lstm', config: Dict = None):
        """
        Args:
            model_type: 'lstm', 'gru', 'transformer', 'xgboost', 'lightgbm', 'rf'
            config: Model configuration (will override defaults)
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
        
        # Create models directory if it doesn't exist
        Path('models').mkdir(exist_ok=True)
        
        logger.info(f"Initialized {model_type} trainer on {self.device}")
    
    def _get_default_config(self) -> Dict:
        """Get default configuration optimized for small datasets"""
        return {
            # Neural network configs
            'hidden_size': 64,           # Reduced for small datasets
            'num_layers': 1,             # Reduced for small datasets
            'dropout': 0.2,
            'sequence_length': 10,       # Reduced for small datasets
            'batch_size': 16,            # Reduced for small datasets
            'learning_rate': 0.001,
            'num_epochs': 30,            # Reduced for quick training
            'early_stopping_patience': 10,
            
            # Traditional ML configs
            'n_estimators': 100,
            'max_depth': 6,              # Reduced for small datasets
            'learning_rate_boost': 0.1,
            
            # General
            'num_classes': 3,
            'test_size': 0.15,
            'val_size': 0.15
        }
    
    def prepare_data(self, X: pd.DataFrame, y: pd.Series) -> Tuple:
        """Prepare data for training with sequence length consideration"""
        n_samples = len(X)
        sequence_length = self.config['sequence_length']
        
        # Ensure we have enough samples for sequences
        min_required = sequence_length * 3  # At least one sequence per split
        
        if n_samples < min_required:
            logger.warning(f"Insufficient samples for sequence length {sequence_length}. "
                          f"Need at least {min_required}, have {n_samples}")
            
            # Adjust sequence length if possible
            if n_samples >= 30:  # Minimum for reasonable training
                new_seq_len = max(5, n_samples // 6)  # Use smaller sequence length
                logger.info(f"Adjusting sequence length from {sequence_length} to {new_seq_len}")
                self.config['sequence_length'] = new_seq_len
                sequence_length = new_seq_len
                min_required = sequence_length * 3
            else:
                raise ValueError(f"Insufficient data. Need at least {min_required} samples, have {n_samples}")
        
        # Calculate split points ensuring each split has at least sequence_length samples
        train_ratio = 0.7
        val_ratio = 0.15
        test_ratio = 0.15
        
        train_end = int(n_samples * train_ratio)
        val_end = int(n_samples * (train_ratio + val_ratio))
        
        # Ensure each split has at least sequence_length samples
        if train_end < sequence_length:
            train_end = sequence_length
        if val_end - train_end < sequence_length:
            val_end = train_end + sequence_length
        if n_samples - val_end < sequence_length:
            val_end = n_samples - sequence_length
        
        # Ensure train_end < val_end < n_samples
        val_end = max(val_end, train_end + sequence_length)
        val_end = min(val_end, n_samples - sequence_length)
        
        X_train = X.iloc[:train_end].values
        y_train = y.iloc[:train_end].values
        
        X_val = X.iloc[train_end:val_end].values
        y_val = y.iloc[train_end:val_end].values
        
        X_test = X.iloc[val_end:].values
        y_test = y.iloc[val_end:].values
        
        logger.info(f"Train: {len(X_train)} samples ({len(X_train) - sequence_length + 1} sequences)")
        logger.info(f"Val: {len(X_val)} samples ({max(0, len(X_val) - sequence_length + 1)} sequences)")
        logger.info(f"Test: {len(X_test)} samples ({max(0, len(X_test) - sequence_length + 1)} sequences)")
        
        # Warn if any split is too small
        if len(X_val) < sequence_length:
            logger.warning(f"Validation set too small for sequence length {sequence_length}. "
                          f"Consider reducing sequence_length.")
        if len(X_test) < sequence_length:
            logger.warning(f"Test set too small for sequence length {sequence_length}. "
                          f"Consider reducing sequence_length.")
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
    
    def train(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Train model"""
        # Prepare data
        train_data, val_data, test_data = self.prepare_data(X, y)
        
        if self.model_type in ['lstm', 'gru', 'transformer']:
            return self._train_neural_network(train_data, val_data, test_data, X.shape[1])
        else:
            return self._train_traditional_ml(train_data, val_data, test_data)
    
    def _train_neural_network(self, train_data, val_data, test_data, input_size) -> Dict:
        """Train neural network models"""
        X_train, y_train = train_data
        X_val, y_val = val_data
        X_test, y_test = test_data
        
        # Check if we have any validation sequences
        val_sequences = max(0, len(X_val) - self.config['sequence_length'] + 1)
        if val_sequences == 0:
            logger.warning("No validation sequences available. Skipping validation during training.")
            use_validation = False
        else:
            use_validation = True
        
        # Create datasets
        train_dataset = TimeSeriesDataset(X_train, y_train, self.config['sequence_length'])
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.config['batch_size'],
            shuffle=True
        )
        
        if use_validation:
            val_dataset = TimeSeriesDataset(X_val, y_val, self.config['sequence_length'])
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.config['batch_size'],
                shuffle=False
            )
        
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
                nhead=8,
                num_layers=self.config['num_layers'],
                num_classes=self.config['num_classes'],
                dropout=self.config['dropout']
            )
        
        self.model = self.model.to(self.device)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.config['learning_rate'])
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5)
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.config['num_epochs']):
            # Training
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
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += y_batch.size(0)
                train_correct += predicted.eq(y_batch).sum().item()
            
            # Validation if available
            if use_validation:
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
                
                avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
                val_acc = 100. * val_correct / val_total if val_total > 0 else 0
            else:
                avg_val_loss = 0
                val_acc = 0
            
            # Calculate metrics
            avg_train_loss = train_loss / len(train_loader)
            train_acc = 100. * train_correct / train_total
            
            # Update history
            self.history['train_loss'].append(avg_train_loss)
            self.history['val_loss'].append(avg_val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            
            # Learning rate scheduling
            if use_validation:
                scheduler.step(avg_val_loss)
            
            logger.info(
                f"Epoch {epoch+1}/{self.config['num_epochs']} - "
                f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}% - "
                f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%"
            )
            
            # Early stopping if validation is available
            if use_validation:
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    patience_counter = 0
                    self._save_checkpoint('best_model.pth')
                else:
                    patience_counter += 1
                    if patience_counter >= self.config['early_stopping_patience']:
                        logger.info(f"Early stopping triggered at epoch {epoch+1}")
                        break
            else:
                # Save checkpoint every 5 epochs if no validation
                if (epoch + 1) % 5 == 0:
                    self._save_checkpoint(f'checkpoint_epoch_{epoch+1}.pth')
        
        # Load best model if validation was used
        if use_validation:
            self._load_checkpoint('best_model.pth')
        
        # Evaluate on test set
        test_metrics = self._evaluate_neural_network(test_data, X_test.shape[1])
        
        return {
            'model_type': self.model_type,
            'history': self.history,
            'test_metrics': test_metrics
        }
    
    def _train_traditional_ml(self, train_data, val_data, test_data) -> Dict:
        """Train traditional ML models"""
        X_train, y_train = train_data
        X_test, y_test = test_data
        
        if self.model_type == 'xgboost':
            self.model = xgb.XGBClassifier(
                n_estimators=self.config['n_estimators'],
                max_depth=self.config['max_depth'],
                learning_rate=self.config['learning_rate_boost'],
                use_label_encoder=False,
                eval_metric='mlogloss',
                random_state=42
            )
        elif self.model_type == 'lightgbm':
            self.model = lgb.LGBMClassifier(
                n_estimators=self.config['n_estimators'],
                max_depth=self.config['max_depth'],
                learning_rate=self.config['learning_rate_boost'],
                random_state=42
            )
        elif self.model_type == 'rf':
            self.model = RandomForestClassifier(
                n_estimators=self.config['n_estimators'],
                max_depth=self.config['max_depth'],
                random_state=42
            )
        
        # Train
        logger.info("Training traditional ML model...")
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0)
        }
        
        logger.info(f"Test Metrics: {metrics}")
        
        return {
            'model_type': self.model_type,
            'test_metrics': metrics,
            'classification_report': classification_report(y_test, y_pred, zero_division=0)
        }
    
    def _evaluate_neural_network(self, test_data, input_size) -> Dict:
        """Evaluate neural network on test set"""
        X_test, y_test = test_data
        
        test_dataset = TimeSeriesDataset(X_test, y_test, self.config['sequence_length'])
        test_loader = DataLoader(test_dataset, batch_size=self.config['batch_size'], shuffle=False)
        
        # Check if test set has any sequences
        if len(test_dataset) == 0:
            logger.warning("Test set has no sequences for evaluation.")
            return {
                'accuracy': 0,
                'precision': 0,
                'recall': 0,
                'f1': 0
            }
        
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device).squeeze()
                
                outputs = self.model(X_batch)
                _, predicted = outputs.max(1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(y_batch.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        metrics = {
            'accuracy': accuracy_score(all_labels, all_preds),
            'precision': precision_score(all_labels, all_preds, average='weighted', zero_division=0),
            'recall': recall_score(all_labels, all_preds, average='weighted', zero_division=0),
            'f1': f1_score(all_labels, all_preds, average='weighted', zero_division=0)
        }
        
        return metrics
    
    def _save_checkpoint(self, filename: str):
        """Save model checkpoint"""
        Path('models').mkdir(exist_ok=True)
        if hasattr(self.model, 'state_dict'):  # Neural network
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'config': self.config
            }, f'models/{filename}')
        else:  # Traditional ML
            joblib.dump(self.model, f'models/{filename}')
    
    def _load_checkpoint(self, filename: str):
        """Load model checkpoint"""
        if hasattr(self.model, 'state_dict'):  # Neural network
            checkpoint = torch.load(f'models/{filename}', map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
    
    def save_model(self, name: str):
        """Save final model"""
        self._save_checkpoint(f'{name}.pth' if self.model_type in ['lstm', 'gru', 'transformer'] else f'{name}.pkl')
        
        # Save config
        with open(f'models/{name}_config.json', 'w') as f:
            json.dump(self.config, f, indent=2)
        
        logger.info(f"Model saved as {name}")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        if hasattr(self.model, 'predict'):  # Traditional ML
            return self.model.predict(X)
        else:  # Neural network
            self.model.eval()
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X).unsqueeze(0).to(self.device)
                outputs = self.model(X_tensor)
                _, predicted = outputs.max(1)
                return predicted.cpu().numpy()


# Example usage
if __name__ == "__main__":
    # Load prepared features and labels
    X = pd.read_parquet('data/features_train.parquet')
    y = pd.read_parquet('data/labels_train.parquet')['label']
    
    # Train LSTM with appropriate config for small dataset
    lstm_trainer = ModelTrainer('lstm', config={
        'hidden_size': 32,
        'num_layers': 1,
        'num_epochs': 20,
        'batch_size': 8,
        'sequence_length': 5,
    })
    
    results = lstm_trainer.train(X, y)
    lstm_trainer.save_model('vol75_lstm')
    
    print(f"Test Metrics: {results['test_metrics']}")
    
    # Also try a traditional ML model which works better with small datasets
    print("\nTrying XGBoost model...")
    xgb_trainer = ModelTrainer('xgboost', config={
        'n_estimators': 50,
        'max_depth': 4,
    })
    
    xgb_results = xgb_trainer.train(X, y)
    xgb_trainer.save_model('vol75_xgboost')
    
    print(f"XGBoost Test Metrics: {xgb_results['test_metrics']}")