# ml_deployment.py - Fixed version

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
import joblib
import json
from pathlib import Path
import logging
from datetime import datetime, timedelta
import asyncio

# Import from your training pipeline
from ml_training_pipeline import LSTMModel, GRUModel, TransformerModel

logger = logging.getLogger(__name__)


class ModelInference:
    def __init__(self, model_path: str, feature_config_path: str, scaler_path: str):
        self.model_path = model_path
        self.feature_config_path = feature_config_path
        self.scaler_path = scaler_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load components
        self.model = self._load_model()
        self.scaler = self._load_scaler()
        self.feature_config = self._load_feature_config()
        
        # Determine sequence length
        if hasattr(self.model, 'config') and 'sequence_length' in self.model.config:
            self.sequence_length = self.model.config['sequence_length']
        elif 'sequence_length' in self.feature_config:
            self.sequence_length = self.feature_config['sequence_length']
        else:
            self.sequence_length = 30  # Default fallback
        
        logger.info(f"Initialized inference engine with sequence_length={self.sequence_length}")
    
    def _load_model(self):
        """Load model from file"""
        model_path = Path(self.model_path)
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Check file extension to determine model type
        if model_path.suffix == '.pth' or model_path.suffix == '.pt':
            return self._load_pytorch_model()
        elif model_path.suffix == '.pkl':
            return self._load_sklearn_model()
        else:
            raise ValueError(f"Unsupported model format: {model_path.suffix}")
    
    def _load_pytorch_model(self):
        """Load PyTorch model"""
        try:
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            # Check checkpoint structure
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                # This is a saved checkpoint from ModelTrainer
                model_config = checkpoint.get('config', {})
                
                # Try to determine model type from config or filename
                model_type = model_config.get('model_type', 'lstm')
                if 'lstm' in str(self.model_path).lower():
                    model_type = 'lstm'
                elif 'gru' in str(self.model_path).lower():
                    model_type = 'gru'
                elif 'transformer' in str(self.model_path).lower():
                    model_type = 'transformer'
                
                # Get input size (number of features)
                if 'input_size' in model_config:
                    input_size = model_config['input_size']
                    logger.info(f"Using input_size from checkpoint config: {input_size}")
                else:
                    try:
                        with open(self.feature_config_path, 'r') as f:
                            fc = json.load(f)
                        
                        if 'feature_columns' in fc and fc['feature_columns']:
                            input_size = len(fc['feature_columns'])
                            logger.info(f"Loaded input_size from feature_columns: {input_size}")
                        else:
                            raise ValueError(
                                "input_size not found in checkpoint config AND feature_config. "
                                "Cannot safely load model."
                            )
                    except Exception as e:
                        input_size = 128
                        logger.error(f"Failed to read config: {e} → using estimate {input_size}")
                
                # Initialize model based on type
                if model_type == 'lstm':
                    model = LSTMModel(
                        input_size=input_size,
                        hidden_size=model_config.get('hidden_size', 64),
                        num_layers=model_config.get('num_layers', 1),
                        num_classes=model_config.get('num_classes', 3),
                        dropout=model_config.get('dropout', 0.2)
                    )
                elif model_type == 'gru':
                    model = GRUModel(
                        input_size=input_size,
                        hidden_size=model_config.get('hidden_size', 64),
                        num_layers=model_config.get('num_layers', 1),
                        num_classes=model_config.get('num_classes', 3),
                        dropout=model_config.get('dropout', 0.2)
                    )
                elif model_type == 'transformer':
                    model = TransformerModel(
                        input_size=input_size,
                        d_model=model_config.get('d_model', 64),
                        nhead=8,
                        num_layers=model_config.get('num_layers', 1),
                        num_classes=model_config.get('num_classes', 3),
                        dropout=model_config.get('dropout', 0.2)
                    )
                else:
                    raise ValueError(f"Unknown model type: {model_type}")
                
                # Load state dict
                model.load_state_dict(checkpoint['model_state_dict'])
                
            else:
                # Assume the saved file is the model itself
                model = checkpoint
            
            model.to(self.device)
            model.eval()
            
            # Attach config to model for easy access
            if isinstance(checkpoint, dict) and 'config' in checkpoint:
                model.config = checkpoint['config']
            
            logger.info(f"Loaded PyTorch model from {self.model_path}")
            return model
            
        except Exception as e:
            logger.error(f"Failed to load PyTorch model: {e}")
            raise
    
    def _load_sklearn_model(self):
        """Load sklearn model"""
        try:
            model = joblib.load(self.model_path)
            logger.info(f"Loaded sklearn model from {self.model_path}")
            return model
        except Exception as e:
            logger.error(f"Failed to load sklearn model: {e}")
            raise
    
    def _load_scaler(self):
        """Load scaler"""
        try:
            scaler = joblib.load(self.scaler_path)
            logger.info(f"Loaded scaler from {self.scaler_path}")
            return scaler
        except Exception as e:
            logger.error(f"Failed to load scaler: {e}")
            raise
    
    def _load_feature_config(self):
        """Load feature configuration"""
        try:
            with open(self.feature_config_path, 'r') as f:
                config = json.load(f)
            logger.info(f"Loaded feature config from {self.feature_config_path}")
            return config
        except Exception as e:
            logger.error(f"Failed to load feature config: {e}")
            # Return default config
            return {
                'feature_columns': [],
                'sequence_length': self.sequence_length
            }
    
    def prepare_features(self, candles: pd.DataFrame) -> np.ndarray:
        """Prepare features from raw candles"""
        from ml_feature_engineering import FeatureEngineering  # Import the class
        
        try:
            # Create FeatureEngineering instance with the saved scaler
            feature_eng = FeatureEngineering(scaler=self.scaler)
            
            # Create features (this will use the same scaler)
            features_df = feature_eng.create_features(candles, fit_scaler=False)
            
            # Ensure we have the right columns
            if self.feature_config and 'feature_columns' in self.feature_config:
                expected_columns = self.feature_config['feature_columns']
                # Select only the columns we need
                for col in expected_columns:
                    if col not in features_df.columns:
                        features_df[col] = 0  # Add missing columns with zeros
                features_df = features_df[expected_columns]
            
            # Convert to numpy array
            features = features_df.values
            
            # Handle sequence preparation for neural networks
            if hasattr(self.model, 'forward'):  # PyTorch model
                if len(features) < self.sequence_length:
                    # Pad if not enough data
                    padding = np.zeros((self.sequence_length - len(features), features.shape[1]))
                    features = np.vstack([padding, features])
                
                # Take the last sequence_length samples
                features = features[-self.sequence_length:]
                
                # Reshape for model: (1, seq_len, n_features)
                features = features.reshape(1, self.sequence_length, -1)
            
            return features
        
        except Exception as e:
            logger.error(f"Failed to prepare features: {e}")
            # Fallback to basic features if the feature engineering fails
            return self._prepare_basic_features(candles)
    
    def _prepare_basic_features(self, candles: pd.DataFrame) -> np.ndarray:
        """Fallback method to prepare basic features"""
        try:
            # Basic OHLC features
            features = candles[['open', 'high', 'low', 'close']].values
            
            # Add simple technical indicators
            close_prices = candles['close'].values
            
            # Simple moving averages
            if len(close_prices) >= 5:
                sma5 = np.convolve(close_prices, np.ones(5)/5, mode='valid')
                features = features[-len(sma5):]  # Align shapes
                features = np.hstack([features, sma5.reshape(-1, 1)])
            
            # Reshape for model if needed
            if hasattr(self.model, 'forward') and len(features) >= self.sequence_length:
                features = features[-self.sequence_length:]
                features = features.reshape(1, self.sequence_length, -1)
            
            return features
        
        except Exception as e:
            logger.error(f"Failed to prepare basic features: {e}")
            # Return zeros if everything fails
            if hasattr(self.model, 'forward'):
                return np.zeros((1, self.sequence_length, 4))
            else:
                return np.zeros((1, 4))
    
    def predict(self, features: np.ndarray) -> Tuple[int, np.ndarray]:
        """Make prediction on prepared features"""
        try:
            if hasattr(self.model, 'predict'):  # sklearn model
                # For sklearn models, features should be 2D: (n_samples, n_features)
                if len(features.shape) == 3:
                    features = features.reshape(features.shape[0], -1)
                
                prediction = self.model.predict(features)[0]
                probabilities = self.model.predict_proba(features)[0]
                
            else:  # PyTorch model
                # Convert to tensor
                features_tensor = torch.FloatTensor(features).to(self.device)
                
                # Predict
                with torch.no_grad():
                    output = self.model(features_tensor)
                    probabilities = torch.softmax(output, dim=1).cpu().numpy()[0]
                    prediction = np.argmax(probabilities)
            
            return int(prediction), probabilities
            
        except Exception as e:
            logger.error(f"Failed to make prediction: {e}")
            raise


# Backtest Engine
class BacktestEngine:
    def __init__(self, model_path: str, feature_config_path: str, scaler_path: str,
                 initial_balance: float = 10000, risk_per_trade: float = 0.02,
                 stop_loss_pct: float = 0.02, take_profit_pct: float = 0.04):
        """
        Initialize backtest engine
        
        Args:
            model_path: Path to trained model
            feature_config_path: Path to feature configuration
            scaler_path: Path to scaler
            initial_balance: Starting balance
            risk_per_trade: Risk per trade as percentage of account
            stop_loss_pct: Stop loss percentage
            take_profit_pct: Take profit percentage
        """
        logger.info("Initializing backtest engine...")
        
        # Initialize inference engine
        self.inference_engine = ModelInference(model_path, feature_config_path, scaler_path)
        
        # Trading parameters
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.risk_per_trade = risk_per_trade
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        
        # Track trades
        self.trades = []
        self.equity_curve = []
        
        logger.info(f"Backtest engine initialized with balance: ${initial_balance}")
    
    async def run_backtest(self, candles: pd.DataFrame) -> Dict:
        """Run backtest on historical data"""
        logger.info(f"Running backtest on {len(candles)} candles")
        
        # Reset state
        self.balance = self.initial_balance
        self.trades = []
        self.equity_curve = []
        
        position = None
        entry_price = 0
        
        # Sort by time
        candles = candles.sort_index()
        
        # Backtest loop
        if len(candles) <= self.inference_engine.sequence_length:
            raise ValueError(
                f"Not enough candles ({len(candles)}) "
                f"for sequence_length={self.inference_engine.sequence_length}"
            )
        
        for i in range(len(candles)):
            # Get current candle
            current_candle = candles.iloc[i]
            current_time = candles.index[i]
            
            # Get lookback window for features
            lookback_start = max(0, i - self.inference_engine.sequence_length)
            lookback_candles = candles.iloc[lookback_start:i+1]
            
            try:
                # Prepare features
                features = self.inference_engine.prepare_features(lookback_candles)
                
                # Make prediction
                prediction, probabilities = self.inference_engine.predict(features)
                
                # Trading logic
                if position is None:
                    # No position, check for entry signal
                    if prediction == 2:  # BUY signal (assuming 2=buy, 0=sell, 1=hold)
                        # Enter long position
                        position = 'LONG'
                        entry_price = current_candle['close']
                        position_size = self._calculate_position_size(entry_price)
                        
                        # Calculate stop loss and take profit
                        stop_loss = entry_price * (1 - self.stop_loss_pct)
                        take_profit = entry_price * (1 + self.take_profit_pct)
                        
                        trade = {
                            'entry_time': current_time,
                            'entry_price': entry_price,
                            'position': position,
                            'size': position_size,
                            'stop_loss': stop_loss,
                            'take_profit': take_profit
                        }
                        self.trades.append(trade)
                        logger.info(f"ENTER LONG at {entry_price:.2f}, SL: {stop_loss:.2f}, TP: {take_profit:.2f}")
                        
                    elif prediction == 0:  # SELL signal
                        # Enter short position
                        position = 'SHORT'
                        entry_price = current_candle['close']
                        position_size = self._calculate_position_size(entry_price)
                        
                        # Calculate stop loss and take profit
                        stop_loss = entry_price * (1 + self.stop_loss_pct)
                        take_profit = entry_price * (1 - self.take_profit_pct)
                        
                        trade = {
                            'entry_time': current_time,
                            'entry_price': entry_price,
                            'position': position,
                            'size': position_size,
                            'stop_loss': stop_loss,
                            'take_profit': take_profit
                        }
                        self.trades.append(trade)
                        logger.info(f"ENTER SHORT at {entry_price:.2f}, SL: {stop_loss:.2f}, TP: {take_profit:.2f}")
                
                else:
                    # We have a position, check for exit
                    current_price = current_candle['close']
                    
                    # Check stop loss
                    if position == 'LONG':
                        if current_price <= self.trades[-1]['stop_loss']:
                            # Stop loss hit
                            self._exit_trade(current_time, current_price, 'STOP_LOSS')
                            position = None
                        elif current_price >= self.trades[-1]['take_profit']:
                            # Take profit hit
                            self._exit_trade(current_time, current_price, 'TAKE_PROFIT')
                            position = None
                        elif prediction == 0:  # SELL signal
                            # Exit signal
                            self._exit_trade(current_time, current_price, 'SIGNAL_EXIT')
                            position = None
                    
                    elif position == 'SHORT':
                        if current_price >= self.trades[-1]['stop_loss']:
                            # Stop loss hit
                            self._exit_trade(current_time, current_price, 'STOP_LOSS')
                            position = None
                        elif current_price <= self.trades[-1]['take_profit']:
                            # Take profit hit
                            self._exit_trade(current_time, current_price, 'TAKE_PROFIT')
                            position = None
                        elif prediction == 2:  # BUY signal
                            # Exit signal
                            self._exit_trade(current_time, current_price, 'SIGNAL_EXIT')
                            position = None
            
            except Exception as e:
                logger.error(f"Error at step {i}: {e}")
                continue
            
            # Update equity curve
            self.equity_curve.append(self.balance)
        
        # Close any open position at the end
        if position is not None:
            last_price = candles.iloc[-1]['close']
            self._exit_trade(candles.index[-1], last_price, 'END_OF_DATA')
        
        # Calculate metrics
        metrics = self._calculate_metrics()
        
        return {
            'initial_balance': self.initial_balance,
            'final_balance': self.balance,
            'total_return': ((self.balance / self.initial_balance) - 1) * 100,
            'total_trades': len(self.trades),
            'winning_trades': sum(1 for t in self.trades if t.get('profit', 0) > 0),
            'losing_trades': sum(1 for t in self.trades if t.get('profit', 0) <= 0),
            'metrics': metrics,
            'trades': self.trades,
            'equity_curve': self.equity_curve
        }
    
    def _calculate_position_size(self, entry_price: float) -> float:
        """Calculate position size based on risk"""
        risk_amount = self.balance * self.risk_per_trade
        position_size = risk_amount / (entry_price * self.stop_loss_pct)
        return position_size
    
    def _exit_trade(self, exit_time, exit_price: float, exit_reason: str):
        """Exit current trade"""
        if not self.trades:
            return
        
        trade = self.trades[-1]
        if 'exit_time' in trade:  # Already exited
            return
        
        entry_price = trade['entry_price']
        position = trade['position']
        size = trade['size']
        
        # Calculate profit
        if position == 'LONG':
            profit = (exit_price - entry_price) * size
        else:  # SHORT
            profit = (entry_price - exit_price) * size
        
        # Update balance
        self.balance += profit
        
        # Update trade record
        trade['exit_time'] = exit_time
        trade['exit_price'] = exit_price
        trade['profit'] = profit
        trade['exit_reason'] = exit_reason
        trade['balance_after'] = self.balance
        
        logger.info(f"EXIT {position} at {exit_price:.2f}, Profit: ${profit:.2f}, Reason: {exit_reason}")
    
    def _calculate_metrics(self) -> Dict:
        """Calculate backtest metrics"""
        if not self.trades:
            return {}
        
        profits = [t.get('profit', 0) for t in self.trades]
        winning_profits = [p for p in profits if p > 0]
        losing_profits = [p for p in profits if p <= 0]
        
        total_profit = sum(profits)
        win_rate = len(winning_profits) / len(profits) * 100 if profits else 0
        avg_win = np.mean(winning_profits) if winning_profits else 0
        avg_loss = np.mean(losing_profits) if losing_profits else 0
        profit_factor = abs(sum(winning_profits) / sum(losing_profits)) if sum(losing_profits) != 0 else float('inf')
        
        # Max drawdown
        equity = np.array(self.equity_curve)
        running_max = np.maximum.accumulate(equity)
        drawdowns = (equity - running_max) / running_max * 100
        max_drawdown = np.min(drawdowns) if len(drawdowns) > 0 else 0
        
        return {
            'total_profit': total_profit,
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': self._calculate_sharpe_ratio(profits) if profits else 0
        }
    
    def _calculate_sharpe_ratio(self, returns: List[float], risk_free_rate: float = 0.02) -> float:
        """Calculate Sharpe ratio"""
        if not returns:
            return 0
        
        returns_array = np.array(returns)
        excess_returns = returns_array - risk_free_rate / 252  # Daily risk-free rate
        std_dev = np.std(excess_returns)
        
        if std_dev == 0:
            return 0
        
        sharpe = np.mean(excess_returns) / std_dev * np.sqrt(252)
        return sharpe
    
    def print_results(self, results: Dict):
        """Print backtest results"""
        print("\n" + "=" * 60)
        print("BACKTEST RESULTS")
        print("=" * 60)
        
        metrics = results['metrics']
        
        print(f"\nAccount Summary:")
        print(f"  Initial Balance: ${results['initial_balance']:.2f}")
        print(f"  Final Balance:   ${results['final_balance']:.2f}")
        print(f"  Total Return:    {results['total_return']:.2f}%")
        
        print(f"\nTrade Summary:")
        print(f"  Total Trades:    {results['total_trades']}")
        print(f"  Winning Trades:  {results['winning_trades']}")
        print(f"  Losing Trades:   {results['losing_trades']}")
        print(f"  Win Rate:        {metrics.get('win_rate', 0):.2f}%")
        
        print(f"\nPerformance Metrics:")
        print(f"  Total Profit:    ${metrics.get('total_profit', 0):.2f}")
        print(f"  Avg Win:         ${metrics.get('avg_win', 0):.2f}")
        print(f"  Avg Loss:        ${metrics.get('avg_loss', 0):.2f}")
        print(f"  Profit Factor:   {metrics.get('profit_factor', 0):.2f}")
        print(f"  Max Drawdown:    {metrics.get('max_drawdown', 0):.2f}%")
        print(f"  Sharpe Ratio:    {metrics.get('sharpe_ratio', 0):.2f}")
        
        print("\n" + "=" * 60)


# Live Trading Orchestrator (real-time mode)
class LiveTradingOrchestrator:
    def __init__(
        self,
        model_path: str,
        feature_config_path: str,
        scaler_path: str,
        api_client,                   # e.g. your DerivAPI or websocket wrapper
        symbol: str = "R_75",         # Volatility 75 Index
        dry_run: bool = True,         # set to False only when you're ready for real money
        risk_per_trade: float = 0.01,
        stop_loss_pct: float = 0.015,
        take_profit_pct: float = 0.035,
    ):
        self.inference = ModelInference(model_path, feature_config_path, scaler_path)
        self.api = api_client
        self.symbol = symbol
        self.dry_run = dry_run
        
        self.risk_per_trade = risk_per_trade
        self.sl_pct = stop_loss_pct
        self.tp_pct = take_profit_pct
        
        # State
        self.current_position = None      # None | {'type': 'LONG'/'SHORT', 'entry_price': float, ...}
        self.recent_candles = []          # list or deque — keep last N candles
        self.sequence_length = self.inference.sequence_length
        
        logger.info(f"LiveTradingOrchestrator initialized (dry_run={dry_run}) → {symbol}")
    
    async def on_new_candle(self, candle: dict):
        """Called by websocket / timer when new candle arrives"""
        # candle example: {'epoch': ts, 'open':..., 'high':..., 'low':..., 'close':..., 'volume':...}
        
        # Convert to DataFrame row if needed
        candle_df = pd.DataFrame([{
            'timestamp': pd.to_datetime(candle['epoch'], unit='s'),
            'open': candle['open'],
            'high': candle['high'],
            'low': candle['low'],
            'close': candle['close'],
            'volume': candle.get('volume', 0)
        }])
        
        self.recent_candles.append(candle_df)
        if len(self.recent_candles) > self.sequence_length * 2:  # safety margin
            self.recent_candles = self.recent_candles[-self.sequence_length * 2:]
        
        # Only trade when we have enough history
        if len(self.recent_candles) < self.sequence_length:
            logger.debug("Not enough candles yet")
            return
        
        # Prepare features from last N candles
        window = pd.concat(self.recent_candles[-self.sequence_length:])
        try:
            features = self.inference.prepare_features(window)
            pred_class, probs = self.inference.predict(features)
            
            current_price = candle['close']
            confidence = max(probs)
            
            logger.info(f"[{self.symbol}] Pred: {pred_class}  probs={probs.round(3)}  price={current_price:.2f}")
            
            await self._execute_trading_logic(pred_class, current_price, confidence)
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
    
    async def _execute_trading_logic(self, signal: int, price: float, confidence: float):
        MIN_CONFIDENCE = 0.45   # tune this
        
        if self.current_position is None:
            if confidence < MIN_CONFIDENCE:
                return
                
            if signal == 2:  # BUY / LONG
                await self._open_position('LONG', price)
            elif signal == 0:  # SELL / SHORT
                await self._open_position('SHORT', price)
                
        else:
            # Check exit conditions
            pos = self.current_position
            if pos['type'] == 'LONG':
                if price <= pos['stop_loss'] or price >= pos['take_profit'] or signal == 0:
                    await self._close_position(price, "SL/TP/Signal")
            elif pos['type'] == 'SHORT':
                if price >= pos['stop_loss'] or price <= pos['take_profit'] or signal == 2:
                    await self._close_position(price, "SL/TP/Signal")
    
    async def _open_position(self, direction: str, price: float):
        # Very simplified — replace with real API call
        size = 0.01  # contract size — customize
        
        if self.dry_run:
            logger.warning(f"DRY RUN → OPEN {direction} @ {price:.2f}  size={size}")
        else:
            # await self.api.buy() / sell()  ← your real order placement
            logger.info(f"REAL ORDER → OPEN {direction} @ {price:.2f}")
        
        sl = price * (1 - self.sl_pct) if direction == 'LONG' else price * (1 + self.sl_pct)
        tp = price * (1 + self.tp_pct) if direction == 'LONG' else price * (1 - self.tp_pct)
        
        self.current_position = {
            'type': direction,
            'entry_price': price,
            'size': size,
            'stop_loss': sl,
            'take_profit': tp,
            'open_time': datetime.now()
        }
    
    async def _close_position(self, price: float, reason: str):
        if not self.current_position:
            return
            
        pos = self.current_position
        if self.dry_run:
            pnl = (price - pos['entry_price']) * pos['size'] if pos['type'] == 'LONG' else \
                  (pos['entry_price'] - price) * pos['size']
            logger.warning(f"DRY RUN → CLOSE {pos['type']} @ {price:.2f}  PnL ≈ {pnl:.2f}  ({reason})")
        else:
            # await self.api.close()  ← real close call
            logger.info(f"REAL CLOSE {pos['type']} @ {price:.2f}  ({reason})")
        
        self.current_position = None
    
    async def start(self):
        """Start listening to live feed — implement according to your API"""
        logger.info("Starting live trading loop...")
        # Example: self.api.subscribe_ticks(self.symbol, self.on_new_candle)
        # or use a timer + periodic OHLC request
        # For now — placeholder
        while True:
            await asyncio.sleep(60)  # replace with real subscription


# Example usage
if __name__ == "__main__":
    # Example backtest
    async def example_backtest():
        from vol75_storage import PostgreSQLStorage
        
        # Initialize storage
        storage = PostgreSQLStorage()
        
        # Fetch data (FIXED: This was incorrectly calling fetch_candles on a DataFrame)
        end_date = datetime.now()
        start_date = end_date - timedelta(days=90)
        # Assuming storage has a fetch_candles method
        candles = storage.fetch_candles(
            symbol="R_75",
            timeframe="1h",
            start_date=start_date,
            end_date=end_date
        )
        
        # Prepare DataFrame
        candles_df = pd.DataFrame(candles)
        candles_df['timestamp'] = pd.to_datetime(candles_df['timestamp'])
        candles_df.set_index('timestamp', inplace=True)
        candles_df.sort_index(inplace=True)
        
        # Initialize backtest engine
        backtest = BacktestEngine(
            model_path='models/vol75_lstm.pth',  # Update with your model
            feature_config_path='models/feature_config.json',
            scaler_path='models/scaler.pkl',
            initial_balance=10000,
            risk_per_trade=0.02,
            stop_loss_pct=0.02,
            take_profit_pct=0.04
        )
        
        # Run backtest
        results = await backtest.run_backtest(candles_df)
        
        # Print results
        backtest.print_results(results)
        
        await storage.close()
    
    # Run example
    asyncio.run(example_backtest())