"""
ML Feature Engineering Module for Vol75 Trading Bot
Optimized for time-series ML models with technical indicators
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler, RobustScaler
import joblib

logger = logging.getLogger(__name__)


@dataclass
class FeatureConfig:
    """Configuration for feature engineering"""
    # Technical indicator periods
    sma_periods: List[int] = None
    ema_periods: List[int] = None
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bollinger_period: int = 20
    bollinger_std: int = 2
    atr_period: int = 14
    
    # Feature engineering options
    include_time_features: bool = True
    include_lag_features: bool = True
    lag_periods: List[int] = None
    include_rolling_stats: bool = True
    rolling_windows: List[int] = None
    
    # Scaling
    scaler_type: str = 'robust'  # 'standard', 'robust', 'minmax'
    
    def __post_init__(self):
        if self.sma_periods is None:
            self.sma_periods = [5, 10, 20, 50, 200]
        if self.ema_periods is None:
            self.ema_periods = [9, 21, 55]
        if self.lag_periods is None:
            self.lag_periods = [1, 2, 3, 5, 10]
        if self.rolling_windows is None:
            self.rolling_windows = [5, 10, 20, 50]


class TechnicalIndicators:
    """Calculate technical indicators for ML features"""
    
    @staticmethod
    def sma(data: pd.Series, period: int) -> pd.Series:
        """Simple Moving Average"""
        return data.rolling(window=period).mean()
    
    @staticmethod
    def ema(data: pd.Series, period: int) -> pd.Series:
        """Exponential Moving Average"""
        return data.ewm(span=period, adjust=False).mean()
    
    @staticmethod
    def rsi(data: pd.Series, period: int = 14) -> pd.Series:
        """Relative Strength Index"""
        delta = data.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    @staticmethod
    def macd(data: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """MACD, Signal, and Histogram"""
        ema_fast = data.ewm(span=fast, adjust=False).mean()
        ema_slow = data.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram
    
    @staticmethod
    def bollinger_bands(data: pd.Series, period: int = 20, std_dev: int = 2) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Bollinger Bands (Upper, Middle, Lower)"""
        middle = data.rolling(window=period).mean()
        std = data.rolling(window=period).std()
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        return upper, middle, lower
    
    @staticmethod
    def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """Average True Range"""
        high_low = high - low
        high_close = np.abs(high - close.shift())
        low_close = np.abs(low - close.shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = ranges.max(axis=1)
        atr = true_range.rolling(window=period).mean()
        return atr
    
    @staticmethod
    def stochastic(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> Tuple[pd.Series, pd.Series]:
        """Stochastic Oscillator (%K and %D)"""
        lowest_low = low.rolling(window=period).min()
        highest_high = high.rolling(window=period).max()
        k_percent = 100 * ((close - lowest_low) / (highest_high - lowest_low + 1e-10))
        d_percent = k_percent.rolling(window=3).mean()
        return k_percent, d_percent
    
    @staticmethod
    def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
        """On-Balance Volume"""
        obv = (np.sign(close.diff()) * volume).fillna(0).cumsum()
        return obv
    
    @staticmethod
    def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """Average Directional Index"""
        high_diff = high.diff()
        low_diff = -low.diff()
        
        plus_dm = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0)
        minus_dm = low_diff.where((low_diff > high_diff) & (low_diff > 0), 0)
        
        atr = TechnicalIndicators.atr(high, low, close, period)
        
        plus_di = 100 * (plus_dm.rolling(window=period).mean() / atr.replace(0, np.nan))
        minus_di = 100 * (minus_dm.rolling(window=period).mean() / atr.replace(0, np.nan))
        
        dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        adx = dx.rolling(window=period).mean()
        return adx


class FeatureEngineering:
    """Feature engineering pipeline for ML models"""
    
    def __init__(self, config: FeatureConfig = None):
        self.config = config or FeatureConfig()
        self.scaler = None
        self.feature_names = []
        
    def create_features(self, df: pd.DataFrame, fit_scaler: bool = False) -> pd.DataFrame:
        """
        Create comprehensive feature set from OHLCV data
        
        Args:
            df: DataFrame with columns: timestamp, open, high, low, close, (optional volume/tick_count)
            fit_scaler: Whether to fit the scaler (True for training data)
        
        Returns:
            DataFrame with engineered features
        """
        logger.info(f"Creating features from {len(df)} samples")
        
        df = df.copy()
        
        # Sort by timestamp if present
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.sort_values('timestamp').reset_index(drop=True)
        
        features = pd.DataFrame(index=df.index)
        
        # Original OHLCV
        features['open'] = df['open']
        features['high'] = df['high']
        features['low'] = df['low']
        features['close'] = df['close']
        
        # Handle volume / tick_count safely
        volume_series = df.get('volume', df.get('tick_count', pd.Series(0, index=df.index)))
        
        # Price-based features
        features = self._add_price_features(features, df)
        
        # Technical indicators
        features = self._add_technical_indicators(features, df, volume_series)
        
        # Time-based features
        if self.config.include_time_features and 'timestamp' in df.columns:
            features = self._add_time_features(features, df)
        
        # Lag features
        if self.config.include_lag_features:
            features = self._add_lag_features(features, df, volume_series)
        
        # Rolling statistics
        if self.config.include_rolling_stats:
            features = self._add_rolling_stats(features, df)
        
        # Market regime features
        features = self._add_market_regime_features(features, df)
        
        # Drop NaN rows
        initial_len = len(features)
        features = features.dropna()
        logger.info(f"Dropped {initial_len - len(features)} rows due to NaN values")
        
        # Scale features
        if fit_scaler:
            features = self._fit_and_scale(features)
        elif self.scaler is not None:
            features = self._transform_scale(features)
        
        self.feature_names = features.columns.tolist()
        logger.info(f"Created {len(self.feature_names)} features")
        
        return features
    
    def _add_price_features(self, features: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        """Add basic price-derived features"""
        features['price_change'] = df['close'].pct_change()
        features['price_change_abs'] = df['close'].diff()
        
        features['hl_range'] = df['high'] - df['low']
        features['hl_range_pct'] = (df['high'] - df['low']) / df['close'].replace(0, 1e-10)
        
        features['oc_diff'] = df['close'] - df['open']
        features['oc_diff_pct'] = (df['close'] - df['open']) / df['open'].replace(0, 1e-10)
        
        features['upper_shadow'] = df['high'] - df[['open', 'close']].max(axis=1)
        features['lower_shadow'] = df[['open', 'close']].min(axis=1) - df['low']
        features['body_size'] = np.abs(df['close'] - df['open'])
        
        features['close_position'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-10)
        
        return features
    
    def _add_technical_indicators(self, features: pd.DataFrame, df: pd.DataFrame, volume: pd.Series) -> pd.DataFrame:
        """Add technical indicators"""
        close = df['close']
        high = df['high']
        low = df['low']
        
        # Moving Averages
        for period in self.config.sma_periods:
            features[f'sma_{period}'] = TechnicalIndicators.sma(close, period)
            features[f'sma_{period}_diff'] = close - features[f'sma_{period}']
            features[f'sma_{period}_diff_pct'] = (close - features[f'sma_{period}']) / features[f'sma_{period}'].replace(0, 1e-10)
        
        for period in self.config.ema_periods:
            features[f'ema_{period}'] = TechnicalIndicators.ema(close, period)
            features[f'ema_{period}_diff'] = close - features[f'ema_{period}']
        
        # MA crossovers
        if len(self.config.sma_periods) >= 2:
            fast_ma = features[f'sma_{self.config.sma_periods[0]}']
            slow_ma = features[f'sma_{self.config.sma_periods[1]}']
            features['ma_crossover'] = fast_ma - slow_ma
            features['ma_crossover_pct'] = (fast_ma - slow_ma) / slow_ma.replace(0, 1e-10)
        
        # RSI
        features['rsi'] = TechnicalIndicators.rsi(close, self.config.rsi_period)
        features['rsi_oversold'] = (features['rsi'] < 30).astype(int)
        features['rsi_overbought'] = (features['rsi'] > 70).astype(int)
        
        # MACD
        macd, signal, histogram = TechnicalIndicators.macd(
            close, self.config.macd_fast, self.config.macd_slow, self.config.macd_signal
        )
        features['macd'] = macd
        features['macd_signal'] = signal
        features['macd_histogram'] = histogram
        features['macd_crossover'] = (macd > signal).astype(int)
        
        # Bollinger Bands
        bb_upper, bb_middle, bb_lower = TechnicalIndicators.bollinger_bands(
            close, self.config.bollinger_period, self.config.bollinger_std
        )
        features['bb_upper'] = bb_upper
        features['bb_middle'] = bb_middle
        features['bb_lower'] = bb_lower
        features['bb_width'] = (bb_upper - bb_lower) / bb_middle.replace(0, 1e-10)
        features['bb_position'] = (close - bb_lower) / (bb_upper - bb_lower + 1e-10)
        
        # ATR
        features['atr'] = TechnicalIndicators.atr(high, low, close, self.config.atr_period)
        features['atr_pct'] = features['atr'] / close.replace(0, 1e-10)
        
        # Stochastic
        stoch_k, stoch_d = TechnicalIndicators.stochastic(high, low, close)
        features['stoch_k'] = stoch_k
        features['stoch_d'] = stoch_d
        features['stoch_crossover'] = (stoch_k > stoch_d).astype(int)
        
        # OBV
        if volume.sum() > 0:
            features['obv'] = TechnicalIndicators.obv(close, volume)
            features['obv_sma'] = features['obv'].rolling(window=20).mean()
        
        # ADX
        features['adx'] = TechnicalIndicators.adx(high, low, close, 14)
        
        return features
    
    def _add_time_features(self, features: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features"""
        if 'timestamp' not in df.columns:
            logger.warning("No 'timestamp' column found. Skipping time features.")
            return features
        
        timestamps = pd.to_datetime(df['timestamp'])
        
        features['hour_sin'] = np.sin(2 * np.pi * timestamps.dt.hour / 24)
        features['hour_cos'] = np.cos(2 * np.pi * timestamps.dt.hour / 24)
        
        features['dow_sin'] = np.sin(2 * np.pi * timestamps.dt.dayofweek / 7)
        features['dow_cos'] = np.cos(2 * np.pi * timestamps.dt.dayofweek / 7)
        
        return features
    
    def _add_lag_features(self, features: pd.DataFrame, df: pd.DataFrame, volume: pd.Series) -> pd.DataFrame:
        """Add lagged price features"""
        close = df['close']
        
        for lag in self.config.lag_periods:
            features[f'close_lag_{lag}'] = close.shift(lag)
            features[f'return_lag_{lag}'] = close.pct_change(lag)
            features[f'volume_lag_{lag}'] = volume.shift(lag)
        
        return features
    
    def _add_rolling_stats(self, features: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        """Add rolling statistical features"""
        close = df['close']
        returns = close.pct_change()
        
        rolling_features = {}
        
        for window in self.config.rolling_windows:
            rolling_features[f'rolling_mean_{window}'] = close.rolling(window=window).mean()
            rolling_features[f'rolling_std_{window}'] = close.rolling(window=window).std()
            rolling_features[f'rolling_min_{window}'] = close.rolling(window=window).min()
            rolling_features[f'rolling_max_{window}'] = close.rolling(window=window).max()
            
            rolling_features[f'rolling_return_mean_{window}'] = returns.rolling(window=window).mean()
            rolling_features[f'rolling_return_std_{window}'] = returns.rolling(window=window).std()
            rolling_features[f'rolling_return_skew_{window}'] = returns.rolling(window=window).skew()
            rolling_features[f'rolling_return_kurt_{window}'] = returns.rolling(window=window).kurt()
            
            rolling_mean = rolling_features[f'rolling_mean_{window}']
            rolling_std = rolling_features[f'rolling_std_{window}']
            rolling_features[f'z_score_{window}'] = (close - rolling_mean) / (rolling_std + 1e-10)
        
        rolling_df = pd.DataFrame(rolling_features, index=features.index)
        features = pd.concat([features, rolling_df], axis=1)
        
        return features
    
    def _add_market_regime_features(self, features: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        """Add market regime classification features"""
        close = df['close']
        
        regime_features = {}
        
        returns = close.pct_change()
        volatility = returns.rolling(window=20).std()
        regime_features['volatility'] = volatility
        
        sma_20 = close.rolling(window=20).mean()
        sma_50 = close.rolling(window=50).mean()
        regime_features['trend_strength'] = (sma_20 - sma_50) / sma_50.replace(0, 1e-10)
        regime_features['is_uptrend'] = (sma_20 > sma_50).astype(int)
        regime_features['is_downtrend'] = (sma_20 < sma_50).astype(int)
        
        regime_features['momentum_5'] = close.pct_change(5)
        regime_features['momentum_10'] = close.pct_change(10)
        regime_features['momentum_20'] = close.pct_change(20)
        
        regime_df = pd.DataFrame(regime_features, index=features.index)
        features = pd.concat([features, regime_df], axis=1)
        
        return features
    
    def _fit_and_scale(self, features: pd.DataFrame) -> pd.DataFrame:
        """Fit scaler and transform features"""
        if self.config.scaler_type == 'standard':
            self.scaler = StandardScaler()
        elif self.config.scaler_type == 'robust':
            self.scaler = RobustScaler()
        else:
            return features
        
        scaled_data = self.scaler.fit_transform(features)
        return pd.DataFrame(scaled_data, columns=features.columns, index=features.index)
    
    def _transform_scale(self, features: pd.DataFrame) -> pd.DataFrame:
        """Transform features using fitted scaler"""
        if self.scaler is None:
            return features
        
        scaled_data = self.scaler.transform(features)
        return pd.DataFrame(scaled_data, columns=features.columns, index=features.index)
    
    def save_scaler(self, filepath: str):
        """Save fitted scaler"""
        if self.scaler is not None:
            joblib.dump(self.scaler, filepath)
            logger.info(f"Scaler saved to {filepath}")
    
    def load_scaler(self, filepath: str):
        """Load fitted scaler"""
        self.scaler = joblib.load(filepath)
        logger.info(f"Scaler loaded from {filepath}")


class LabelGenerator:
    """Generate labels for supervised learning"""
    
    @staticmethod
    def create_classification_labels(
        df: pd.DataFrame,
        lookahead: float = 20,
        threshold: float = 0.002
    ) -> pd.Series:
        """
        Create classification labels (Buy/Sell/Hold)
        """
        future_returns = df['close'].pct_change(lookahead).shift(-lookahead)
        
        labels = pd.Series(1, index=df.index)  # Default: Hold
        labels[future_returns > threshold] = 2  # Buy
        labels[future_returns < -threshold] = 0  # Sell
        
        return labels


# ──────────────────────────────────────────────────────────────
#                  Example Usage (fixed)
# ──────────────────────────────────────────────────────────────

def example_usage():
    """Example of feature engineering pipeline"""
    from vol75_storage import DatabaseManager
    import asyncio
    
    async def fetch_and_engineer():
        # Initialize database
        db_config = {
            'host': 'localhost',
            'port': 5432,
            'user': 'vol75_user',
            'password': 'vol75_pass',
            'database': 'vol75_db'
        }
        
        db = DatabaseManager(db_config)
        await db.initialize()
        
        # Fetch candle data
        end_time = datetime.now()
        start_time = end_time - timedelta(days=60)
        
        candles = await db.get_candles('R_75', '1H', start_time, end_time)
        df = pd.DataFrame(candles)
        
        # Configure feature engineering
        config = FeatureConfig(
            sma_periods=[5, 10, 20, 50],
            ema_periods=[9, 21],
            include_time_features=True,
            include_lag_features=True,
            lag_periods=[1, 2, 3, 5],
            rolling_windows=[5, 10, 20]
        )
        
        # Create features using the class
        feature_eng = FeatureEngineering(config=config)
        features = feature_eng.create_features(df=df, fit_scaler=True)
        
        # Create labels
        labels = LabelGenerator.create_classification_labels(
            df, lookahead=10, threshold=0.002
        )
        
        # Align features and labels
        valid_indices = features.index.intersection(labels.index)
        X = features.loc[valid_indices]
        y = labels.loc[valid_indices]
        
        print(f"Feature shape: {X.shape}")
        print(f"Label shape: {y.shape}")
        print(f"\nFeature columns: {X.columns.tolist()[:10]}...")
        print(f"\nLabel distribution:\n{y.value_counts()}")
        
        # Save
        feature_eng.save_scaler('models/scaler.pkl')
        X.to_parquet('data/features_train.parquet')
        y.to_frame('label').to_parquet('data/labels_train.parquet')
        
        await db.close()
    
    asyncio.run(fetch_and_engineer())


if __name__ == "__main__":
    example_usage()