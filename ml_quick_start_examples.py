"""
Quick Start Examples for Vol75 ML Trading Bot
Complete end-to-end workflows
"""

import asyncio
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================
# EXAMPLE 1: Complete Training Pipeline
# ============================================
async def example_1_complete_training():
    """
    Complete workflow: Data → Features → Training → Evaluation
    """
    print("=" * 60)
    print("EXAMPLE 1: Complete Training Pipeline")
    print("=" * 60)
    
    from vol75_storage import DatabaseManager
    from ml_feature_engineering import FeatureEngineering, FeatureConfig, LabelGenerator
    from ml_training_pipeline import ModelTrainer
    
    # 1. Connect to database
    db_config = {
    'host': 'localhost',
    'port': 5432,
    'user': 'vol75_user',     # 
    'password': 'vol75_pass', # 
    'database': 'vol75_db'    # 
}

    
    db = DatabaseManager(db_config)
    await db.initialize()
    
    # 2. Fetch historical data (last 90 days)
    end_time = datetime.now()
    start_time = end_time - timedelta(days=90)
    
    print(f"\n1. Fetching data from {start_time} to {end_time}")
    candles = await db.get_candles('R_75', '1H', start_time, end_time)
    df = pd.DataFrame(candles)
    print(f"   Loaded {len(df)} candles")
    
    # 3. Feature engineering
    print("\n2. Creating features...")
    config = FeatureConfig(
        sma_periods=[5, 10, 20, 50, 200],
        ema_periods=[9, 21, 55],
        include_time_features=True,
        include_lag_features=True,
        lag_periods=[1, 2, 3, 5, 10],
        rolling_windows=[5, 10, 20, 50]
    )

    feature_eng = FeatureEngineering(config)
    X = feature_eng.create_features(df, fit_scaler=True)
    print(f"   Created {X.shape[1]} features from {X.shape[0]} samples")
    
    # 4. Create labels
    print("\n3. Creating labels...")
    y = LabelGenerator.create_classification_labels(
        df,
        lookahead=10,  # Predict 10 hours ahead
        threshold=0.002  # 0.2% threshold
    )
    
    # Align features and labels
    valid_indices = X.index.intersection(y.index)
    X = X.loc[valid_indices]
    y = y.loc[valid_indices]
    
    print(f"   Label distribution:")
    print(f"   {y.value_counts()}")
    
    # 5. Save for later use
    print("\n4. Saving preprocessed data...")
    feature_eng.save_scaler('models/scaler.pkl')
    X.to_parquet('data/features_train.parquet')
    y.to_frame('label').to_parquet('data/labels_train.parquet')
    
    # Save feature config
    import json
    with open('models/feature_config.json', 'w') as f:
        json.dump({
            'sma_periods': config.sma_periods,
            'ema_periods': config.ema_periods,
            'rsi_period': config.rsi_period,
            'include_time_features': config.include_time_features,
            'include_lag_features': config.include_lag_features,
            'lag_periods': config.lag_periods,
            'rolling_windows': config.rolling_windows
        }, f, indent=2)
    
    # 6. Train LSTM model
    print("\n5. Training LSTM model...")
    lstm_config = {
        'hidden_size': 128,
        'num_layers': 2,
        'dropout': 0.2,
        'sequence_length': 60,
        'batch_size': 32,
        'learning_rate': 0.001,
        'num_epochs': 50,
        'early_stopping_patience': 10,
        'num_classes': 3
    }
    
    # Assuming X and y are already aligned and sorted by time
    train_ratio = 0.80
    split_idx = int(len(X) * train_ratio)

    X_train = X.iloc[:split_idx]
    y_train = y.iloc[:split_idx]

    X_val = X.iloc[split_idx:]
    y_val = y.iloc[split_idx:]
# Now train
    trainer = ModelTrainer('lstm', config=lstm_config)
    results = trainer.train(X_train, y_train, X_val, y_val)
    trainer.save_model('vol75_lstm_v1')
    
    print("\n6. Results:")
    print(f"   Test Accuracy: {results['test_metrics']['accuracy']:.4f}")
    print(f"   Test Precision: {results['test_metrics']['precision']:.4f}")
    print(f"   Test Recall: {results['test_metrics']['recall']:.4f}")
    print(f"   Test F1 Score: {results['test_metrics']['f1']:.4f}")
    
    # 7. Train LightGBM for comparison
    print("\n7. Training LightGBM model for comparison...")
    lgb_config = {
        'n_estimators': 500,
        'max_depth': 8,
        'learning_rate_boost': 0.05,
        'num_classes': 3
    }
    
    lgb_trainer = ModelTrainer('lightgbm', config=lgb_config)
    lgb_results = lgb_trainer.train(X, y)
    lgb_trainer.save_model('vol75_lightgbm_v1')
    
    print(f"   LightGBM Test Accuracy: {lgb_results['test_metrics']['accuracy']:.4f}")
    
    await db.close()
    print("\n✓ Training pipeline complete!")
async def example_1_complete_training():
    """
    Complete workflow: Data → Features → Training → Evaluation
    """
    print("=" * 60)
    print("EXAMPLE 1: Complete Training Pipeline")
    print("=" * 60)
    
    from vol75_storage import DatabaseManager
    from ml_feature_engineering import FeatureEngineering, FeatureConfig, LabelGenerator
    from ml_training_pipeline import ModelTrainer
    
    # 1. Connect to database
    db_config = {
        'host': 'localhost',
        'port': 5432,
        'user': 'vol75_user',
        'password': 'vol75_pass',
        'database': 'vol75_db'
    }
    
    db = DatabaseManager(db_config)
    await db.initialize()
    
    # 2. Fetch historical data (last 90 days)
    end_time = datetime.now()
    start_time = end_time - timedelta(days=90)
    
    print(f"\n1. Fetching data from {start_time} to {end_time}")
    candles = await db.get_candles('R_75', '1H', start_time, end_time)
    df = pd.DataFrame(candles)
    print(f"   Loaded {len(df)} candles")
    
    # 3. Feature engineering
    print("\n2. Creating features...")
    config = FeatureConfig(
        sma_periods=[5, 10, 20, 50, 200],
        ema_periods=[9, 21, 55],
        include_time_features=True,
        include_lag_features=True,
        lag_periods=[1, 2, 3, 5, 10],
        rolling_windows=[5, 10, 20, 50]
    )
    
    feature_eng = FeatureEngineering(config)
    X = feature_eng.create_features(df, fit_scaler=True)
    print(f"   Created {X.shape[1]} features from {X.shape[0]} samples")
    
    # 4. Create labels
    print("\n3. Creating labels...")
    y = LabelGenerator.create_classification_labels(
        df,
        lookahead=10,  # Predict 10 hours ahead
        threshold=0.002  # 0.2% threshold
    )
    
    # Align features and labels
    valid_indices = X.index.intersection(y.index)
    X = X.loc[valid_indices]
    y = y.loc[valid_indices]
    
    print(f"   Label distribution:")
    print(f"   {y.value_counts()}")
    
    # Split into train/val/test (chronological)
    print("\n4. Splitting data...")
    n = len(X)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)
    
    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]
    X_val   = X.iloc[train_end:val_end]
    y_val   = y.iloc[train_end:val_end]
    X_test  = X.iloc[val_end:]
    y_test  = y.iloc[val_end:]
    
    print(f"   Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # 5. Train LSTM model
    print("\n5. Training LSTM model...")
    lstm_config = {
        'hidden_size': 128,
        'num_layers': 2,
        'dropout': 0.2,
        'sequence_length': 60,
        'batch_size': 32,
        'learning_rate': 0.001,
        'num_epochs': 50,
        'early_stopping_patience': 10,
        'num_classes': 3
    }
    
    trainer = ModelTrainer('lstm', config=lstm_config)
    train_results = trainer.train(X_train, y_train, X_val, y_val)
    
    # 6. Evaluate on test set
    print("\n6. Evaluating on test set...")
    test_metrics = trainer.evaluate(X_test, y_test)
    
    # 7. Print results safely
    print("\n7. Results:")
    if 'error' in train_results:
        print(f"   Training failed: {train_results['error']}")
    else:
        print(f"   Best validation accuracy: {train_results.get('best_val_acc', 0):.2f}%")
    
    print(f"   Test Accuracy: {test_metrics.get('accuracy', 0):.4f}")
    print(f"   Test Precision: {test_metrics.get('precision', 0):.4f}")
    print(f"   Test Recall: {test_metrics.get('recall', 0):.4f}")
    print(f"   Test F1 Score: {test_metrics.get('f1', 0):.4f}")
    
    # Save model
    trainer.save_model('vol75_lstm_v1')
    
    # 8. Train LightGBM for comparison
    print("\n8. Training LightGBM model for comparison...")
    lgb_config = {
        'n_estimators': 500,
        'max_depth': 8,
        'learning_rate_boost': 0.05,
        'num_classes': 3
    }
    
    lgb_trainer = ModelTrainer('lightgbm', config=lgb_config)
    lgb_train_results = lgb_trainer.train(X_train, y_train, X_val, y_val)
    lgb_test_metrics = lgb_trainer.evaluate(X_test, y_test)
    
    print(f"   LightGBM Test Accuracy: {lgb_test_metrics.get('accuracy', 0):.4f}")
    
    await db.close()
    print("\n✓ Training pipeline complete!")

# ============================================
# EXAMPLE 2: Backtesting
# ============================================

async def example_2_backtesting():
    """
    Backtest trained model on historical data
    """
    print("=" * 60)
    print("EXAMPLE 2: Backtesting")
    print("=" * 60)
    
    from vol75_storage import DatabaseManager
    from ml_deployment import BacktestEngine  # Add this import!
    
    # Initialize
    db_config = {
        'host': 'localhost',
        'port': 5432,
        'user': 'vol75_user',
        'password': 'vol75_pass',
        'database': 'vol75_db'
    }
    
    db = DatabaseManager(db_config)
    await db.initialize()
    
    # Create backtest engine
    print("\n1. Initializing backtest engine...")
    backtest = BacktestEngine(
        model_path='models/vol75_lstm_v1.pth',
        feature_config_path='models/feature_config.json',
        scaler_path='models/scaler.pkl',
        initial_balance=10000,
        risk_per_trade=0.02,
        stop_loss_pct=0.02,
        take_profit_pct=0.04
    )
    
    # Get historical data for backtesting
    print("\n2. Fetching historical data...")
    # Test with 30 days of data for quick backtest
    end_time = datetime.now()
    start_time = end_time - timedelta(days=30)
    
    candles_data = await db.get_candles('R_75', '1H', start_time, end_time)
    
    # Convert to DataFrame in the correct format
    candles_df = pd.DataFrame(candles_data)
    
    # Ensure proper column names and index
    if 'timestamp' in candles_df.columns:
        candles_df['timestamp'] = pd.to_datetime(candles_df['timestamp'])
        candles_df.set_index('timestamp', inplace=True)
    
    # Ensure we have required columns
    required_cols = ['open', 'high', 'low', 'close']
    for col in required_cols:
        if col not in candles_df.columns:
            raise ValueError(f"Missing required column: {col}")
    
    print(f"   Loaded {len(candles_df)} candles for backtesting")
    
    # Run backtest
    print("\n3. Running backtest...")
    results = await backtest.run_backtest(candles_df)
    
    # Display results
    print("\n4. Backtest Results:")
    print("=" * 60)
    print(f"Initial Balance:    ${results['initial_balance']:,.2f}")
    print(f"Final Balance:      ${results['final_balance']:,.2f}")
    print(f"Total Return:       {results['total_return']:.2f}%")
    print(f"\nTotal Trades:       {results['total_trades']}")
    print(f"Winning Trades:     {results['winning_trades']}")
    print(f"Losing Trades:      {results['losing_trades']}")
    print(f"Win Rate:           {results['metrics'].get('win_rate', 0):.2f}%")
    
    metrics = results['metrics']
    print(f"\nPerformance Metrics:")
    print(f"  Total Profit:    ${metrics.get('total_profit', 0):.2f}")
    print(f"  Avg Win:         ${metrics.get('avg_win', 0):.2f}")
    print(f"  Avg Loss:        ${metrics.get('avg_loss', 0):.2f}")
    print(f"  Profit Factor:   {metrics.get('profit_factor', 0):.2f}")
    print(f"  Max Drawdown:    {metrics.get('max_drawdown', 0):.2f}%")
    print(f"  Sharpe Ratio:    {metrics.get('sharpe_ratio', 0):.2f}")
    print("=" * 60)
    
    # Show first few trades if any
    if results['trades']:
        print("\nFirst 5 trades:")
        for i, trade in enumerate(results['trades'][:5]):
            print(f"  Trade {i+1}: {trade.get('position', 'N/A')} at {trade.get('entry_price', 0):.2f}, "
                  f"Exit: {trade.get('exit_price', 0):.2f}, "
                  f"Profit: ${trade.get('profit', 0):.2f}")
    
    await db.close()
    print("\n✓ Backtest complete!")
# ============================================
# EXAMPLE 3: Live Trading Simulation
# ============================================

async def example_3_live_simulation():
    """
    Simulate live trading with real-time predictions
    """
    print("=" * 60)
    print("EXAMPLE 3: Live Trading Simulation")
    print("=" * 60)
    
    from ml_deployment import LiveTradingOrchestrator
    
    # Configuration
    data_collector_config = {
        'app_id': '1089',  # Demo account
        'symbol': 'R_75',
        'timeframes': ['1H'],
        'storage_interval': 60
    }
    
    db_config = {
    'host': 'localhost',
    'port': 5432,
    'user': 'vol75_user',     # 
    'password': 'vol75_pass', # 
    'database': 'vol75_db'    # 
    }
    
    # Initialize
    print("\n1. Initializing live trading system...")
    orchestrator = LiveTradingOrchestrator(
    model_path='models/vol75_lstm_v1.pth',
    feature_config_path='models/feature_config.json',
    scaler_path='models/scaler.pkl',
    api_client=api_client,
    symbol="R_75",
    dry_run=True
    )
    
    await orchestrator.initialize()
    
    # Start trading
    print("\n2. Starting live trading simulation...")
    print("   (Running for 5 minutes - press Ctrl+C to stop)")
    
    await orchestrator.start()
    
    try:
        # Monitor for 5 minutes
        for i in range(5):
            await asyncio.sleep(60)
            status = await orchestrator.get_status()
            
            print(f"\n--- Minute {i+1} Status ---")
            print(f"Running: {status['is_running']}")
            print(f"Buffer Size: {status['buffer_size']}")
            print(f"Signals Generated: {status['signals'].get('total_signals', 0)}")
            
    except KeyboardInterrupt:
        print("\n\n3. Stopping trading system...")
    
    await orchestrator.stop()
    print("✓ Simulation complete!")


# ============================================
# EXAMPLE 4: Real-time Prediction
# ============================================

async def example_4_realtime_prediction():
    """
    Make real-time predictions on current market data
    """
    print("=" * 60)
    print("EXAMPLE 4: Real-time Prediction")
    print("=" * 60)
    
    from vol75_storage import DatabaseManager
    from ml_deployment import ModelInference
    
    # Initialize
    db_config = {
            'host': 'localhost',
            'port': 5432,
            'user': 'vol75_user',     # 
            'password': 'vol75_pass', # 
            'database': 'vol75_db'    # 
        }
    
    db = DatabaseManager(db_config)
    await db.initialize()
    
    # Load model
    print("\n1. Loading model...")
    inference = ModelInference(
        model_path='models/vol75_lstm_v1.pth',
        feature_config_path='models/feature_config.json',
        scaler_path='models/scaler.pkl'
    )
    
    # Get recent data
    print("\n2. Fetching recent data...")
    end_time = datetime.now()
    start_time = end_time - timedelta(hours=200)
    
    candles = await db.get_candles('R_75', '1H', start_time, end_time)
    df = pd.DataFrame(candles)
    
    # Update buffer
    await inference.update_buffer(df)
    
    # Make prediction
    print("\n3. Making prediction...")
    prediction = inference.predict()
    
    if prediction:
        print("\n4. Prediction Results:")
        print("=" * 60)
        print(f"Timestamp:          {prediction['timestamp']}")
        print(f"Action:             {prediction['action']}")
        print(f"Confidence:         {prediction['confidence']:.2%}")
        print(f"\nProbabilities:")
        print(f"  SELL:             {prediction['probabilities']['SELL']:.2%}")
        print(f"  HOLD:             {prediction['probabilities']['HOLD']:.2%}")
        print(f"  BUY:              {prediction['probabilities']['BUY']:.2%}")
        print("=" * 60)
        
        if prediction['confidence'] > 0.7:
            print("\n✓ HIGH CONFIDENCE - Consider taking action")
        elif prediction['confidence'] > 0.5:
            print("\n⚠ MEDIUM CONFIDENCE - Proceed with caution")
        else:
            print("\n✗ LOW CONFIDENCE - Wait for better signal")
    
    await db.close()


# ============================================
# EXAMPLE 5: Model Comparison
# ============================================

async def example_5_model_comparison():
    """
    Compare performance of different models
    """
    print("=" * 60)
    print("EXAMPLE 5: Model Comparison")
    print("=" * 60)
    
    from ml_training_pipeline import ModelTrainer
    
    # Load data
    print("\n1. Loading data...")
    X = pd.read_parquet('data/features_train.parquet')
    y = pd.read_parquet('data/labels_train.parquet')['label']
    
    models_to_test = ['lstm', 'gru', 'lightgbm', 'xgboost']
    results = {}
    
    # Train each model
    for model_type in models_to_test:
        print(f"\n2. Training {model_type.upper()}...")
        
        if model_type in ['lstm', 'gru']:
            config = {
                'hidden_size': 64,
                'num_layers': 2,
                'num_epochs': 20,  # Reduced for quick comparison
                'batch_size': 32
            }
        else:
            config = {
                'n_estimators': 200,
                'max_depth': 8
            }
        
        trainer = ModelTrainer(model_type, config=config)
        result = trainer.train(X, y)
        results[model_type] = result['test_metrics']
    
    # Display comparison
    print("\n3. Model Comparison:")
    print("=" * 80)
    print(f"{'Model':<15} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1 Score':<12}")
    print("=" * 80)
    
    for model_type, metrics in results.items():
        print(f"{model_type.upper():<15} "
              f"{metrics['accuracy']:.4f}       "
              f"{metrics['precision']:.4f}       "
              f"{metrics['recall']:.4f}       "
              f"{metrics['f1']:.4f}")
    
    print("=" * 80)
    
    # Find best model
    best_model = max(results.items(), key=lambda x: x[1]['f1'])
    print(f"\n✓ Best Model: {best_model[0].upper()} (F1 Score: {best_model[1]['f1']:.4f})")


# ============================================
# EXAMPLE 6: Feature Importance Analysis
# ============================================

async def example_6_feature_importance():
    """
    Analyze which features are most important
    """
    print("=" * 60)
    print("EXAMPLE 6: Feature Importance Analysis")
    print("=" * 60)
    
    from ml_training_pipeline import ModelTrainer
    
    # Load data
    print("\n1. Loading data...")
    X = pd.read_parquet('data/features_train.parquet')
    y = pd.read_parquet('data/labels_train.parquet')['label']
    
    # Train LightGBM (supports feature importance)
    print("\n2. Training LightGBM...")
    trainer = ModelTrainer('lightgbm', config={'n_estimators': 300})
    trainer.train(X, y)
    
    # Get feature importance
    print("\n3. Analyzing feature importance...")
    importance = trainer.model.feature_importances_
    feature_names = X.columns
    
    # Sort by importance
    feature_importance = sorted(
        zip(feature_names, importance),
        key=lambda x: x[1],
        reverse=True
    )
    
    # Display top 20
    print("\n4. Top 20 Most Important Features:")
    print("=" * 60)
    for i, (feature, imp) in enumerate(feature_importance[:20], 1):
        print(f"{i:2d}. {feature:<40} {imp:.6f}")
    print("=" * 60)
    
    # Save to file
    df_importance = pd.DataFrame(feature_importance, columns=['Feature', 'Importance'])
    df_importance.to_csv('analysis/feature_importance.csv', index=False)
    print("\n✓ Feature importance saved to analysis/feature_importance.csv")


# ============================================
# Main Runner
# ============================================

def main():
    """
    Run all examples
    """
    import sys
    
    examples = {
        '1': ('Complete Training Pipeline', example_1_complete_training),
        '2': ('Backtesting', example_2_backtesting),
        '3': ('Live Trading Simulation', example_3_live_simulation),
        '4': ('Real-time Prediction', example_4_realtime_prediction),
        '5': ('Model Comparison', example_5_model_comparison),
        '6': ('Feature Importance Analysis', example_6_feature_importance)
    }
    
    print("\n" + "=" * 60)
    print("Vol75 ML Trading Bot - Quick Start Examples")
    print("=" * 60)
    print("\nAvailable Examples:")
    for key, (name, _) in examples.items():
        print(f"  {key}. {name}")
    print("  0. Run all examples")
    print("  q. Quit")
    
    choice = input("\nSelect example (1-6, 0 for all, q to quit): ").strip()
    
    if choice == 'q':
        print("Goodbye!")
        return
    
    if choice == '0':
        # Run all examples
        for key in sorted(examples.keys()):
            asyncio.run(examples[key][1]())
            print("\n" + "=" * 60 + "\n")
    elif choice in examples:
        asyncio.run(examples[choice][1]())
    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()