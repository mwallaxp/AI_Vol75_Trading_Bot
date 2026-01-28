"""
Configuration Management and CLI Interface for Vol75 Data Collector
"""

import argparse
import asyncio
import logging
import yaml
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict

# Assuming the other modules are imported
# from vol75_collector import DataCollectionOrchestrator
# from vol75_storage import DatabaseManager, ParquetStorage

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('vol75_collector.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ConfigManager:
    """Manage configuration from YAML file"""
    
    DEFAULT_CONFIG = {
        'deriv': {
            'app_id': '1089',  # Demo app_id
            'api_token': None,  # Optional for real account
            'endpoint': 'wss://ws.derivws.com/websockets/v3'
        },
        'collection': {
            'symbol': 'R_75',
            'timeframes': ['1min', '5min', '15min', '1H', '4H', '1D'],
            'storage_interval': 10,  # seconds
            'buffer_size': 1000
        },
        'database': {
            'enabled': True,
            'host': 'localhost',
            'port': 5432,
            'user': 'vol75_user',      
            'password': 'vol75_pass', 
            'database': 'vol75_db',   
            'min_connections': 2,
            'max_connections': 10
        },
        'parquet': {
            'enabled': False,
            'base_path': './data/parquet'
        },
        'monitoring': {
            'log_level': 'INFO',
            'metrics_enabled': True,
            'health_check_interval': 60
        },
        'rate_limiting': {
            'max_requests_per_second': 10,
            'max_connections': 5
        }
    }
    
    def __init__(self, config_path: str = 'config.yaml'):
        self.config_path = Path(config_path)
        self.config = self.DEFAULT_CONFIG.copy()
        
    def load(self) -> Dict:
        """Load configuration from file"""
        if self.config_path.exists():
            with open(self.config_path, 'r') as f:
                user_config = yaml.safe_load(f)
                self._deep_update(self.config, user_config)
            logger.info(f"Configuration loaded from {self.config_path}")
        else:
            logger.warning(f"Config file not found. Using defaults.")
            self.save()  # Save default config
        
        return self.config
    
    def save(self):
        """Save current configuration to file"""
        with open(self.config_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
        logger.info(f"Configuration saved to {self.config_path}")
    
    def _deep_update(self, base: Dict, update: Dict):
        """Recursively update nested dictionaries"""
        for key, value in update.items():
            if isinstance(value, dict) and key in base:
                self._deep_update(base[key], value)
            else:
                base[key] = value
    
    def get(self, *keys):
        """Get nested configuration value"""
        value = self.config
        for key in keys:
            value = value.get(key)
            if value is None:
                return None
        return value
    
    def validate(self) -> bool:
        """Validate configuration"""
        required_fields = [
            ('deriv', 'app_id'),
            ('collection', 'symbol'),
            ('collection', 'timeframes')
        ]
        
        for field_path in required_fields:
            if self.get(*field_path) is None:
                logger.error(f"Missing required configuration: {'.'.join(field_path)}")
                return False
        
        # Validate timeframes
        valid_timeframes = ['1min', '5min', '15min', '1H', '4H', '1D']
        timeframes = self.get('collection', 'timeframes')
        for tf in timeframes:
            if tf not in valid_timeframes:
                logger.error(f"Invalid timeframe: {tf}")
                return False
        
        return True


class HealthMonitor:
    """Monitor system health and metrics"""
    
    def __init__(self):
        self.metrics = {
            'ticks_received': 0,
            'candles_created': 0,
            'errors': 0,
            'last_tick_time': None,
            'uptime_start': datetime.now()
        }
    
    def increment(self, metric: str, value: int = 1):
        """Increment a metric"""
        if metric in self.metrics:
            self.metrics[metric] += value
    
    def update(self, metric: str, value):
        """Update a metric value"""
        self.metrics[metric] = value
    
    def get_report(self) -> Dict:
        """Get health report"""
        uptime = datetime.now() - self.metrics['uptime_start']
        
        return {
            'status': 'healthy' if self.metrics['errors'] < 100 else 'degraded',
            'uptime_seconds': int(uptime.total_seconds()),
            'metrics': self.metrics.copy()
        }
    
    def reset(self):
        """Reset all metrics"""
        self.metrics = {k: 0 for k in self.metrics}
        self.metrics['uptime_start'] = datetime.now()


class CLI:
    """Command-line interface for Vol75 collector"""
    
    def __init__(self):
        self.parser = self._create_parser()
        self.config_manager = ConfigManager()
    
    def _create_parser(self):
        """Create argument parser"""
        parser = argparse.ArgumentParser(
            description='Volatility 75 Data Collection System',
            formatter_class=argparse.RawDescriptionHelpFormatter
        )
        
        subparsers = parser.add_subparsers(dest='command', help='Available commands')
        
        # Start command
        start_parser = subparsers.add_parser('start', help='Start data collection')
        start_parser.add_argument('--config', default='config.yaml', help='Config file path')
        start_parser.add_argument('--no-historical', action='store_true', 
                                 help='Skip historical data fetch')
        
        # Historical command
        hist_parser = subparsers.add_parser('historical', help='Fetch historical data only')
        hist_parser.add_argument('--config', default='config.yaml', help='Config file path')
        hist_parser.add_argument('--days', type=int, default=30, help='Days of history to fetch')
        hist_parser.add_argument('--symbol', default='R_75', help='Trading symbol')
        
        # Backfill command
        backfill_parser = subparsers.add_parser('backfill', help='Backfill missing data')
        backfill_parser.add_argument('--config', default='config.yaml', help='Config file path')
        backfill_parser.add_argument('--start', required=True, help='Start date (YYYY-MM-DD)')
        backfill_parser.add_argument('--end', required=True, help='End date (YYYY-MM-DD)')
        backfill_parser.add_argument('--timeframe', default='1H', help='Timeframe to backfill')
        
        # Stats command
        stats_parser = subparsers.add_parser('stats', help='Show database statistics')
        stats_parser.add_argument('--config', default='config.yaml', help='Config file path')
        
        # Config command
        config_parser = subparsers.add_parser('config', help='Manage configuration')
        config_subparsers = config_parser.add_subparsers(dest='config_action')
        config_subparsers.add_parser('show', help='Show current configuration')
        config_subparsers.add_parser('create', help='Create default configuration')
        
        # Validate command
        validate_parser = subparsers.add_parser('validate', help='Validate configuration')
        validate_parser.add_argument('--config', default='config.yaml', help='Config file path')
        
        return parser
    
    async def start_collection(self, args):
        """Start real-time data collection"""
        config = self.config_manager.load()
        
        if not self.config_manager.validate():
            logger.error("Configuration validation failed")
            return
        
        # Import modules (would be at top in real implementation)
        # orchestrator = DataCollectionOrchestrator(config['collection'])
        # db_manager = DatabaseManager(config['database'])
        
        logger.info("Starting Vol75 data collection...")
        # await db_manager.initialize()
        
        # Set up storage callback
        # async def storage_callback(ticks, candles):
        #     await db_manager.store_ticks(ticks)
        #     await db_manager.store_candles(candles)
        
        # orchestrator.set_storage_callback(storage_callback)
        
        # Fetch historical data if requested
        # if not args.no_historical:
        #     logger.info("Fetching historical data...")
        #     historical = await orchestrator.fetch_historical(days_back=7)
        
        # Start collection
        # await orchestrator.start_collection()
        
        logger.info("Data collection started. Press Ctrl+C to stop.")
        
        try:
            await asyncio.Event().wait()
        except KeyboardInterrupt:
            logger.info("Shutting down...")
            # await db_manager.close()
    
    async def fetch_historical_only(self, args):
        """Fetch historical data only"""
        config = self.config_manager.load()
        
        logger.info(f"Fetching {args.days} days of historical data for {args.symbol}")
        
        # Implementation here
        # orchestrator = DataCollectionOrchestrator(config['collection'])
        # historical = await orchestrator.fetch_historical(days_back=args.days)
        
        logger.info("Historical data fetch complete")
    
    async def backfill_data(self, args):
        """Backfill missing data for date range"""
        config = self.config_manager.load()
        
        start_date = datetime.strptime(args.start, '%Y-%m-%d')
        end_date = datetime.strptime(args.end, '%Y-%m-%d')
        
        logger.info(f"Backfilling data from {start_date} to {end_date}")
        
        # db_manager = DatabaseManager(config['database'])
        # await db_manager.initialize()
        
        # Detect gaps
        # gaps = await db_manager.detect_gaps('R_75', args.timeframe, start_date, end_date)
        # logger.info(f"Found {len(gaps)} gaps to fill")
        
        # Fill gaps using orchestrator
        # for gap in gaps:
        #     logger.info(f"Filling gap: {gap['start']} to {gap['end']}")
            # Fetch and store data for gap
        
        logger.info("Backfill complete")
    
    async def show_statistics(self, args):
        """Show database statistics"""
        config = self.config_manager.load()
        
        # db_manager = DatabaseManager(config['database'])
        # await db_manager.initialize()
        
        # stats = await db_manager.get_statistics()
        
        print("\n=== Database Statistics ===")
        # print(f"Total Ticks: {stats['tick_count']:,}")
        # print(f"Total Candles: {stats['candle_count']:,}")
        # if stats['tick_date_range']:
        #     print(f"Tick Date Range: {stats['tick_date_range']['earliest']} to {stats['tick_date_range']['latest']}")
        # if stats['candle_date_range']:
        #     print(f"Candle Date Range: {stats['candle_date_range']['earliest']} to {stats['candle_date_range']['latest']}")
        print("===========================\n")
        
        # await db_manager.close()
    
    def manage_config(self, args):
        """Manage configuration"""
        if args.config_action == 'show':
            config = self.config_manager.load()
            print(yaml.dump(config, default_flow_style=False))
        elif args.config_action == 'create':
            self.config_manager.save()
            print(f"Default configuration created at {self.config_manager.config_path}")
    
    def validate_config(self, args):
        """Validate configuration file"""
        self.config_manager.config_path = Path(args.config)
        config = self.config_manager.load()
        
        if self.config_manager.validate():
            print("✓ Configuration is valid")
        else:
            print("✗ Configuration validation failed")
    
    async def run(self):
        """Run CLI"""
        args = self.parser.parse_args()
        
        if not args.command:
            self.parser.print_help()
            return
        
        # Set config path if provided
        if hasattr(args, 'config'):
            self.config_manager.config_path = Path(args.config)
        
        # Execute command
        if args.command == 'start':
            await self.start_collection(args)
        elif args.command == 'historical':
            await self.fetch_historical_only(args)
        elif args.command == 'backfill':
            await self.backfill_data(args)
        elif args.command == 'stats':
            await self.show_statistics(args)
        elif args.command == 'config':
            self.manage_config(args)
        elif args.command == 'validate':
            self.validate_config(args)


def main():
    """Main entry point"""
    cli = CLI()
    asyncio.run(cli.run())


if __name__ == "__main__":
    main()