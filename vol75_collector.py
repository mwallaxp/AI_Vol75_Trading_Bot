"""
Volatility 75 Data Collection Module
Robust data collection system for Vol75 from Deriv API
"""

import asyncio
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Callable
import websockets
import pandas as pd
from collections import deque
import time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DerivWebSocketClient:
    """WebSocket client for Deriv API with auto-reconnection"""
    
    def __init__(self, app_id: str, endpoint: str = "wss://ws.derivws.com/websockets/v3"):
        self.app_id = app_id
        self.endpoint = f"{endpoint}?app_id={app_id}"
        self.ws = None
        self.is_connected = False
        self.reconnect_delay = 1
        self.max_reconnect_delay = 60
        self.callbacks: Dict[str, Callable] = {}
        
    async def connect(self):
        """Establish WebSocket connection with exponential backoff"""
        while True:
            try:
                self.ws = await websockets.connect(self.endpoint)
                self.is_connected = True
                self.reconnect_delay = 1
                logger.info("WebSocket connected successfully")
                return
            except Exception as e:
                logger.error(f"Connection failed: {e}. Retrying in {self.reconnect_delay}s")
                await asyncio.sleep(self.reconnect_delay)
                self.reconnect_delay = min(self.reconnect_delay * 2, self.max_reconnect_delay)
    
    async def send_request(self, request: Dict):
        """Send request through WebSocket"""
        if not self.is_connected:
            await self.connect()
        await self.ws.send(json.dumps(request))
        
    async def receive_messages(self):
        """Receive and route messages to callbacks"""
        while True:
            try:
                if not self.is_connected:
                    await self.connect()
                    
                message = await self.ws.recv()
                data = json.loads(message)
                
                # Route to appropriate callback
                msg_type = data.get('msg_type')
                if msg_type in self.callbacks:
                    await self.callbacks[msg_type](data)
                    
            except websockets.exceptions.ConnectionClosed:
                logger.warning("Connection closed, reconnecting...")
                self.is_connected = False
                await self.connect()
            except Exception as e:
                logger.error(f"Error receiving message: {e}")
                await asyncio.sleep(1)
    
    def register_callback(self, msg_type: str, callback: Callable):
        """Register callback for specific message type"""
        self.callbacks[msg_type] = callback


class TickDataCollector:
    """Collect and process tick data from Deriv"""
    
    def __init__(self, client: DerivWebSocketClient, symbol: str = "R_75"):
        self.client = client
        self.symbol = symbol
        self.tick_buffer = deque(maxlen=10000)
        self.last_tick_time = None
        self.tick_count = 0
        self.anomaly_threshold = 0.05  # 5% price change threshold
        
    async def subscribe_ticks(self):
        """Subscribe to tick stream"""
        request = {
            "ticks": self.symbol,
            "subscribe": 1
        }
        await self.client.send_request(request)
        self.client.register_callback('tick', self.handle_tick)
        logger.info(f"Subscribed to {self.symbol} tick stream")
    
    async def handle_tick(self, data: Dict):
        """Process incoming tick data"""
        try:
            tick = data.get('tick', {})
            quote = tick.get('quote')
            epoch = tick.get('epoch')
            
            if quote and epoch:
                timestamp = datetime.fromtimestamp(epoch)
                
                # Validate tick data
                if self._validate_tick(quote, timestamp):
                    tick_data = {
                        'timestamp': timestamp,
                        'price': float(quote),
                        'symbol': self.symbol,
                        'epoch': epoch
                    }
                    
                    self.tick_buffer.append(tick_data)
                    self.tick_count += 1
                    self.last_tick_time = timestamp
                    
                    if self.tick_count % 1000 == 0:
                        logger.info(f"Processed {self.tick_count} ticks")
                        
        except Exception as e:
            logger.error(f"Error handling tick: {e}")
    
    def _validate_tick(self, quote: float, timestamp: datetime) -> bool:
        """Validate tick for anomalies"""
        if len(self.tick_buffer) > 0:
            last_price = self.tick_buffer[-1]['price']
            price_change = abs((quote - last_price) / last_price)
            
            if price_change > self.anomaly_threshold:
                logger.warning(f"Anomaly detected: {price_change:.2%} price change")
                return False
                
        return True
    
    def get_buffered_ticks(self) -> List[Dict]:
        """Get all buffered ticks and clear buffer"""
        ticks = list(self.tick_buffer)
        self.tick_buffer.clear()
        return ticks


class CandleAggregator:
    """Aggregate ticks into OHLCV candles"""
    
    def __init__(self, timeframes: List[str] = ['1min', '5min', '15min', '1H', '4H', '1D']):
        self.timeframes = timeframes
        self.candle_buffers = {tf: {} for tf in timeframes}
        self.timeframe_seconds = {
            '1min': 60,
            '5min': 300,
            '15min': 900,
            '1H': 3600,
            '4H': 14400,
            '1D': 86400
        }
    
    def add_tick(self, tick: Dict):
        """Add tick to candle aggregation"""
        timestamp = tick['timestamp']
        price = tick['price']
        
        for tf in self.timeframes:
            candle_start = self._get_candle_start(timestamp, tf)
            
            if candle_start not in self.candle_buffers[tf]:
                self.candle_buffers[tf][candle_start] = {
                    'timestamp': candle_start,
                    'open': price,
                    'high': price,
                    'low': price,
                    'close': price,
                    'tick_count': 0,
                    'timeframe': tf
                }
            
            candle = self.candle_buffers[tf][candle_start]
            candle['high'] = max(candle['high'], price)
            candle['low'] = min(candle['low'], price)
            candle['close'] = price
            candle['tick_count'] += 1
    
    def _get_candle_start(self, timestamp: datetime, timeframe: str) -> datetime:
        """Calculate candle start time for given timeframe"""
        seconds = self.timeframe_seconds[timeframe]
        epoch = int(timestamp.timestamp())
        candle_epoch = (epoch // seconds) * seconds
        return datetime.fromtimestamp(candle_epoch)
    
    def get_completed_candles(self, timeframe: str, current_time: datetime) -> List[Dict]:
        """Get completed candles for a timeframe"""
        completed = []
        buffer = self.candle_buffers[timeframe]
        
        for candle_time, candle in list(buffer.items()):
            candle_end = candle_time + timedelta(seconds=self.timeframe_seconds[timeframe])
            if current_time >= candle_end:
                completed.append(candle)
                del buffer[candle_time]
        
        return completed


class HistoricalDataFetcher:
    """Fetch historical data from Deriv API"""
    
    def __init__(self, client: DerivWebSocketClient):
        self.client = client
        self.data_received = asyncio.Event()
        self.historical_data = []
        
    async def fetch_candles(self, symbol: str, timeframe: int, 
                           count: int = 5000, end_time: Optional[int] = None):
        """Fetch historical candles
        
        Args:
            symbol: Trading symbol (e.g., 'R_75')
            timeframe: Granularity in seconds (60, 300, 900, 3600, 14400, 86400)
            count: Number of candles to fetch
            end_time: End timestamp (epoch), defaults to now
        """
        self.data_received.clear()
        self.historical_data = []
        
        request = {
            "ticks_history": symbol,
            "adjust_start_time": 1,
            "count": count,
            "end": "latest" if end_time is None else end_time,
            "start": 1,
            "style": "candles",
            "granularity": timeframe
        }
        
        self.client.register_callback('candles', self._handle_candles)
        await self.client.send_request(request)
        
        # Wait for data with timeout
        try:
            await asyncio.wait_for(self.data_received.wait(), timeout=30)
            return self.historical_data
        except asyncio.TimeoutError:
            logger.error("Timeout waiting for historical data")
            return []
    
    async def _handle_candles(self, data: Dict):
        """Handle historical candle response"""
        try:
            candles = data.get('candles', [])
            
            for candle in candles:
                self.historical_data.append({
                    'timestamp': datetime.fromtimestamp(candle['epoch']),
                    'open': float(candle['open']),
                    'high': float(candle['high']),
                    'low': float(candle['low']),
                    'close': float(candle['close']),
                    'epoch': candle['epoch']
                })
            
            self.data_received.set()
            logger.info(f"Received {len(candles)} historical candles")
            
        except Exception as e:
            logger.error(f"Error handling candles: {e}")
            self.data_received.set()


class DataCollectionOrchestrator:
    """Main orchestrator for data collection"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.client = DerivWebSocketClient(config['app_id'])
        self.tick_collector = TickDataCollector(self.client, config['symbol'])
        self.candle_aggregator = CandleAggregator(config['timeframes'])
        self.historical_fetcher = HistoricalDataFetcher(self.client)
        self.storage_callback = None
        
    def set_storage_callback(self, callback: Callable):
        """Set callback for storing data"""
        self.storage_callback = callback
        
    async def start_collection(self):
        """Start real-time data collection"""
        await self.client.connect()
        await self.tick_collector.subscribe_ticks()
        
        # Start message receiver
        asyncio.create_task(self.client.receive_messages())
        
        # Start periodic data processing
        asyncio.create_task(self._process_data_loop())
        
        logger.info("Data collection started")
    
    async def _process_data_loop(self):
        """Periodically process and store data"""
        while True:
            await asyncio.sleep(self.config.get('storage_interval', 10))
            
            try:
                # Get buffered ticks
                ticks = self.tick_collector.get_buffered_ticks()
                
                # Aggregate into candles
                for tick in ticks:
                    self.candle_aggregator.add_tick(tick)
                
                # Get completed candles
                current_time = datetime.now()
                all_candles = []
                for tf in self.config['timeframes']:
                    candles = self.candle_aggregator.get_completed_candles(tf, current_time)
                    all_candles.extend(candles)
                
                # Store data if callback is set
                if self.storage_callback and (ticks or all_candles):
                    await self.storage_callback(ticks, all_candles)
                    logger.info(f"Stored {len(ticks)} ticks and {len(all_candles)} candles")
                    
            except Exception as e:
                logger.error(f"Error in data processing loop: {e}")
    
    async def fetch_historical(self, days_back: int = 30):
        """Fetch historical data"""
        logger.info(f"Fetching {days_back} days of historical data")
        
        timeframe_map = {
            '1min': 60,
            '5min': 300,
            '15min': 900,
            '1H': 3600,
            '4H': 14400,
            '1D': 86400
        }
        
        historical_data = {}
        
        for tf_name in self.config['timeframes']:
            tf_seconds = timeframe_map[tf_name]
            count = min(5000, int((days_back * 86400) / tf_seconds))
            
            data = await self.historical_fetcher.fetch_candles(
                self.config['symbol'],
                tf_seconds,
                count
            )
            
            historical_data[tf_name] = data
            logger.info(f"Fetched {len(data)} candles for {tf_name}")
            
        return historical_data


# Example usage
async def main():
    config = {
        'app_id': '1089',  # Free demo app_id
        'symbol': 'R_75',
        'timeframes': ['1min', '5min', '15min', '1H'],
        'storage_interval': 10
    }
    
    async def storage_callback(ticks, candles):
        """Example storage callback"""
        print(f"Storing {len(ticks)} ticks and {len(candles)} candles")
    
    orchestrator = DataCollectionOrchestrator(config)
    orchestrator.set_storage_callback(storage_callback)
    
    # Fetch historical data
    # historical = await orchestrator.fetch_historical(days_back=7)
    
    # Start real-time collection
    await orchestrator.start_collection()
    
    # Keep running
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())