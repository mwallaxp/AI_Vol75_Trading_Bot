"""
Database Storage Module for Vol75 Data
Supports PostgreSQL/TimescaleDB with optimized schema
"""

import asyncio
import logging
from turtle import pd
from typing import List, Dict, Optional
from datetime import datetime, timedelta
import asyncpg
from contextlib import asynccontextmanager
import pandas as pd

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manage PostgreSQL/TimescaleDB connections and operations"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.pool = None
        self.buffer_size = config.get('buffer_size', 1000)
        self.tick_buffer = []
        self.candle_buffer = []
        
    async def initialize(self):
        """Initialize database connection pool"""
        try:
            self.pool = await asyncpg.create_pool(
                host=self.config['host'],
                port=self.config['port'],
                user=self.config['user'],
                password=self.config['password'],
                database=self.config['database'],
                min_size=self.config.get('min_connections', 2),
                max_size=self.config.get('max_connections', 10),
                command_timeout=60
            )
            logger.info("Database pool created successfully")
            await self.create_schema()
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            raise
    
    async def create_schema(self):
        """Create database schema with TimescaleDB optimizations"""
        async with self.pool.acquire() as conn:
            # Enable TimescaleDB extension (if available)
            try:
                await conn.execute("CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;")
                logger.info("TimescaleDB extension enabled")
            except Exception as e:
                logger.warning(f"TimescaleDB not available: {e}")
            
            # Create ticks table
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS ticks (
                    timestamp TIMESTAMPTZ NOT NULL,
                    symbol VARCHAR(20) NOT NULL,
                    price DOUBLE PRECISION NOT NULL,
                    epoch BIGINT NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
            """)
            
            # Create candles table
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS candles (
                    timestamp TIMESTAMPTZ NOT NULL,
                    symbol VARCHAR(20) NOT NULL,
                    timeframe VARCHAR(10) NOT NULL,
                    open DOUBLE PRECISION NOT NULL,
                    high DOUBLE PRECISION NOT NULL,
                    low DOUBLE PRECISION NOT NULL,
                    close DOUBLE PRECISION NOT NULL,
                    tick_count INTEGER DEFAULT 0,
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    PRIMARY KEY (timestamp, symbol, timeframe)
                );
            """)
            
            # Try to create hypertables (TimescaleDB)
            try:
                await conn.execute("""
                    SELECT create_hypertable('ticks', 'timestamp',
                        if_not_exists => TRUE,
                        chunk_time_interval => INTERVAL '1 day'
                    );
                """)
                
                await conn.execute("""
                    SELECT create_hypertable('candles', 'timestamp',
                        if_not_exists => TRUE,
                        chunk_time_interval => INTERVAL '7 days'
                    );
                """)
                logger.info("Hypertables created successfully")
            except Exception as e:
                logger.warning(f"Hypertables not created: {e}")
            
            # Create indexes
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_ticks_timestamp 
                ON ticks (timestamp DESC);
            """)
            
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_ticks_symbol_timestamp 
                ON ticks (symbol, timestamp DESC);
            """)
            
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_candles_symbol_timeframe 
                ON candles (symbol, timeframe, timestamp DESC);
            """)
            
            # Create compression policy (TimescaleDB)
            try:
                await conn.execute("""
                    SELECT add_compression_policy('ticks',
                        INTERVAL '7 days',
                        if_not_exists => TRUE
                    );
                """)
                
                await conn.execute("""
                    SELECT add_compression_policy('candles',
                        INTERVAL '30 days',
                        if_not_exists => TRUE
                    );
                """)
                logger.info("Compression policies created")
            except Exception as e:
                logger.warning(f"Compression policies not created: {e}")
            
            logger.info("Database schema created successfully")
    
    async def store_ticks(self, ticks: List[Dict], flush: bool = False):
        """Store tick data with buffering"""
        self.tick_buffer.extend(ticks)
        
        if len(self.tick_buffer) >= self.buffer_size or flush:
            await self._flush_ticks()
    
    async def _flush_ticks(self):
        """Flush tick buffer to database"""
        if not self.tick_buffer:
            return
        
        try:
            async with self.pool.acquire() as conn:
                # Deduplicate ticks
                unique_ticks = self._deduplicate_ticks(self.tick_buffer)
                
                # Bulk insert
                await conn.executemany("""
                    INSERT INTO ticks (timestamp, symbol, price, epoch)
                    VALUES ($1, $2, $3, $4)
                    ON CONFLICT DO NOTHING
                """, [
                    (tick['timestamp'], tick['symbol'], tick['price'], tick['epoch'])
                    for tick in unique_ticks
                ])
                
                logger.info(f"Flushed {len(unique_ticks)} ticks to database")
                self.tick_buffer.clear()
                
        except Exception as e:
            logger.error(f"Error flushing ticks: {e}")
    
    def _deduplicate_ticks(self, ticks: List[Dict]) -> List[Dict]:
        """Remove duplicate ticks based on epoch"""
        seen = set()
        unique = []
        
        for tick in ticks:
            key = (tick['epoch'], tick['symbol'])
            if key not in seen:
                seen.add(key)
                unique.append(tick)
        
        return unique
    
    async def store_candles(self, candles: List[Dict], flush: bool = False):
        """Store candle data with buffering"""
        self.candle_buffer.extend(candles)
        
        if len(self.candle_buffer) >= self.buffer_size or flush:
            await self._flush_candles()
    
    async def _flush_candles(self):
        """Flush candle buffer to database"""
        if not self.candle_buffer:
            return
        
        try:
            async with self.pool.acquire() as conn:
                # Upsert candles (update if exists, insert if not)
                await conn.executemany("""
                    INSERT INTO candles 
                    (timestamp, symbol, timeframe, open, high, low, close, tick_count)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                    ON CONFLICT (timestamp, symbol, timeframe) 
                    DO UPDATE SET
                        high = GREATEST(candles.high, EXCLUDED.high),
                        low = LEAST(candles.low, EXCLUDED.low),
                        close = EXCLUDED.close,
                        tick_count = candles.tick_count + EXCLUDED.tick_count
                """, [
                    (
                        c['timestamp'], 
                        c.get('symbol', 'R_75'),
                        c['timeframe'],
                        c['open'], 
                        c['high'], 
                        c['low'], 
                        c['close'],
                        c.get('tick_count', 0)
                    )
                    for c in self.candle_buffer
                ])
                
                logger.info(f"Flushed {len(self.candle_buffer)} candles to database")
                self.candle_buffer.clear()
                
        except Exception as e:
            logger.error(f"Error flushing candles: {e}")
    
    async def get_candles(self, symbol: str, timeframe: str, 
                         start_time: datetime, end_time: datetime) -> List[Dict]:
        """Retrieve candles from database"""
        async with self.pool.acquire() as conn:
            rows = await conn.fetch("""
                SELECT timestamp, open, high, low, close, tick_count
                FROM candles
                WHERE symbol = $1 AND timeframe = $2
                    AND timestamp >= $3 AND timestamp <= $4
                ORDER BY timestamp ASC
            """, symbol, timeframe, start_time, end_time)
            
            return [dict(row) for row in rows]
    
    async def get_latest_candle(self, symbol: str, timeframe: str) -> Optional[Dict]:
        """Get most recent candle"""
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow("""
                SELECT timestamp, open, high, low, close, tick_count
                FROM candles
                WHERE symbol = $1 AND timeframe = $2
                ORDER BY timestamp DESC
                LIMIT 1
            """, symbol, timeframe)
            
            return dict(row) if row else None
    
    async def detect_gaps(self, symbol: str, timeframe: str, 
                         start_time: datetime, end_time: datetime) -> List[Dict]:
        """Detect missing data gaps"""
        timeframe_seconds = {
            '1min': 60, '5min': 300, '15min': 900,
            '1H': 3600, '4H': 14400, '1D': 86400
        }
        
        interval = timeframe_seconds.get(timeframe, 60)
        
        async with self.pool.acquire() as conn:
            rows = await conn.fetch("""
                WITH expected_times AS (
                    SELECT generate_series($3, $4, INTERVAL '1 second' * $5) AS expected_timestamp
                ),
                actual_times AS (
                    SELECT timestamp FROM candles
                    WHERE symbol = $1 AND timeframe = $2
                        AND timestamp >= $3 AND timestamp <= $4
                )
                SELECT et.expected_timestamp AS gap_start
                FROM expected_times et
                LEFT JOIN actual_times at ON et.expected_timestamp = at.timestamp
                WHERE at.timestamp IS NULL
                ORDER BY et.expected_timestamp
            """, symbol, timeframe, start_time, end_time, interval)
            
            gaps = []
            if rows:
                gap_start = rows[0]['gap_start']
                gap_end = gap_start
                
                for i in range(1, len(rows)):
                    current = rows[i]['gap_start']
                    if (current - gap_end).total_seconds() == interval:
                        gap_end = current
                    else:
                        gaps.append({'start': gap_start, 'end': gap_end})
                        gap_start = current
                        gap_end = current
                
                gaps.append({'start': gap_start, 'end': gap_end})
            
            return gaps
    
    async def get_statistics(self) -> Dict:
        """Get database statistics"""
        async with self.pool.acquire() as conn:
            tick_count = await conn.fetchval("SELECT COUNT(*) FROM ticks")
            candle_count = await conn.fetchval("SELECT COUNT(*) FROM candles")
            
            tick_date_range = await conn.fetchrow("""
                SELECT MIN(timestamp) as earliest, MAX(timestamp) as latest
                FROM ticks
            """)
            
            candle_date_range = await conn.fetchrow("""
                SELECT MIN(timestamp) as earliest, MAX(timestamp) as latest
                FROM candles
            """)
            
            return {
                'tick_count': tick_count,
                'candle_count': candle_count,
                'tick_date_range': dict(tick_date_range) if tick_date_range else None,
                'candle_date_range': dict(candle_date_range) if candle_date_range else None
            }
    
    async def close(self):
        """Close database connections"""
        # Flush remaining data
        await self._flush_ticks()
        await self._flush_candles()
        
        if self.pool:
            await self.pool.close()
            logger.info("Database pool closed")


# Parquet storage alternative
class ParquetStorage:
    """Alternative storage using Parquet files"""
    
    def __init__(self, base_path: str):
        self.base_path = base_path
        import os
        os.makedirs(base_path, exist_ok=True)
    
    async def store_candles(self, candles: List[Dict], symbol: str, timeframe: str):
        """Store candles to Parquet file"""
        import pandas as pd
        import pyarrow.parquet as pq
        import pyarrow as pa
        
        if not candles:
            return
        
        df = pd.DataFrame(candles)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Partition by date
        date_str = df['timestamp'].dt.date.iloc[0].strftime('%Y%m%d')
        filename = f"{self.base_path}/{symbol}_{timeframe}_{date_str}.parquet"
        
        # Convert to PyArrow table with compression
        table = pa.Table.from_pandas(df)
        pq.write_table(table, filename, compression='snappy')
        
        logger.info(f"Stored {len(candles)} candles to {filename}")
    
    async def read_candles(self, symbol: str, timeframe: str, 
                          start_date: str, end_date: str) -> pd.DataFrame:
        """Read candles from Parquet files"""
        import pandas as pd
        import pyarrow.parquet as pq
        from glob import glob
        
        pattern = f"{self.base_path}/{symbol}_{timeframe}_*.parquet"
        files = glob(pattern)
        
        dfs = []
        for file in files:
            df = pq.read_table(file).to_pandas()
            df = df[(df['timestamp'] >= start_date) & (df['timestamp'] <= end_date)]
            if not df.empty:
                dfs.append(df)
        
        return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


# Example usage
async def main():
    db_config = {
    'host': 'localhost',
    'port': 5432,
    'user': 'vol75_user',
    'password': 'vol75_pass',
    'database': 'vol75_db',
    'buffer_size': 1000
}

    
    db = DatabaseManager(db_config)
    await db.initialize()
    
    # Example: store ticks
    ticks = [
        {
            'timestamp': datetime.now(),
            'symbol': 'R_75',
            'price': 1234.56,
            'epoch': int(datetime.now().timestamp())
        }
    ]
    
    await db.store_ticks(ticks)
    
    # Get statistics
    stats = await db.get_statistics()
    print(f"Database statistics: {stats}")
    
    await db.close()


if __name__ == "__main__":
    asyncio.run(main())