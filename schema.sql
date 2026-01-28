-- Vol75 Trading Bot Database Schema
-- Optimized for PostgreSQL with TimescaleDB extension

-- Enable TimescaleDB extension (optional but recommended)
CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;

-- Create database (run as superuser)
-- CREATE DATABASE trading_db;
-- CREATE USER trading_user WITH PASSWORD 'your_secure_password';
-- GRANT ALL PRIVILEGES ON DATABASE trading_db TO trading_user;

-- Connect to trading_db
-- \c trading_db

-- ============================================
-- TICK DATA TABLE
-- ============================================
CREATE TABLE IF NOT EXISTS ticks (
    timestamp TIMESTAMPTZ NOT NULL,
    symbol VARCHAR(20) NOT NULL,
    price DOUBLE PRECISION NOT NULL,
    epoch BIGINT NOT NULL,
    bid DOUBLE PRECISION,
    ask DOUBLE PRECISION,
    spread DOUBLE PRECISION,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    CONSTRAINT ticks_unique UNIQUE (epoch, symbol)
);

-- Create hypertable for time-series optimization (TimescaleDB)
-- Chunk interval of 1 day for tick data
SELECT create_hypertable('ticks', 'timestamp', 
    if_not_exists => TRUE,
    chunk_time_interval => INTERVAL '1 day'
);

-- ============================================
-- CANDLE DATA TABLE (OHLCV)
-- ============================================
CREATE TABLE IF NOT EXISTS candles (
    timestamp TIMESTAMPTZ NOT NULL,
    symbol VARCHAR(20) NOT NULL,
    timeframe VARCHAR(10) NOT NULL,
    open DOUBLE PRECISION NOT NULL,
    high DOUBLE PRECISION NOT NULL,
    low DOUBLE PRECISION NOT NULL,
    close DOUBLE PRECISION NOT NULL,
    volume BIGINT DEFAULT 0,
    tick_count INTEGER DEFAULT 0,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (timestamp, symbol, timeframe)
);

-- Create hypertable for candles
-- Chunk interval of 7 days for candle data
SELECT create_hypertable('candles', 'timestamp',
    if_not_exists => TRUE,
    chunk_time_interval => INTERVAL '7 days'
);

-- ============================================
-- INDEXES FOR PERFORMANCE
-- ============================================

-- Ticks table indexes
CREATE INDEX IF NOT EXISTS idx_ticks_timestamp 
    ON ticks (timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_ticks_symbol_timestamp 
    ON ticks (symbol, timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_ticks_epoch 
    ON ticks (epoch DESC);

-- Candles table indexes
CREATE INDEX IF NOT EXISTS idx_candles_symbol_timeframe 
    ON candles (symbol, timeframe, timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_candles_timeframe 
    ON candles (timeframe, timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_candles_symbol 
    ON candles (symbol, timestamp DESC);

-- ============================================
-- COMPRESSION POLICIES (TimescaleDB)
-- ============================================

-- Compress tick data older than 7 days
SELECT add_compression_policy('ticks', 
    INTERVAL '7 days',
    if_not_exists => TRUE
);

-- Compress candle data older than 30 days
SELECT add_compression_policy('candles',
    INTERVAL '30 days', 
    if_not_exists => TRUE
);

-- ============================================
-- RETENTION POLICIES (Optional)
-- ============================================

-- Drop tick data older than 1 year (optional)
-- SELECT add_retention_policy('ticks', 
--     INTERVAL '365 days',
--     if_not_exists => TRUE
-- );

-- Keep candle data indefinitely or set retention as needed
-- SELECT add_retention_policy('candles',
--     INTERVAL '730 days',  -- 2 years
--     if_not_exists => TRUE
-- );

-- ============================================
-- MATERIALIZED VIEWS FOR ANALYTICS
-- ============================================

-- Daily statistics view
CREATE MATERIALIZED VIEW IF NOT EXISTS daily_stats AS
SELECT 
    DATE(timestamp) as trade_date,
    symbol,
    COUNT(*) as tick_count,
    MIN(price) as min_price,
    MAX(price) as max_price,
    AVG(price) as avg_price,
    STDDEV(price) as price_stddev,
    (MAX(price) - MIN(price)) / MIN(price) * 100 as daily_range_pct
FROM ticks
GROUP BY DATE(timestamp), symbol
ORDER BY trade_date DESC, symbol;

-- Create index on materialized view
CREATE INDEX IF NOT EXISTS idx_daily_stats_date 
    ON daily_stats (trade_date DESC);

-- Refresh policy for materialized view (TimescaleDB)
-- Refresh every hour
SELECT add_continuous_aggregate_policy('daily_stats',
    start_offset => INTERVAL '3 days',
    end_offset => INTERVAL '1 hour',
    schedule_interval => INTERVAL '1 hour',
    if_not_exists => TRUE
);

-- ============================================
-- UTILITY VIEWS
-- ============================================

-- Latest candles for each timeframe
CREATE OR REPLACE VIEW latest_candles AS
SELECT DISTINCT ON (symbol, timeframe)
    symbol,
    timeframe,
    timestamp,
    open,
    high,
    low,
    close,
    tick_count
FROM candles
ORDER BY symbol, timeframe, timestamp DESC;

-- Data quality check view
CREATE OR REPLACE VIEW data_quality AS
SELECT
    'ticks' as table_name,
    COUNT(*) as total_records,
    MIN(timestamp) as earliest_record,
    MAX(timestamp) as latest_record,
    MAX(timestamp) - MIN(timestamp) as time_span,
    COUNT(DISTINCT symbol) as unique_symbols
FROM ticks
UNION ALL
SELECT
    'candles' as table_name,
    COUNT(*) as total_records,
    MIN(timestamp) as earliest_record,
    MAX(timestamp) as latest_record,
    MAX(timestamp) - MIN(timestamp) as time_span,
    COUNT(DISTINCT symbol) as unique_symbols
FROM candles;

-- ============================================
-- STORED PROCEDURES
-- ============================================

-- Function to detect gaps in candle data
CREATE OR REPLACE FUNCTION detect_candle_gaps(
    p_symbol VARCHAR,
    p_timeframe VARCHAR,
    p_start_time TIMESTAMPTZ,
    p_end_time TIMESTAMPTZ
)
RETURNS TABLE (
    gap_start TIMESTAMPTZ,
    gap_end TIMESTAMPTZ,
    missing_candles INTEGER
) AS $$
DECLARE
    v_interval INTERVAL;
BEGIN
    -- Determine interval based on timeframe
    v_interval := CASE p_timeframe
        WHEN '1min' THEN INTERVAL '1 minute'
        WHEN '5min' THEN INTERVAL '5 minutes'
        WHEN '15min' THEN INTERVAL '15 minutes'
        WHEN '1H' THEN INTERVAL '1 hour'
        WHEN '4H' THEN INTERVAL '4 hours'
        WHEN '1D' THEN INTERVAL '1 day'
        ELSE INTERVAL '1 hour'
    END;
    
    RETURN QUERY
    WITH expected_times AS (
        SELECT generate_series(p_start_time, p_end_time, v_interval) AS expected_time
    ),
    actual_times AS (
        SELECT timestamp 
        FROM candles
        WHERE symbol = p_symbol 
            AND timeframe = p_timeframe
            AND timestamp BETWEEN p_start_time AND p_end_time
    ),
    gaps AS (
        SELECT 
            et.expected_time,
            LEAD(et.expected_time) OVER (ORDER BY et.expected_time) as next_time
        FROM expected_times et
        LEFT JOIN actual_times at ON et.expected_time = at.timestamp
        WHERE at.timestamp IS NULL
    )
    SELECT 
        expected_time as gap_start,
        next_time as gap_end,
        EXTRACT(EPOCH FROM (next_time - expected_time)) / EXTRACT(EPOCH FROM v_interval) as missing_candles
    FROM gaps
    WHERE next_time IS NOT NULL;
END;
$$ LANGUAGE plpgsql;

-- Function to calculate moving averages
CREATE OR REPLACE FUNCTION calculate_sma(
    p_symbol VARCHAR,
    p_timeframe VARCHAR,
    p_period INTEGER,
    p_lookback INTEGER DEFAULT 100
)
RETURNS TABLE (
    timestamp TIMESTAMPTZ,
    close_price DOUBLE PRECISION,
    sma DOUBLE PRECISION
) AS $$
BEGIN
    RETURN QUERY
    SELECT 
        c.timestamp,
        c.close,
        AVG(c.close) OVER (
            ORDER BY c.timestamp 
            ROWS BETWEEN p_period - 1 PRECEDING AND CURRENT ROW
        ) as sma
    FROM candles c
    WHERE c.symbol = p_symbol 
        AND c.timeframe = p_timeframe
    ORDER BY c.timestamp DESC
    LIMIT p_lookback;
END;
$$ LANGUAGE plpgsql;

-- ============================================
-- TRIGGERS
-- ============================================

-- Update updated_at timestamp on candle updates
CREATE OR REPLACE FUNCTION update_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER candles_updated_at
    BEFORE UPDATE ON candles
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at();

-- ============================================
-- GRANTS
-- ============================================

-- Grant permissions to trading_user
GRANT SELECT, INSERT, UPDATE, DELETE ON ticks TO trading_user;
GRANT SELECT, INSERT, UPDATE, DELETE ON candles TO trading_user;
GRANT SELECT ON daily_stats TO trading_user;
GRANT SELECT ON latest_candles TO trading_user;
GRANT SELECT ON data_quality TO trading_user;
GRANT EXECUTE ON FUNCTION detect_candle_gaps TO trading_user;
GRANT EXECUTE ON FUNCTION calculate_sma TO trading_user;

-- ============================================
-- SAMPLE QUERIES
-- ============================================

-- Get last 100 ticks
-- SELECT * FROM ticks ORDER BY timestamp DESC LIMIT 100;

-- Get last 1H candles for the last day
-- SELECT * FROM candles 
-- WHERE timeframe = '1H' 
--     AND timestamp >= NOW() - INTERVAL '1 day'
-- ORDER BY timestamp DESC;

-- Check data quality
-- SELECT * FROM data_quality;

-- Detect gaps in 1H candles for last 7 days
-- SELECT * FROM detect_candle_gaps('R_75', '1H', NOW() - INTERVAL '7 days', NOW());

-- Calculate 20-period SMA
-- SELECT * FROM calculate_sma('R_75', '1H', 20, 100);

-- Get daily price ranges
-- SELECT * FROM daily_stats ORDER BY trade_date DESC LIMIT 30;