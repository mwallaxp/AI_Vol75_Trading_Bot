import asyncio
from deriv_ws_client import DerivWSClient

from ml_deployment import LiveTradingOrchestrator
from live_trading_orchestrator import LiveTradingOrchestrator

APP_ID = 1089
API_TOKEN = "YOUR_DERIV_API_TOKEN"

async def example_3_live_simulation():
    api_client = DerivWSClient(APP_ID, API_TOKEN)
    await api_client.connect()

    orchestrator = LiveTradingOrchestrator(
        model_path="models/vol75_model.pkl",
        feature_config_path="configs/features.json",
        scaler_path="scalers/scaler.pkl",
        api_client=api_client,
        symbol="R_75",
        dry_run=True
    )

    await orchestrator.run()

if __name__ == "__main__":
    asyncio.run(example_3_live_simulation())
