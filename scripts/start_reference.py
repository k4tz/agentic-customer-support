from __future__ import annotations

import asyncio

import uvicorn

from seed_data import seed
from support_agent.config import Settings


if __name__ == "__main__":
    settings = Settings.from_env()
    asyncio.run(seed(settings.customer_data_dsn))
    uvicorn.run("support_agent.api.app:app", host="0.0.0.0", port=8000)
