from __future__ import annotations

import asyncio

from support_agent.adapters.models import OpenAICompatibleModelGateway
from support_agent.config import Settings
from support_agent.domain.models import TicketInput


async def main() -> None:
    settings = Settings.from_env()
    settings.validate()
    result = await OpenAICompatibleModelGateway(settings).classify_extract(
        TicketInput(
            customer_id="cus_demo",
            subject="Charged twice",
            message="I was charged twice for my subscription and want the duplicate refunded.",
        )
    )
    print(result.value.model_dump_json(indent=2))
    print(f"model={result.model} calls={result.calls} output_tokens={result.output_tokens}")


if __name__ == "__main__":
    asyncio.run(main())
