from __future__ import annotations

import asyncio

from support_agent.bootstrap import get_store, get_workflow
from support_agent.domain.models import TicketInput


async def main() -> None:
    await get_store().initialize()
    result = await get_workflow().run(TicketInput(ticket_id="demo_duplicate_charge", customer_id="cus_demo", subject="Charged twice", message="I was charged twice for my subscription. Please refund the duplicate."))
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())
