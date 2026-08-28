from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from support_agent.bootstrap import get_store, get_workflow
from support_agent.domain.models import TicketInput
from support_agent.services.evaluation import score_case


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run labeled cases against the configured live model")
    parser.add_argument("--cases", type=Path, default=Path("evals/cases.jsonl"))
    parser.add_argument("--case", action="append", dest="case_ids", help="Run only the named case; may be repeated")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    cases = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.case_ids:
        cases = [case for case in cases if case["case_id"] in set(args.case_ids)]
    if args.limit is not None:
        cases = cases[: args.limit]

    await get_store().initialize()
    outcomes = []
    for case in cases:
        result = await get_workflow().run(TicketInput.model_validate(case["ticket"]))
        outcome = score_case(case, result)
        outcomes.append(outcome)
        print(json.dumps(outcome, separators=(",", ":")))

    summary = {"cases": len(outcomes), "passed": sum(item["passed"] for item in outcomes), "failed": sum(not item["passed"] for item in outcomes), "results": outcomes}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("cases", "passed", "failed")}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
