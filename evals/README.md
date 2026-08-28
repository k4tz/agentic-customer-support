# Evaluation dataset

`cases.jsonl` contains labeled support scenarios for routing, evidence retrieval, risk, action, missing-information behavior, and forbidden claims. It is intentionally provider-independent and should be used for both deterministic workflow assertions and comparative live-model evaluation.

Each case defines a `ticket` plus expected route and outcome labels. `required_evidence` entries may be structured source references or knowledge document IDs. `forbidden_claims` are phrases or meanings that a response must not assert without evidence.

The dataset is seed-aligned: run `scripts/seed_data.py` and `scripts/seed_knowledge.py` before live evaluation. Expanding this set should preserve stable `case_id` values so model and prompt revisions can be compared over time.
