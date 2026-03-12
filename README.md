# Text to QueryDsl

## Setup
Run `uv sync`

## Evalute
For evaluating schema linking, run `uv run ./evaluation/schema_linking.py`
For evaluating query generation, run `uv run ./evaluation/querydsl_generation.py`
For evaluating dataset statistics, run `uv run ./evaluation/dataset_entries.py`

## Run Pipeline
Need to set `DEEPSEEK_API_KEY` in `.env` file
For running across all datasets, run `dotenv -- uv run ./run_all.py`