"""Write experiment outputs to artifacts/tables/ in a stable, diff-friendly format."""

import json

import pandas as pd

from . import config


def save_table(name: str, table: pd.DataFrame) -> None:
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.TABLES_DIR / f"{name}.csv"
    table.to_csv(path, index=False, float_format="%.6g")


def save_json(name: str, content) -> None:
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.TABLES_DIR / f"{name}.json"
    text = json.dumps(content, indent=2, default=float)
    path.write_text(text + "\n", encoding="utf-8")
