import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]

DATA = BASE_DIR / "data"

DATA.mkdir(
    exist_ok=True
)

DB = DATA / "reports.json"


def load_reports():

    if not DB.exists():
        return []

    try:
        return json.loads(
            DB.read_text(
                encoding="utf-8"
            )
        )

    except Exception:
        return []


def save_report(report):

    rows = load_reports()

    rows.append(report)

    DB.write_text(
        json.dumps(
            rows,
            indent=2
        ),
        encoding="utf-8"
    )