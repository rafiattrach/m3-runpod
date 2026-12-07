"""Fetch the EHRSQL 2024 MIMIC-IV database and convert it to DuckDB for M3.

EHRSQL ships its own build of the open MIMIC-IV demo, with timestamps shifted so
that "now" is 2100-12-31. The benchmark's gold answers are computed on this file,
and the M3 paper ran on it too, so we use the same one.

    uv run python scripts/get_data.py
"""

import urllib.request
from pathlib import Path

import duckdb

URL = "https://raw.githubusercontent.com/glee4810/ehrsql-2024/master/data/mimic_iv/mimic_iv.sqlite"
DATA = Path(__file__).resolve().parents[1] / "data"
SQLITE = DATA / "mimic_iv.sqlite"
DUCK = DATA / "ehrsql_mimic_iv.duckdb"


def main() -> None:
    DATA.mkdir(exist_ok=True)
    if not SQLITE.exists():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, SQLITE)
    DUCK.unlink(missing_ok=True)
    con = duckdb.connect(str(DUCK))
    con.sql("INSTALL sqlite; LOAD sqlite;")
    con.sql(f"ATTACH '{SQLITE}' AS s (TYPE sqlite, READ_ONLY)")
    tables = [
        t
        for (t,) in con.sql(
            "SELECT table_name FROM duckdb_tables() WHERE database_name = 's'"
        ).fetchall()
    ]
    for t in tables:
        con.sql(f'CREATE TABLE "{t}" AS SELECT * FROM s."{t}"')
    con.sql("DETACH s")
    con.close()
    print(f"wrote {DUCK} ({len(tables)} tables)")
    print(f"add to .env: M3_DB_PATH={DUCK}")


if __name__ == "__main__":
    main()
