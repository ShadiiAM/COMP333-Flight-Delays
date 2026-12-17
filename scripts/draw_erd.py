"""Draw the ERD of the clean + features layers from the DuckDB catalog.

Reads the PRIMARY KEY / FOREIGN KEY constraints declared in
data/processed/flights.duckdb (sql/pipeline/02_clean.sql, 03_features.sql),
so the diagram always matches the database. Writes figures/erd.dot and renders
figures/erd.svg + figures/erd.png with Graphviz (`brew install graphviz`).

Usage:  uv run python scripts/draw_erd.py
"""

from __future__ import annotations

import html
import shutil
import subprocess
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_db import DB_PATH, ROOT  # noqa: E402

OUT = ROOT / "figures" / "erd"

# table -> (source datasets shown under the name, header colour, max non-key columns shown)
TABLES = {
    "flights_clean":       ("BTS On-Time Performance (TranStats)", "#F4B183", 8),
    "flight_features":     ("derived — model input (gold)", "#A9D18E", 10),
    "weather_daily":       ("GHCN-Daily + Meteostat, per airport (resolved)", "#9DC3E6", 99),
    "dim_city":            ("BTS city names + Meteostat cities", "#BDD7EE", 99),
    "dim_airport":         ("BTS airports + OurAirports + nearest GHCN station", "#BDD7EE", 99),
    "dim_weather_station": ("GHCN-Daily (NOAA) + Meteostat", "#BDD7EE", 99),
    "dim_airline":         ("Flight Delay and Causes + manual", "#BDD7EE", 99),
}

# Short, readable column types.
TYPE_ABBR = {"VARCHAR": "varchar", "DOUBLE": "double", "INTEGER": "int", "BIGINT": "bigint",
             "BOOLEAN": "bool", "DATE": "date"}


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    cons = con.execute("""
        SELECT table_name, constraint_type, constraint_column_names, referenced_table, referenced_column_names
        FROM duckdb_constraints() WHERE constraint_type IN ('PRIMARY KEY', 'FOREIGN KEY')""").fetchall()
    pk = {t: set(cols) for t, kind, cols, _, _ in cons if kind == "PRIMARY KEY"}
    fks = [(t, cols, ref, ref_cols) for t, kind, cols, ref, ref_cols in cons if kind == "FOREIGN KEY"]
    fk_cols: dict[str, set[str]] = {}
    for t, cols, _, _ in fks:
        fk_cols.setdefault(t, set()).update(cols)

    lines = ['digraph ERD {',
             '  graph [rankdir=LR, splines=spline, nodesep=0.5, ranksep=1.1, fontname="Helvetica", '
             'label="Flight delay & weather — clean (silver) and features (gold) layers\\n'
             'PK = primary key, FK = foreign key; crow\'s foot = many side", labelloc=t, fontsize=16];',
             '  node [shape=plaintext, fontname="Helvetica", fontsize=11];',
             '  edge [fontname="Helvetica", fontsize=9, color="#555555", dir=both, arrowtail=crow, arrowhead=tee];']

    for table, (source, colour, max_other) in TABLES.items():
        cols = con.execute("""SELECT column_name, data_type FROM duckdb_columns()
                              WHERE table_name = ? ORDER BY column_index""", [table]).fetchall()
        n_rows = con.execute(f'SELECT count(*) FROM "{table}"').fetchall()[0][0]
        keys = [c for c in cols if c[0] in pk.get(table, set()) | fk_cols.get(table, set())]
        others = [c for c in cols if c not in keys]
        shown = keys + others[:max_other]
        rows = [f'<TR><TD BGCOLOR="{colour}" COLSPAN="3"><B>{table}</B><BR/>'
                f'<FONT POINT-SIZE="9">{html.escape(source)} · {n_rows:,} rows</FONT></TD></TR>']
        for name, dtype in shown:
            tags = []
            if name in pk.get(table, set()):
                tags.append("PK")
            if name in fk_cols.get(table, set()):
                tags.append("FK")
            label = f"<B>{name}</B>" if "PK" in tags else name
            rows.append(f'<TR><TD ALIGN="LEFT" PORT="{name}">{label}</TD>'
                        f'<TD ALIGN="LEFT"><FONT COLOR="#666666">{TYPE_ABBR.get(dtype, dtype.lower())}</FONT></TD>'
                        f'<TD ALIGN="LEFT" PORT="{name}_out"><FONT COLOR="#C00000">{" ".join(tags) or "&#160;"}</FONT></TD></TR>')
        if len(others) > max_other:
            rows.append(f'<TR><TD ALIGN="LEFT" COLSPAN="3"><I>… {len(others) - max_other} more columns</I></TD></TR>')
        lines.append(f'  {table} [label=<<TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">'
                     + "".join(rows) + "</TABLE>>];")

    for table, cols, ref, ref_cols in fks:
        if table in TABLES and ref in TABLES:
            label = ", ".join(cols) if cols == ref_cols else ", ".join(f"{a}→{b}" for a, b in zip(cols, ref_cols))
            arrowtail = "teeodot" if table == "flight_features" else "crow"  # 1:0..1 for the gold row
            # Leave the child row on its right edge, enter the parent row on its left edge (rankdir=LR).
            lines.append(f'  {table}:"{cols[0]}_out":e -> {ref}:"{ref_cols[0]}":w [label="{label}", arrowtail={arrowtail}];')
    lines.append("}")
    con.close()

    OUT.parent.mkdir(exist_ok=True)
    dot_path = OUT.with_suffix(".dot")
    dot_path.write_text("\n".join(lines))
    print(f"wrote {dot_path.relative_to(ROOT)}")
    if not shutil.which("dot"):
        raise SystemExit("Graphviz 'dot' not found — brew install graphviz")
    for fmt, extra in (("svg", []), ("png", ["-Gdpi=200"])):
        target = OUT.with_suffix(f".{fmt}")
        subprocess.run(["dot", f"-T{fmt}", *extra, str(dot_path), "-o", str(target)], check=True)
        print(f"wrote {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
