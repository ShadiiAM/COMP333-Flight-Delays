"""Convert one BTS On-Time Performance monthly CSV to a zstd Parquet file.

Called by scripts/download_data.sh (bts_ontime). Reads the CSV as UTF-8; if a
file contains invalid UTF-8 (e.g. 2018-08 has one corrupted record with stray
byte-order-mark bytes in the airline fields), it is re-read as Latin-1, which
accepts every byte, so no record is dropped. The affected lines are reported.

Usage: python scripts/bts_csv_to_parquet.py <input.csv> <output.parquet>
"""

import sys

import duckdb


def bad_utf8_lines(path: str) -> list[int]:
    lines = []
    with open(path, "rb") as f:
        for number, line in enumerate(f, 1):
            try:
                line.decode("utf-8")
            except UnicodeDecodeError:
                lines.append(number)
    return lines


def convert(csv_path: str, out_path: str, encoding: str) -> None:
    duckdb.execute(
        f"COPY (SELECT * FROM read_csv('{csv_path}', header = true, sample_size = -1, encoding = '{encoding}')) "
        f"TO '{out_path}' (FORMAT parquet, COMPRESSION zstd)")


def main() -> None:
    csv_path, out_path = sys.argv[1], sys.argv[2]
    try:
        convert(csv_path, out_path, "utf-8")
    except duckdb.InvalidInputException as e:
        if "unicode" not in str(e).lower():
            raise
        print(f"WARNING: invalid UTF-8 on line(s) {bad_utf8_lines(csv_path)} of {csv_path}; reading as latin-1",
              file=sys.stderr)
        convert(csv_path, out_path, "latin-1")


if __name__ == "__main__":
    main()
