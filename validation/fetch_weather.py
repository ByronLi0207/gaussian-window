"""Verify the frozen weather fixture or fetch its exact public source bytes."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

FILE = Path(__file__).resolve().parent / "data" / "hourly_temperature_2024_01.csv"
DIGEST = "62855fc3214369cbceb83f12da14c5ed190075909e79eaede225d3be7e7a1ddd"
URL = (
    "https://climate.weather.gc.ca/climate_data/bulk_data_e.html"
    "?format=csv&stationID=51442&Year=2024&Month=1&Day=1&timeframe=1&submit=Download+Data"
)


def verified(data: bytes) -> bytes:
    actual = sha256(data).hexdigest()
    if actual != DIGEST:
        raise SystemExit(f"Source revision differs from the frozen fixture (SHA-256 {actual}).")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Check and restore from the publisher")
    args = parser.parse_args()
    if args.fetch:
        request = Request(URL, headers={"User-Agent": "Gaussian-Window validation"})
        with urlopen(request, timeout=30) as response:
            data = verified(response.read())
        if not FILE.exists():
            FILE.parent.mkdir(parents=True, exist_ok=True)
            FILE.write_bytes(data)
        else:
            verified(FILE.read_bytes())
    else:
        verified(FILE.read_bytes())
    print(f"Verified {FILE.name}\nSHA-256 {DIGEST}")


if __name__ == "__main__":
    main()
