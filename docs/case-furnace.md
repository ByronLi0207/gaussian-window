# Furnace oxide thickness

A semiconductor process engineer wants to estimate how often the oxide film on
a silicon wafer falls outside the thickness limits. This production study used
168 thickness readings from 21 furnace runs. The limits are 460 and 660 angstroms.
[NIST/SEMATECH study and specification](https://www.itl.nist.gov/div898/handbook/ppc/section5/ppc511.htm)

AMD supplied the measurements. NIST published them. The bundled input CSV was
derived from the data downloaded on 2026-12-10. The NIST website use terms
permit copying unmarked information with credit. [Source file](https://www.itl.nist.gov/div898/software/dataplot/data/FURNACE.DAT) ·
[NIST website use terms](https://www.nist.gov/copyrights-disclaimers) · [Input CSV](../examples/furnace-input.csv)

## Install and prepare

Start in an empty directory with Python 3.11 or newer. Use your installed
Python version in the first command.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
pip install git+https://github.com/ByronLi0207/gaussian-window
curl -fsSL https://www.itl.nist.gov/div898/software/dataplot/data/FURNACE.DAT -o FURNACE.DAT
```

The file starts with 25 lines of notes, followed by a table with columns
separated by spaces. The fourth column is thickness in angstroms. Use all those
readings to calculate the sample mean and sample standard deviation. Write one
CSV row that treats all readings as one process.

```sh
python - <<'PY'
import csv
from pathlib import Path
from statistics import mean, stdev

lines = Path("FURNACE.DAT").read_text().splitlines()[25:]
values = [int(line.split()[3]) for line in lines if line.strip()]
with open("furnace-input.csv", "w", newline="") as output:
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["unit", "n", "lower", "upper", "loc", "scale"])
    writer.writerow(["angstrom", len(values), 460, 660, mean(values), stdev(values)])
PY
```

## Estimate yield

With the package installed, run this from the root of the cloned repository to use the bundled CSV.

```sh
gaussian-window examples/furnace-input.csv --quality
```

If you prepared the CSV in a separate directory, run this there.

```sh
gaussian-window furnace-input.csv --quality
```

Both commands produce the same output.

```csv
unit,n,lower,upper,loc,scale,yield_pct,below_ppm,above_ppm
angstrom,168,460,660,563.0357142857143,25.38467944223335,99.9908574268853,24.644564783832898,66.7811663631445
```

The normal model puts nearly all thicknesses inside the limits. It predicts
more parts per million above the upper limit than below the lower one. All 168
readings were inside the limits. The estimate combines all 21 runs. The
long-run reject rate remains uncertain, and the combined estimate cannot show
which runs or furnace zones need adjustment.
[Study conclusions](https://www.itl.nist.gov/div898/handbook/ppc/section5/ppc515.htm)
