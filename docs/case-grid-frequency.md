# British power grid frequency

The National Energy System Operator recorded grid frequency once per second.
A grid analyst compares 1–2 January 2021 against the usual 49.8–50.2 Hz band.
[January data](https://www.neso.energy/data-portal/system-frequency-data/january_2021_-_historic_frequency_data) [Operating limits](https://www.neso.energy/industry-information/industry-data-and-reports)

NESO publishes the timestamps in Greenwich Mean Time (GMT, UTC+00:00).
[Timestamp time zone](https://www.neso.energy/data-portal/system-frequency-data)

Supported by National Energy SO Open Data. [Open data licence](https://www.neso.energy/data-portal/neso-open-licence)

## Run the report

[Install the tool](../README.md#install). Run these commands in an empty directory.
The API returns the first 172,800 readings of January in about 6 MB.

Both output CSVs start with a UTF-8 byte order mark (BOM) and use CRLF line
endings. The output blocks show the visible text.

```sh
curl -fsSL 'https://api.neso.energy/api/3/action/datastore_search?resource_id=fe2502b8-7fef-4027-8399-550a0c84f415&sort=_id%20asc&limit=172800&records_format=csv' \
  -o frequency.json
python3 - <<'PY' > frequency.csv
import csv, json, sys

with open("frequency.json") as source:
    rows = csv.reader(json.load(source)["result"]["records"].splitlines())
writer = csv.writer(sys.stdout)
writer.writerow(["record_id", "dtm", "f", "Day"])
writer.writerows((record_id, dtm, f, dtm[:10]) for record_id, dtm, f in rows)
PY
printf 'Day,lower,upper\n2021-01-01,49.8,50.2\n2021-01-02,49.8,50.2\n' > limits.csv
gaussian-window frequency.csv --specs limits.csv --group-by Day --spec-key Day \
  --value-column f --unit Hz --output frequency-report.csv
cat frequency-report.csv
```

```text
Highest predicted total: 2021-01-02, 1737.4 PPM (mostly above the upper limit).
Wrote frequency-report.csv
Day,Unit,Lower limit,Upper limit,Sample count,Mean,Sample SD,Observed below,Observed above,Observed total,Predicted below (PPM),Predicted above (PPM),Predicted total (PPM),Ppk
2021-01-02,Hz,49.8,50.2,86400,50.0007933796,0.0638561899739,0,0,0,831.961851289,905.442972556,1737.40482384,1.03987110439
2021-01-01,Hz,49.8,50.2,86400,49.9967962384,0.0576682037969,1,0,1,321.778117696,212.80640147,534.584519166,1.13752019003
```

The model puts 1,737 readings per million outside the band on 2 January.
All readings that day stayed inside. The recheck file shows the dip on 1 January.

```sh
gaussian-window frequency.csv --specs limits.csv --group-by Day --spec-key Day \
  --value-column f --date-column dtm --unit Hz --recheck \
  --trace-columns record_id --output frequency-recheck.csv
cat frequency-recheck.csv
```

```text
1 of 172800 readings outside limits (1 below, 0 above).
Wrote frequency-recheck.csv
Week,Day,record_id,Timestamp,Reading (f),Lower limit,Upper limit,Outside limit,Unit
2020-W53,2021-01-01,60405,2021-01-01T16:46:44,49.799,49.8,50.2,Below,Hz
```

Consecutive readings can move together. The normal model estimates a share of
readings, and the recheck lists individual seconds. The tool cannot estimate
how often separate grid events occur, explain the dip or forecast other days.
