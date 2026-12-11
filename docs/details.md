# Inspection workflows and numerical methods

- Estimate yield, rank groups of gage readings, or list readings for recheck. [Inspection workflows](#inspection-workflows)
- Calculate the mean and variance within narrow normal intervals, use the Python API, or repeat the accuracy checks. [Numerical methods and validation](#numerical-methods-and-validation)

## Inspection workflows

Install the package and run these examples from the root of the cloned repository. [Installation](../README.md#install) [Wafer thickness case](case-furnace.md#estimate-yield)

Another worked case compares two phases of a piston ring process. [Piston ring case](case-piston-rings.md)
Compare two days of British power grid frequency against the normal operating limits. [Grid frequency case](case-grid-frequency.md)

### Prepare a CSV

Supply four columns in measurement units. `lower` and `upper` are the specification limits. `loc` and `scale` are the process mean and positive standard deviation. Estimate them from representative measurements taken before screening. Check that the process is stable and the normal model fits those measurements. Estimates from accepted parts alone can misstate yield. [NIST process capability handbook](https://www.itl.nist.gov/div898/handbook/pmc/section1/pmc16.htm)

The command ignores case and surrounding spaces in headers. Choose one header per option and a different column for each value. If your file already has a column named `yield_pct` or another name the command adds, rename that column or use `--prefix` to give the new columns different names. [Prefix example](#prefix-result-headers)

Save the CSV as UTF-8. Use a period for decimals, as in `0.125`. You can group thousands with commas, as in `"1,250.00"`. Put any field that contains a comma in quotes.

Each row needs all four numeric values. On invalid input the command exits with status 2 and writes no CSV. Row errors identify the file, line and column.

### Get a quality report

Use `--quality` to keep the source columns and append `yield_pct` for estimated percent within spec, then `below_ppm` and `above_ppm` for estimated parts per million beyond each limit. Use the [column options](#map-your-csv-headers) if your export uses different headers.

#### Save a scored CSV

Run from the checkout to score the [example CSV](../examples/inspection-windows.csv). The command accepts narrow, wide and one-sided windows. Use `-inf` for an open lower bound and `inf` for an open upper bound.

```sh
gaussian-window examples/inspection-windows.csv --quality > scored.csv
cat scored.csv
```

```csv
lot,Lower,Upper,Loc,Scale,yield_pct,below_ppm,above_ppm
SH-17,"1,249.50","1,250.50","1,250.00",0.125,99.99366575163337,31.671241833119957,31.671241833119957
SH-18,"1,250.390","1,250.395","1,250.00",0.125,0.011540950544391576,999095.7448001802,788.8456943759683
SH-19,"1,249.70",inf,"1,250.00",0.125,99.18024640753957,8197.535924604279,0.0
```

Omit `> scored.csv` to print the report in the terminal.

#### Add conditional moments

Use `--details` to include three more columns. `mean` and `variance` describe the parts within the limits, in measurement units and squared units respectively. `log_mass` is the natural log of the probability that a part meets the limits. Small rates can appear in scientific notation and may round to zero.

```sh
gaussian-window examples/inspection-windows.csv --details
```

```csv
lot,Lower,Upper,Loc,Scale,yield_pct,below_ppm,above_ppm,mean,variance,log_mass
SH-17,"1,249.50","1,250.50","1,250.00",0.125,99.99366575163337,31.671241833119957,31.671241833119957,1250.0,0.015608270162069907,-6.334448988607816e-05
SH-18,"1,250.390","1,250.395","1,250.00",0.125,0.011540950544391576,999095.7448001802,788.8456943759683,1250.39244768321,2.0815802358421605e-06,-9.067023837751126
SH-19,"1,249.70",inf,"1,250.00",0.125,99.18024640753957,8197.535924604279,0.0,1250.0028224534503,0.014770297721396451,-0.008231320482321551
```

#### Prefix result headers

`--prefix gw_` on its own selects `gw_yield_pct`, `gw_below_ppm` and `gw_above_ppm`. Combine it with `--details` to include `gw_mean`, `gw_variance` and `gw_log_mass`. The prefix applies to every result header and includes any separator you supply.

```sh
gaussian-window examples/inspection-windows.csv --details --prefix gw_
```

The header and the SH-18 row show the renamed columns.

```csv
lot,Lower,Upper,Loc,Scale,gw_yield_pct,gw_below_ppm,gw_above_ppm,gw_mean,gw_variance,gw_log_mass
SH-18,"1,250.390","1,250.395","1,250.00",0.125,0.011540950544391576,999095.7448001802,788.8456943759683,1250.39244768321,2.0815802358421605e-06,-9.067023837751126
```

Use `--prefix model_` to label the estimates when you pass the file on.

### Map your CSV headers

If your export uses different headers, use the options below to specify the columns for the limits, mean and standard deviation. This synthetic fill-weight export uses grams. The command adds the estimated yield and the rates below and above the limits. Add `--details` to also get the mean and variance of parts within the limits, plus `log_mass`. [Example CSV](../examples/quality-export.csv)

```sh
gaussian-window examples/quality-export.csv --lower-column LSL --upper-column USL --loc-column Mean --scale-column StdDev
```

```csv
Lot,LSL,USL,Mean,StdDev,Unit,yield_pct,below_ppm,above_ppm
F24-017,"1,245.00","1,255.00","1,250.00",0.750,g,99.99999999738321,1.3083924686053005e-05,1.3083924686053005e-05
F24-018,"1,245.00","1,255.00","1,253.25",0.850,g,98.0244426611219,1.4230151887996854e-16,19755.57338878103
F24-019,"1,245.00",inf,"1,246.50",0.500,g,99.86501019683699,1349.8980316300956,0.0
```

### Report raw gage readings

Check the available options with `gaussian-window --help`. The help includes these report options.

```text
  --specs CSV           specification table for raw data
  --group-by HEADER [HEADER ...]
                        measurement headers that identify a group
```

Build a weekly shaft diameter report from 36 example readings taken before inspection sorting. Run from the checkout. [Synthetic gage export](../examples/gage-export.csv) and [synthetic drawing limits](../examples/shaft-specs.csv).

Pass the unit shared by the readings and limits with `--unit`, such as `--unit mm` for millimeters.

```sh
gaussian-window examples/gage-export.csv --specs examples/shaft-specs.csv \
  --group-by Machine PartNo SpecRev --spec-key PartNo SpecRev \
  --value-column OD_mm --date-column MeasuredAt --unit mm \
  --lower-column LSL_mm --upper-column USL_mm --output shaft-week.csv
```

```text
Highest predicted total: 2026-W49 / LATHE-03 / SFT-25 / C, 130660 PPM (mostly below the lower limit).
Predicted PPM and Ppk are point estimates. Rankings based on few readings per group are unreliable.
Wrote shaft-week.csv
```

The header and first row of `shaft-week.csv` appear below.

```csv
Week,Machine,PartNo,SpecRev,Unit,Lower limit,Upper limit,Sample count,Mean,Sample SD,Observed below,Observed above,Observed total,Predicted below (PPM),Predicted above (PPM),Predicted total (PPM),Ppk
2026-W49,LATHE-03,SFT-25,C,mm,24.950,25.050,12,24.9684166667,0.0163954446741,2,0,2,130659.406709,0.324599056488,130659.731308,0.374426495342
```

Each row covers one machine, part and drawing revision for the ISO week. Use one row in the limits CSV per `--spec-key`. The specification keys must also be in `--group-by`. The command matches header names without regard to case or surrounding spaces. It matches key values exactly and carries the group keys into the report.

Use UTF-8, decimal points and quoted thousands separators. Blank lines are accepted. The date column accepts ISO dates and timestamps, or `MM/DD/YYYY` and `YYYY/MM/DD` with an optional time such as `15:25:00`. Add `--week 2026-W49` to rank only that ISO week. Supply `--date-column` with `--week`. Omit `--date-column` to pool all dates within each group.

The CSV includes the observed counts, limits, unit, sample mean and sample standard deviation. Readings on either limit are within spec. Predicted parts per million (PPM) come from a normal model fitted with the sample mean and sample standard deviation. Ppk is the smaller of `(mean - lower limit) / (3 × sample SD)` and `(upper limit - mean) / (3 × sample SD)`.

Even for stable, normally distributed processes, PPM and Ppk estimates can vary widely from one small sample to the next. With 12 readings per machine in this example, use the ranking to prioritize follow-up. Check process stability and normal fit and collect more independent readings before judging capability. [Process capability guidance](https://www.itl.nist.gov/div898/handbook/pmc/section1/pmc16.htm)

A group with one reading has no sample standard deviation. A group with several identical readings has a sample standard deviation of zero. Both groups show observed counts and appear after groups with predictions. Their predicted PPM and Ppk cells are blank. The CSV leaves out `Sample SD` if every group's value is blank. It leaves out the predicted PPM and Ppk columns if no group has a prediction.

Both formats sort by predicted total PPM, highest first. To keep leading zeros in identifiers, import the CSV into Excel and set the key columns to Text.

Use `--output shaft-week.md` in the first command to write a table you can paste into a weekly report. Above the table, the report lists the file names and unit and explains how it made the predictions. If the report covers one ISO week, the week appears above the table. If it covers several weeks, the table has a `Week` column. A weekly CSV always includes `Week` so you can combine files across weeks.

ISO week 2026-W49.

Limits in mm.
Readings from gage-export.csv. Limits from shaft-specs.csv.
Predicted PPM assumes a normal distribution for each group, fitted using its sample mean and sample standard deviation.
Observed shows out-of-spec count / sample count (below, above).

Predicted PPM and Ppk are point estimates. Rankings based on few readings per group are unreliable.

| Machine | PartNo | SpecRev | LSL | USL | Observed | Predicted total (PPM) | Ppk |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LATHE-03 | SFT-25 | C | 24.950 | 25.050 | 2/12 (2, 0) | 130660 (below) | 0.374 |
| LATHE-02 | SFT-25 | C | 24.950 | 25.050 | 1/12 (0, 1) | 106468 (above) | 0.415 |
| LATHE-01 | SFT-25 | C | 24.950 | 25.050 | 0/12 (0, 0) | 186.802 (equal tails) | 1.25 |

If you already have `shaft-week.csv`, you can build the same table from its rows. Use the original files to include their names and the fit description above the table.

```sh
gaussian-window shaft-week.csv --output shaft-week.md
```

#### Read specifications inline

Omit `--specs` when the readings file includes `Lower` and `Upper` (also `LSL` and `USL`) or `Nominal`, `LowTol` and `HighTol`. The limits are nominal minus the magnitude of `LowTol` and nominal plus nonnegative `HighTol`. A separate `--specs` file also accepts these headers. Exact headers take priority over aliases, and the summary identifies inline or automatically mapped limit columns. If both layouts depend on aliases, keep only the intended layout or select the direct limits with `--lower-column` and `--upper-column`. Supply `--spec-key` when the limits should agree across groups that share a part and drawing revision.

The [CMM export](../examples/cmm-export.csv) includes an unused probe column, U.S. timestamps, a blank reading and a text error. Blank, non-numeric and non-finite readings are skipped and counted in the summary. With `--week`, dates are checked first to determine which rows belong to the selected week.

```sh
gaussian-window examples/cmm-export.csv --group-by Machine PartNo SpecRev \
  --spec-key PartNo SpecRev --value-column OD_mm --date-column MeasuredAt \
  --unit mm --output cmm-week.md
```

```text
Highest predicted total: 2026-W50 / CMM-02 / SFT-25 / C, 407503 PPM (mostly below the lower limit).
Predicted PPM and Ppk are point estimates. Rankings based on few readings per group are unreliable.
Limit columns in cmm-export.csv: Nominal, LowTol, HighTol.
Skipped 2 readings with blank or non-numeric values.
Wrote cmm-week.md
```

#### Report observed waits against one threshold

Use `--observed-above LIMIT` to report P50, P90, and the count and percentage of usable readings strictly above a single threshold in the same unit as the readings. Each percentile uses nearest rank, the reading at rank `ceil(p * n)` in ascending order for fraction `p` and sample size `n`.

Run the [synthetic emergency department export](../examples/ed-waits.csv) with precomputed minutes to physician initial assessment and a local 120-minute threshold.

```sh
gaussian-window examples/ed-waits.csv --group-by 'CTAS Level' 'Arrival Shift' \
  --value-column 'PIA Wait (min)' --date-column 'Arrival Date/Time' \
  --week 2026-W49 --unit min --observed-above 120 --output ed-week.md
```

| Week | CTAS Level | Arrival Shift | Unit | Threshold | Sample count | P50 | P90 | Above threshold | Above threshold (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-W49 | 3 | Day | min | 120 | 11 | 66 | 120 | 1 | 9.09 |
| 2026-W49 | 3 | Night | min | 120 | 11 | 115 | 180 | 4 | 36.36 |

Use `--percentiles` to select whole percentiles from 1 to 100 in report column order. This [synthetic request log](../examples/api-latency.csv) illustrates a weekly review of API latency by route.

```sh
gaussian-window examples/api-latency.csv --group-by Route --value-column 'Duration (ms)' \
  --date-column Timestamp --week 2026-W50 --unit ms --observed-above 250 \
  --percentiles 50 95 99 --output api-week.csv
```

```csv
Week,Route,Unit,Threshold,Sample count,P50,P95,P99,Above threshold,Above threshold (%)
2026-W50,GET /search,ms,250,100,79,130,240,1,1.00
2026-W50,POST /checkout,ms,250,100,129,250,340,5,5.00
```

Use `--observed-below LIMIT` to count readings strictly below a floor. This [synthetic optical monitor export](../examples/optical-power.csv) checks receive power against a common warning floor for the sampled optics.

```sh
gaussian-window examples/optical-power.csv --group-by Switch Port \
  --value-column 'Optical Receive Power (dBm)' --date-column Timestamp \
  --week 2026-W50 --unit dBm --observed-below -14.10 --output optics-week.csv
```

```csv
Week,Switch,Port,Unit,Threshold,Sample count,P50,P90,Below threshold,Below threshold (%)
2026-W50,SW-DIST-01,Twe1/0/24,dBm,-14.10,6,-14.12,-13.72,3,50.00
2026-W50,SW-DIST-02,Twe1/0/23,dBm,-14.10,6,-13.05,-11.95,0,0.00
```

Use `--decimal-comma-csv` for semicolon-delimited raw exports such as this [synthetic building meter export](../examples/meter-demand.csv), with comma decimals and optional space-grouped thousands in readings and inline limits. Use a decimal point without thousands separators for command-line thresholds, and standard comma-delimited CSV for separate limits, SPC files and reports.

```sh
gaussian-window examples/meter-demand.csv --group-by Site --value-column 'Active Power (kW)' \
  --date-column Timestamp --week 2026-W50 --unit kW --observed-above 75 \
  --decimal-comma-csv --output demand-week.csv
```

```csv
Week,Site,Unit,Threshold,Sample count,P50,P90,Above threshold,Above threshold (%)
2026-W50,Building-A,kW,75,6,75.000,81.500,3,50.00
2026-W50,Building-B; Annex,kW,75,6,70.050,75.000,0,0.00
```

#### Report both sides of an observed range

Use `--observed-range=LOWER:UPPER` when either side of a range matters. Readings equal to either threshold stay in the sample count and count toward neither tail, as in this [synthetic bus departure export](../examples/bus-timepoints.csv).

```sh
gaussian-window examples/bus-timepoints.csv --group-by Route \
  --value-column 'Departure Deviation (s)' --date-column 'Service Date' \
  --week 2026-W49 --unit s --observed-range=-60:300 --output bus-week.csv
```

```csv
Week,Route,Unit,Lower threshold,Upper threshold,Sample count,P50,P90,Below threshold,Below threshold (%),Above threshold,Above threshold (%)
2026-W49,12,s,-60,300,7,30,420,1,14.29,2,28.57
2026-W49,24,s,-60,300,7,45,300,2,28.57,0,0.00
```

#### Read day-first dates from a weekly export

Use `--day-first` with `--date-column` for dates in `DD/MM/YYYY` order, optionally followed by a 24-hour time. This [synthetic print quality export](../examples/press-colour-checks.csv) uses UK dates and a shop threshold of 2.0 for mean colour difference.

```sh
gaussian-window examples/press-colour-checks.csv --group-by Press \
  --value-column 'Mean Delta E00' --date-column 'Checked at' --day-first \
  --week 2026-W49 --unit dE00 --observed-above 2.0 --output press-week.csv
```

```csv
Week,Press,Unit,Threshold,Sample count,P50,P90,Above threshold,Above threshold (%)
2026-W49,Press-01,dE00,2.0,4,1.9,2.6,1,25.00
2026-W49,Press-02,dE00,2.0,4,1.8,2.8,2,50.00
```

#### Count unusable readings by group

Add `--count-unusable` to an observed report to count rows with missing or unreadable measurement values by group. In this [synthetic hourly air monitoring worksheet](../examples/air-monitor-hourly.csv), blank measurements are explicit rows, and a monitor with no usable readings still appears with blank percentiles and percentages.

```sh
gaussian-window examples/air-monitor-hourly.csv \
  --group-by 'State Code' 'County Code' 'Site Num' POC \
  --value-column 'Sample Measurement' --date-column 'Date Local' \
  --week 2026-W49 --unit ppm --observed-above 0.050 --count-unusable --output air-week.csv
```

```csv
Week,State Code,County Code,Site Num,POC,Unit,Threshold,Sample count,Unusable count,P50,P90,Above threshold,Above threshold (%)
2026-W49,44,007,9901,1,ppm,0.050,4,1,0.032,0.067,1,25.00
2026-W49,44,007,9901,2,ppm,0.050,0,2,,,0,
2026-W49,44,007,9902,1,ppm,0.050,3,2,0.040,0.055,1,33.33
```

#### List readings for recheck

Give the shift lead the readings that fall outside the drawing limits. This synthetic export contains 600 shaft diameter readings in mm from three lathes and two shifts over two weeks. Part B-180 changes drawing revision between weeks. [Synthetic gage export](../examples/gage-rolling.csv) and [synthetic drawing limits](../examples/gage-rolling-specs.csv).

```sh
gaussian-window examples/gage-rolling.csv --specs examples/gage-rolling-specs.csv \
  --group-by Machine PartNo SpecRev --spec-key PartNo SpecRev \
  --value-column OD_mm --date-column Timestamp --unit mm \
  --lower-column LSL_mm --upper-column USL_mm --week 2026-W49 \
  --recheck --output shaft-recheck.csv
```

```text
8 of 300 readings outside limits (1 below, 7 above) in 2026-W49.
Wrote shaft-recheck.csv
```

```csv
Week,Machine,PartNo,SpecRev,Shift,WorkOrder,SerialNo,Timestamp,Reading (OD_mm),Lower limit,Upper limit,Outside limit,Unit
2026-W49,CNC-07,A-250,F,B,WO-49071B,07-00111,2026-11-30T14:17:00,25.057,24.950,25.050,Above,mm
```

Set `--date-column`. The default trace headers are `Shift`, `WorkOrder` and `SerialNo`. The list uses your `--group-by` names and keeps the original key values and timestamps. Rows follow input order. Readings on either limit are within spec. A week with readings all within spec produces a CSV header with no data rows. If the selected week has no readings, check the dates or pick a different week.

Use `--output shaft-recheck.md` for a Markdown table with the unit, source file names and any selected week above it. Omit `--week` to list all weeks and keep `Week` as a table column. The CSV always includes `Week`.

To rank the same week, remove `--recheck` and use `--output shaft-week.md` in the command above. The first terminal line gives the highest predicted rate for that week.

```text
Highest predicted total: 2026-W49 / CNC-07 / A-250 / F, 124764 PPM (mostly above the upper limit).
Predicted PPM and Ppk are point estimates. Rankings based on few readings per group are unreliable.
Wrote shaft-week.md
```

#### Recheck with your export headers

Use `--trace-columns` with `--recheck` to name one or more identifiers, such as a record ID or the shift, work order and piece ID. Matching ignores case and surrounding spaces. The output keeps the headers from the readings file and the original key values. A trace column used in `--group-by` appears once. The reading header includes the measurement name from `--value-column`. Quote any header that contains spaces.

This synthetic example has 48 shaft diameter readings from two lathes and two shifts. The upper limit for OD-320 tightens from 32.040 to 32.035 mm when the drawing changes from B to C. [Example readings](../examples/mes-od.csv) and [example drawing limits](../examples/drawing-limits.csv).

```sh
gaussian-window examples/mes-od.csv --specs examples/drawing-limits.csv \
  --group-by Cell Item DrawingRev --spec-key Item DrawingRev \
  --value-column OD_mm --date-column Stamp --unit mm \
  --lower-column LSL_mm --upper-column USL_mm --week 2026-W50 \
  --recheck --trace-columns ShiftCode JobNo PieceID --output mes-recheck.md
```

```text
4 of 24 readings outside limits (1 below, 3 above) in 2026-W50.
Wrote mes-recheck.md
```

4 of 24 readings outside limits (1 below, 3 above) in 2026-W50.

Readings and limits in mm.

Readings from mes-od.csv. Limits from drawing-limits.csv.

| Cell | Item | DrawingRev | ShiftCode | JobNo | PieceID | Timestamp | Reading (OD&#95;mm) | Lower limit | Upper limit | Outside limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LATHE-17 | OD-250 | D | A | J500171 | 000518 | 2026-12-07T12:13:00 | 24.947 | 24.950 | 25.050 | Below |
| LATHE-12 | OD-320 | C | B | J500122 | 000521 | 2026-12-07T14:10:00 | 32.039 | 31.960 | 32.035 | Above |
| LATHE-12 | OD-320 | C | B | J500122 | 000523 | 2026-12-07T15:25:00 | 32.037 | 31.960 | 32.035 | Above |
| LATHE-12 | OD-320 | C | B | J500122 | 000525 | 2026-12-07T16:40:00 | 32.036 | 31.960 | 32.035 | Above |

Choose `--output mes-recheck.csv` for Excel. Import the CSV and set `PieceID` to Text to keep leading zeros. [Excel import steps](https://support.microsoft.com/en-gb/excel/keeping-leading-zeros-and-large-numbers)

### Prepare a weekly shift handoff

Use `--readings` for each additional export. Each file uses the same mapped headers. Pass each shift export once. If two files have identical contents, the terminal names both files and the report counts both. Remove one from the command to count it once. Use `--handoff` with an ISO week to write a Markdown report. The terminal starts with the count outside the limits. The report lists the groups with the highest observed share outside the limits first.

Supply the readings, a specification CSV and the SPC decisions for the selected week. The decision CSV needs every `--group-by` header plus `Status`. Use one row per group. Enter `Confirmed` when your review finds the group stable and the normal fit adequate. Enter `Out of control` when the group is unstable. Use `Pending` when the review is incomplete or the fit needs more work. Only confirmed groups with an available fit show predicted PPM and Ppk in the handoff. [Process capability guidance](https://www.itl.nist.gov/div898/handbook/pmc/section1/pmc16.htm)

Keep case and leading zeros in the group keys. An exact group key takes priority, and surrounding spaces are ignored when they leave a single matching group. The terminal and Markdown report list decision rows with no clear match in the selected week. Missing decisions show as `Pending`.

These synthetic exports contain 1,200 readings from three lathes, two shifts and two weeks, with five pieces per sample. Drawing revision F tightens the OD-250 upper limit from 25.050 to 25.040 mm. [Shift A](../examples/mes-week-shift-a.csv), [shift B](../examples/mes-week-shift-b.csv), [limits](../examples/mes-week-limits.csv) and [SPC decisions](../examples/mes-week-spc.csv).

```sh
gaussian-window examples/mes-week-shift-a.csv --readings examples/mes-week-shift-b.csv \
  --specs examples/mes-week-limits.csv --group-by Cell Item DrawingRev ShiftCode \
  --spec-key Item DrawingRev --value-column OD_mm --date-column Stamp --unit mm \
  --lower-column LSL_mm --upper-column USL_mm --week 2026-W50 \
  --spc-status examples/mes-week-spc.csv --handoff \
  --trace-columns ShiftCode JobNo PieceID SampleID GageID --output mes-week.md
```

```text
31 of 600 readings outside limits (5 below, 26 above).
Wrote mes-week.md
```

The file starts with the selected week, units, measurement column and input file names. Here are two rows from the group summary.

| Cell | Item | DrawingRev | ShiftCode | Lower limit | Upper limit | Outside / checked (below, above) | Predicted total (PPM) | Ppk | SPC review |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LATHE-07 | OD-250 | F | B | 24.950 | 25.040 | 26/100 (0, 26) | — | — | Out of control |
| LATHE-16 | OD-320 | C | B | 31.965 | 32.040 | 0/100 (0, 0) | — | — | Pending |

The recheck table keeps the work order, piece, sample and gage IDs so a lead can find the piece. Here is one row.

| Cell | Item | DrawingRev | ShiftCode | JobNo | PieceID | SampleID | GageID | Timestamp | Reading (OD&#95;mm) | Lower limit | Upper limit | Outside limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LATHE-07 | OD-250 | F | B | WO-5007B1 | 001335 | S50-07-B-03 | MIC-12 | 2026-12-07T19:02:48 | 25.044 | 24.950 | 25.040 | Above |

For a group summary alone, omit `--handoff` and `--trace-columns` and choose a `.csv` or `.md` output. For a handoff before the control-chart review, omit `--spc-status` and all groups show `Pending`.

#### Export a weekly filling report and recheck CSV

This synthetic example covers two 1 kg cleaning-liquid filling lines. Each shift export has 200 unscreened net weights recorded to 0.1 g in samples of five packs. The limits for SKU CLN-1KG, revision D, are 995.0 and 1005.0 g. The sample review uses simulated historical control limits and checks the normal fit for the confirmed groups. [Shift A](../examples/fill-week-shift-a.csv), [shift B](../examples/fill-week-shift-b.csv), [limits](../examples/fill-week-limits.csv) and [SPC decisions](../examples/fill-week-spc.csv).

Use `--recheck-output` with `--handoff` to put the group summary in Markdown and the item list in CSV. The report names the CSV under **Readings to recheck**. Omit the option to include the item list in the Markdown report.

```sh
gaussian-window examples/fill-week-shift-a.csv --readings examples/fill-week-shift-b.csv \
  --specs examples/fill-week-limits.csv --group-by Filler SKU SpecRev Shift \
  --spec-key SKU SpecRev --value-column Net_g --date-column MeasuredAt --unit g \
  --lower-column LSL_g --upper-column USL_g --week 2026-W49 \
  --spc-status examples/fill-week-spc.csv --handoff \
  --trace-columns BatchNo PackID SampleID Checkweigher \
  --output fill-week.md --recheck-output fill-recheck.csv
```

```text
30 of 400 readings outside limits (0 below, 30 above).
Wrote fill-week.md
Wrote fill-recheck.csv
```

The report gives the ISO week, unit, measurement header and source file names above the table. The group summary reads as follows.

| Filler | SKU | SpecRev | Shift | Lower limit | Upper limit | Outside / checked (below, above) | Predicted total (PPM) | Ppk | SPC review |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FILL-02 | CLN-1KG | D | B | 995.0 | 1005.0 | 30/100 (0, 30) | — | — | Out of control |
| FILL-01 | CLN-1KG | D | A | 995.0 | 1005.0 | 0/100 (0, 0) | 16.8789 (above) | 1.41 | Confirmed |
| FILL-02 | CLN-1KG | D | A | 995.0 | 1005.0 | 0/100 (0, 0) | — | — | Pending |
| FILL-01 | CLN-1KG | D | B | 995.0 | 1005.0 | 0/100 (0, 0) | 13.0304 (above) | 1.40 | Confirmed |

The CSV keeps the original identifiers. Here are its header and first row.

```csv
Week,Filler,SKU,SpecRev,Shift,BatchNo,PackID,SampleID,Checkweigher,Timestamp,Reading (Net_g),Lower limit,Upper limit,Outside limit,Unit
2026-W49,FILL-02,CLN-1KG,D,B,CL-492B-04,000371,S49-2B-15,CW-02,12/03/2026 19:06:00,1007.7,995.0,1005.0,Above,g
```

In Excel, import the CSV from the Data tab and set `PackID` to Text to keep leading zeros. Each row is a pack to reweigh. [Excel import steps](https://support.microsoft.com/en-gb/excel/keeping-leading-zeros-and-large-numbers)

## Numerical methods and validation

### Use the browser calculator

To calculate moments for a narrow interval on the standard-normal scale, open `docs/index.html` from the checkout. [Calculator source](index.html)

```sh
open docs/index.html
```

On macOS this opens your browser. The calculator shows these results for the default window, from `40` to `40.000001`.

| Result | Value |
| --- | --- |
| Log interval mass | `-814.734469093627` |
| Conditional mean | `40.0000004999967` |
| Conditional variance | `8.33333329058709e-14` |

The table shows up to 15 significant digits. The conditional mean lies about 3.3 × 10<sup>−12</sup> below the interval midpoint of `40.0000005`. Copy or download the result as CSV to keep the full numerical precision.

For yield estimates from process statistics and inspection limits, or for intervals with wide or open-ended limits, use the [scored CSV command](#save-a-scored-csv).

### Compute moments in Python

```sh
python -c 'from gaussian_window import window_moments; print(window_moments(40, 40.000001))'
```

```text
WindowMoments(mean=40.000000499996666, mean_u=0.49999666666663356, variance=8.333333290587095e-14, variance_u=0.08333333332666383, log_variance=-30.115927770846096, log_mass=-814.7344690936271, order=4, log_density_drop=4.0000000399009706e-05, variance_quadrature_rel_bound=5.3335468305457646e-15, variance_quadrature_abs_bound=4.444622335989222e-28, log_variance_quadrature_rel_bound=-32.86475993141289, log_variance_quadrature_abs_bound=-62.98068770225899)
```

The Python functions accept real numbers or arrays with shapes that NumPy can combine. Pass finite endpoints with the lower one strictly below the upper one. The highest density in the interval can be at most e times the lowest density. Unsupported intervals and inputs with masked values raise `ValueError`.

Use `window_moments_from_width(a, width)` when adding the width to `a` rounds back to `a`. Use `window_log_mass_ratio_from_width(a, w1, w2)` for the log probability ratio of two intervals with the same lower end.

For a normal variable with mean μ and standard deviation σ, pass (a − μ)/σ and (b − μ)/σ. If you pass a width, divide it by σ. Convert the returned mean to μ + σ × mean and the variance to σ² × variance. Use the log mass as returned.

#### Batch inputs and explicit widths

```python
from gaussian_window import window_moments

batch = window_moments([5.0, 40.0], [5.00001, 40.000001], rtol=1e-12)
print(batch.mean_u, batch.variance, batch.order)
```

```text
[0.49999583 0.49999667] [8.33333333e-12 8.33333329e-14] 4
```

| Output | Meaning |
| --- | --- |
| `mean`, `variance` | Mean and variance within the interval, on the standard-normal scale |
| `mean_u`, `variance_u` | Mean and variance of the distance from the lower endpoint, measured in fractions of the interval width |
| `log_mass`, `log_variance` | Natural logarithms of the probability of falling within the interval and of the variance on the standard-normal scale |
| `order` | Number of integration points used for every interval |
| `log_density_drop` | Difference between the highest and lowest log density in the interval |
| `variance_quadrature_rel_bound`, `variance_quadrature_abs_bound` | Relative and absolute variance error bounds for the integration rule |
| `log_variance_quadrature_rel_bound`, `log_variance_quadrature_abs_bound` | Natural logarithms of those bounds |

Each field that describes an individual interval is a scalar for scalar inputs. For array inputs, those fields have the shape of the combined input arrays.

#### Set a tolerance or a fixed order

Use `rtol` to set the target relative error from numerical integration when calculating the variance. It must be greater than 0 and at most 1. Use `order=` to fix the number of integration points instead. [Validation and error bounds](#validation)

```sh
python -c 'from gaussian_window import window_moments; print(window_moments(5, 5.00001, rtol=1e-12))'
python -c 'from gaussian_window import window_moments; print(window_moments(5, 5.00001, order=4))'
```

Both commands print the same result for this window. The tolerance selects order `4`.

```text
WindowMoments(mean=5.000004999958333, mean_u=0.499995833329167, variance=8.333333331632918e-12, variance_u=0.0833333333226388, log_variance=-25.51075757993251, log_mass=-24.93188899812526, order=4, log_density_drop=5.000004999810711e-05, variance_quadrature_rel_bound=1.0417218763952553e-14, variance_quadrature_abs_bound=8.681015634855749e-26, log_variance_quadrature_rel_bound=-32.19531630746146, log_variance_quadrature_abs_bound=-57.70607388739397)
```

#### Use an explicit width

Pass the width directly when adding it to the lower bound would round back to that bound.

```sh
python -c 'from gaussian_window import window_moments_from_width; print(window_moments_from_width(40.0, 1e-16))'
```

```text
WindowMoments(mean=40.0, mean_u=0.49999999999999967, variance=8.33333333333333e-34, variance_u=0.08333333333333331, log_variance=-76.16762962559747, log_mass=-837.7603000211094, order=2, log_density_drop=4e-15, variance_quadrature_rel_bound=7.999999999999997e-15, variance_quadrature_abs_bound=6.666666666666656e-48, log_variance_quadrature_rel_bound=-32.45933485323085, log_variance_quadrature_abs_bound=-108.62696447882831)
```

#### Log mass ratios with a common anchor

Use this API when the individual log masses are so large in magnitude that subtracting them loses the difference.

```sh
python -c 'from gaussian_window import window_log_mass_ratio_from_width; print(window_log_mass_ratio_from_width(1e8, 1.1e-9, 1e-9))'
```

```text
0.09039766369399264
```

The ratio API factors out the common anchor density, then compares the widths and their scaled integrals. Both windows must lie within the supported density drop. This example returns about 0.0904. [Matched high-precision ratios](../validation/mass_ratio.csv)

### Validation

The Python functions convert limits and widths to double precision (binary64). They use the variance error bound to choose the number of integration points. The bound covers the integration rule in exact arithmetic. Floating-point rounding adds a separate error. [Derivation](../paper/technical-note.md#variance-error-bound-in-exact-arithmetic)

The automatic search uses up to 64 points and picks one count for the whole batch. When the error bound is close to `rtol`, it rechecks the intervals that could have the largest density drop using the exact values represented by the binary64 inputs. With a fixed `order=`, the error bound can exceed `rtol`. [Bound study](../validation/bound_study.csv)

For the interval from `40` to `40.000001`, the variance can be at most one quarter of the squared interval width, about `2.5e-13`. SciPy 1.18.1's `scipy.stats.truncnorm.stats` returned `7.73e-06` for this interval. [Variance comparison figure](../validation/README.md#matched-input-accuracy)

The same function returned nonpositive variances or variances above the maximum in 60 of 81 narrow test intervals. The accuracy table compares log mass, mean and variance against a high-precision reference. The CSV tests also compare results for wide and one-sided intervals against independent high-precision calculations. [Matched-input accuracy table](../validation/accuracy.csv)

- [Comparators and timings](../validation/README.md#comparators-and-timing)
- [Statistical checks](../validation/README.md#statistical-consequences)

### Limitations

The [CSV command](../README.md#score-inspection-limits-from-a-csv) also accepts wide and open-ended windows and returns conditional moments in measurement units when requested. For extreme inputs, floating-point rounding can yield a variance of zero or a log probability of `-inf`. The technical note also covers endpoint rounding and very small positive variances. [Numerical limits](../paper/technical-note.md#inputs-and-numerical-comparisons)

### Reproduction

Follow the [validation guide](../validation/README.md#reproduction) to rerun the comparisons and rebuild the browser data and figures.

#### Run the tests

Run the checks from the root of the cloned repository with Python 3.13, [uv](https://docs.astral.sh/uv/) and Node.js. If you activated an environment to install the package, run `deactivate` first.

```sh
make checks
```

## For maintainers

### CSV input format

The CSV reader accepts a UTF-8 byte order mark (BOM), CRLF line endings and blank lines. When you group thousands with commas, the first group must have one to three digits and start with a nonzero digit. Every group after a comma must have three digits. Commas are allowed only in the whole-number part.
