# Piston ring diameter

A quality engineer at a parts plant wants to know how many forged piston rings
will miss the inside diameter limits of 73.95 to 74.05 mm. The data are 200
diameters in 40 samples of five rings. The first 25 samples (phase 1) set up
the control chart. The last 15 samples (phase 2) came later.

The data come from a textbook example on control charts and ship as
`pistonrings` in the qcc package on CRAN, under GPL (>= 2). The limits are the
ones in the qcc `process.capability` help page. Read 2026-12-11 from qcc 2.7.
[qcc on CRAN](https://cran.r-project.org/package=qcc)

## Prepare the input

You need R and Python 3.11 or newer. Save the R lines as `prep.R`. They write
one row per phase with the sample mean and sample standard deviation.

```sh
pip install git+https://github.com/ByronLi0207/gaussian-window
mkdir rlib
```

```r
install.packages("qcc", lib = "rlib", repos = "https://cloud.r-project.org")
data(pistonrings, package = "qcc", lib.loc = "rlib")
phase <- ifelse(pistonrings$trial, "phase1", "phase2")
d <- split(pistonrings$diameter, phase)
out <- data.frame(phase = names(d), n = lengths(d), lower = 73.95, upper = 74.05,
                  loc = sapply(d, mean), scale = sapply(d, sd))
write.csv(out, "piston-input.csv", row.names = FALSE, quote = FALSE)
```

## Estimate yield

```sh
Rscript prep.R
gaussian-window piston-input.csv --quality
```

```csv
phase,n,lower,upper,loc,scale,yield_pct,below_ppm,above_ppm
phase1,125,73.95,74.05,74.001176,0.0100699681262914,99.99991912329786,0.1866995034587594,0.6220675180495339
phase2,75,73.95,74.05,74.0076533333333,0.0124112997047193,99.96757953696641,1.698494486057722,322.50613584986667
```

## How to read it

In phase 1 the model expects under one ring per million outside the limits.
In phase 2 the mean moved up by about 0.0065 mm and the spread grew, so the
expected share above 74.05 mm rises about 500-fold, to 320 per million. No
ring in either phase was out of spec (largest 74.036 mm), so counting rejects
cannot show rates this small. A check with `pnorm` in R gave the same ppm
values to at least 13 digits.

## What it cannot answer

The estimate assumes a stable normal process. The qcc x-bar chart built on
phase 1 flags samples 37 to 40, so phase 2 was not stable and its ppm is a
snapshot, not a forecast. Five rings per sample cannot test the far tail, and
the tool does not say what moved the mean.
