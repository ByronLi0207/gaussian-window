# Public temperature fixture

The CSV is the unmodified January 2024 hourly export for Vancouver International Airport from Environment and Climate Change Canada. The analysis uses the nonmissing `Temp (°C)` records. It treats the reported decimal temperatures as the centers of hypothesized rounding bins for a numerical consistency example. It uses an independent working likelihood with a plug-in scale. The observations belong to a weather time series, so its standard error is an illustration of likelihood curvature rather than a climate uncertainty estimate.

Contains information licensed under the Open Government Licence – Canada. The fixture retains the publisher's metadata. [Historical climate data](https://climate.weather.gc.ca/) · [Exact CSV query](https://climate.weather.gc.ca/climate_data/bulk_data_e.html?format=csv&stationID=51442&Year=2024&Month=1&Day=1&timeframe=1&submit=Download+Data) · [Open Government Licence – Canada](https://open.canada.ca/en/open-government-licence-canada)

`uv run --locked python validation/fetch_weather.py` verifies the bundled snapshot without network access. Add `--fetch` to verify the publisher response and restore a missing fixture. A revised response does not replace the frozen fixture.
