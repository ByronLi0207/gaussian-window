# Changelog

## Unreleased

- Preserve conditional means for nearly symmetric intervals crossing zero, and reject complex inputs carried in object arrays.
- Audit benchmarks and browser estimates against high-precision decimal references. Rebuild the browser validation table from the available comparisons.
- Compare vector-valued adaptive quadrature at multiple batch sizes and extend the coverage study over generating slopes and sample sizes.

## 0.1.0

- Compute log probability mass, the conditional mean, and the conditional variance for finite narrow standard-normal windows.
- Evaluate explicitly specified widths and retain local or log-scale results when original-scale values round or underflow.
- Select the quadrature order using a requested variance truncation budget or accept a fixed order for study.
- Include numerical comparisons, inference examples, and a static interactive error atlas.
