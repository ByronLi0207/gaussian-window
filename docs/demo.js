(() => {
  "use strict";

  const kernel = globalThis.GaussianWindow;
  const data = globalThis.GaussianWindowGrid;
  const byId = id => document.getElementById(id);

  const implementations = {
    scipy: "scipy.stats.truncnorm.stats",
    scipy_truncate: "scipy.stats.truncate(Normal())",
    r: "R truncnorm",
    window: "gaussian-window",
  };
  const metrics = {
    variance: { label: "Conditional variance", threshold: 0.01, thresholdLabel: "1% relative error" },
    log_mass: { label: "Log interval mass", threshold: 1e-8, thresholdLabel: "10⁻⁸ absolute error" },
    mean_u: { label: "Normalized mean", threshold: 1e-8, thresholdLabel: "10⁻⁸ absolute error" },
  };
  const shapes = {
    close: "M -2.3 0 a 2.3 2.3 0 1 0 4.6 0 a 2.3 2.3 0 1 0 -4.6 0",
    large: "M 0 -4 L 4 0 L 0 4 L -4 0 Z",
    above: "M -4 3.5 L 0 -4 L 4 3.5 Z",
    nonpositive: "M -4 -4 L 4 4 M -4 4 L 4 -4",
    nonfinite: "M -3.5 -3.5 h 7 v 7 h -7 Z",
    unavailable: "M -4 0 L 4 0",
  };
  const bits = new DataView(new ArrayBuffer(8));

  function decimalFraction(text) {
    const [coefficient, exponent = "0"] = text.split("e");
    const [integer, fractional = ""] = coefficient.split(".");
    const numerator = BigInt(integer + fractional);
    const power = Number(exponent) - fractional.length;
    const scale = 10n ** BigInt(Math.abs(power));
    return power >= 0 ? [numerator * scale, 1n] : [numerator, scale];
  }

  function binaryFraction(value) {
    if (value === 0) return [0n, 1n];
    bits.setFloat64(0, value);
    const word = bits.getBigUint64(0);
    const exponent = Number((word >> 52n) & 0x7ffn);
    const fraction = word & 0xfffffffffffffn;
    const mantissa = exponent === 0 ? fraction : (1n << 52n) | fraction;
    const numerator = value < 0 ? -mantissa : mantissa;
    const power = exponent === 0 ? -1074 : exponent - 1075;
    const scale = 1n << BigInt(Math.abs(power));
    return power >= 0 ? [numerator * scale, 1n] : [numerator, scale];
  }

  const absolute = number => number < 0n ? -number : number;

  const keyOf = (a, nominalWidth) => `${a}:${nominalWidth}`;
  const grid = new Map(data.rows.map(row => {
    row.window = kernel.windowMoments(row.a, row.b);
    row.referenceFractions = Object.fromEntries(Object.entries(row.referenceDecimal)
      .map(([name, text]) => [name, decimalFraction(text)]));
    return [keyOf(row.a, row.nominalWidth), row];
  }));
  const anchors = [...new Set(data.rows.map(row => row.a))].sort((a, b) => a - b);
  const widths = [...new Set(data.rows.map(row => row.nominalWidth))].sort((a, b) => b - a);
  const tiles = new Map();
  const chart = byId("chart");
  const chartFrame = chart.parentElement;
  const widthInput = byId("window-width");
  const estimateInputs = [...byId("estimate").querySelectorAll("input")];
  const methodInput = byId("implementation");
  const availableMetrics = Object.fromEntries(Object.keys(implementations).map(key => [
    key, new Set(Object.keys(metrics).filter(quantity => data.rows.some(row => row[key]?.[quantity] != null))),
  ]));
  const hasR = availableMetrics.r.size > 0;
  const hasTruncate = availableMetrics.scipy_truncate.size > 0;
  let method = "scipy";
  let metric = "variance";
  let selected = grid.get(keyOf(40, 1e-6));

  function methodName(key) {
    if (key === "scipy" && metric === "log_mass") return "SciPy normal log tails";
    if (key === "scipy_truncate" && metric === "variance") return implementations[key] + ".variance()";
    if (key === "scipy_truncate" && metric === "mean_u") return implementations[key] + ".mean()";
    return implementations[key];
  }

  function toScientific(value, significantDigits) {
    const [mantissa, exponent] = value.toExponential(significantDigits - 1).split("e");
    return `<span class="sci">${String(Number(mantissa)).replace("-", "−")}&nbsp;×&nbsp;10<sup>${String(Number(exponent)).replace("-", "−")}</sup></span>`;
  }

  function formatValue(value, significantDigits = 6) {
    if (value === null) return "Unavailable";
    if (value === -Infinity) return "−∞";
    if (!Number.isFinite(value)) return "Nonfinite";
    if (value === 0) return "0";
    const size = Math.abs(value);
    if (size < .001 || size >= 100000) return toScientific(value, significantDigits);
    return Number(value.toPrecision(significantDigits)).toString().replace("-", "−");
  }

  const decimalValue = value => Object.is(value, -0) ? "-0" : String(value);

  function csvRecords(columns, rows) {
    const lines = rows.map(row => row.map(value =>
      typeof value === "number" ? decimalValue(value) : value).join(","));
    return [columns.join(","), ...lines].join("\n") + "\n";
  }

  function downloadCsv(name, text) {
    const url = URL.createObjectURL(new Blob([text], { type: "text/csv;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function resetCopy(section) {
    byId(`${section}-copy-status`).textContent = "";
    const fallback = byId(`${section}-copy-text`);
    fallback.value = "";
    fallback.hidden = true;
  }

  async function copyCsv(section, getText) {
    const text = getText();
    if (!text) return;
    resetCopy(section);
    const status = byId(`${section}-copy-status`);
    try {
      await navigator.clipboard.writeText(text);
      if (text === getText()) status.textContent = "CSV copied.";
    } catch {
      if (text !== getText()) return;
      const fallback = byId(`${section}-copy-text`);
      fallback.value = text;
      fallback.hidden = false;
      fallback.focus();
      fallback.select();
      status.textContent = "Copy the selected CSV text.";
    }
  }

  function displayedError(value, row) {
    // Subtract the exact binary64 result from the unrounded decimal
    // reference before converting the small difference back to binary64.
    const [reference, referenceScale] = row.referenceFractions[metric];
    const [estimate, estimateScale] = binaryFraction(value);
    const difference = absolute(estimate * referenceScale - reference * estimateScale);
    const scale = estimateScale * (metric === "variance" ? absolute(reference) : referenceScale);
    // The stress grid's error numerator and scale both fit in Number range.
    return Number(difference) / Number(scale);
  }

  function varianceFailure(value, ceiling) {
    if (value == null) return null;
    if (!Number.isFinite(value)) return "nonfinite";
    if (value <= 0) return "nonpositive";
    return value > ceiling ? "above" : null;
  }

  function cellBand(row) {
    const value = row[method]?.[metric];
    if (value == null) return "unavailable";
    if (metric === "variance") {
      const failure = varianceFailure(value, row.varianceCeiling);
      if (failure) return failure;
    }
    if (!Number.isFinite(value)) return "nonfinite";
    return displayedError(value, row) >= metrics[metric].threshold ? "large" : "close";
  }

  function legendDescriptions() {
    const { thresholdLabel } = metrics[metric];
    return {
      close: `error below ${thresholdLabel}`,
      large: `error at or above ${thresholdLabel}`,
      above: "variance above the ceiling",
      nonpositive: "nonpositive variance",
      nonfinite: "nonfinite estimate",
      unavailable: "estimate unavailable",
    };
  }

  function renderDetails() {
    const interval = windowLabel(selected);
    const name = methodName(method);
    const value = selected[method]?.[metric] ?? null;
    const state = cellBand(selected);
    const label = metrics[metric].label.toLowerCase();
    const valueLabel = formatValue(value);
    let finding;
    if (state === "unavailable") {
      finding = `this comparison provides no ${label} estimate for ${name}`;
    } else if (state === "above") {
      finding = `${name} gives ${valueLabel}, or ${formatValue(value / selected.varianceCeiling, 3)} times the ${formatValue(selected.varianceCeiling)} variance ceiling`;
    } else if (state === "nonpositive") {
      finding = `${name} gives a nonpositive variance of ${valueLabel}`;
    } else if (state === "nonfinite") {
      finding = `${name} gives a nonfinite ${label} estimate`;
    } else {
      const error = displayedError(value, selected);
      const errorLabel = metric === "variance"
        ? `${formatValue(100 * error)}% relative error`
        : `${formatValue(error)} absolute error`;
      finding = `${name} gives a ${label} of ${valueLabel}, with ${errorLabel}`;
    }

    byId("case").innerHTML = `For ${interval}, ${finding}.`;
    byId("selected-window-caption").textContent = `Estimates for ${interval}.`;
    byId("detail-heading").textContent = metrics[metric].label;
    const measurements = [
      ...(metric === "variance" ? [["Variance ceiling", selected.varianceCeiling]] : []),
      ["High-precision reference (rounded)", selected.reference[metric]],
      ...Object.keys(implementations)
        .filter(id => (id !== "r" || hasR) && (id !== "scipy_truncate" || hasTruncate))
        .map(id => [methodName(id), selected[id]?.[metric] ?? null]),
    ];
    byId("case-values").innerHTML = measurements.map(([caption, number]) =>
      `<tr><th scope="row">${caption.replaceAll(".", ".<wbr>")}</th><td>${formatValue(number)}</td></tr>`
    ).join("");
  }

  function chartElement(tag, attrs, text = "", parent = chart) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
    node.textContent = text;
    parent.append(node);
    return node;
  }

  function widthLabel(width) {
    const power = String(Math.round(Math.log10(width)));
    const superscript = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
    return "10" + [...power].map(char => superscript[char]).join("");
  }

  function windowLabel(row) {
    return row.nominalWidth < 1e-8
      ? `a = ${row.a}, nominal width ${widthLabel(row.nominalWidth)}`
      : `[${row.a}, ${row.b}]`;
  }

  function updateMethodOptions() {
    const scipy = methodInput.querySelector('[value="scipy"]');
    scipy.textContent = metric === "log_mass" ? "SciPy normal log tails" : "SciPy truncnorm.stats";
    for (const option of methodInput.options) {
      option.hidden = option.disabled = !availableMetrics[option.value].has(metric);
    }
    const status = byId("method-status");
    status.textContent = "";
    if (!availableMetrics[method].has(metric)) {
      status.textContent = `${implementations[method]} has no ${metrics[metric].label.toLowerCase()} estimates in this grid. Showing ${scipy.textContent}.`;
      method = methodInput.value = "scipy";
    }
  }

  function renderGrid() {
    const legend = legendDescriptions();
    const counts = {};
    for (const [key, { button, marker, title }] of tiles) {
      const row = grid.get(key);
      const state = cellBand(row);
      const active = row === selected;
      counts[state] = (counts[state] ?? 0) + 1;
      button.dataset.band = state;
      marker.setAttribute("d", shapes[state]);
      button.setAttribute("aria-pressed", String(active));
      button.setAttribute("tabindex", active ? "0" : "-1");
      const description = `${methodName(method)}, ${metrics[metric].label}, lower endpoint ${row.a}, nominal width ${row.nominalWidth}, ${legend[state]}`;
      button.setAttribute("aria-label", description);
      title.textContent = description;
    }
    byId("figure-title").textContent = `${metrics[metric].label} error across the grid`;
    widthInput.min = String(widths.findIndex(width => grid.has(keyOf(selected.a, width))));
    widthInput.value = String(widths.indexOf(selected.nominalWidth));
    const width = widthLabel(selected.nominalWidth);
    widthInput.setAttribute("aria-valuetext", width);
    byId("width-value").textContent = width;
    byId("width-context").innerHTML = `Nominal width at <var>a</var> = ${selected.a}`;
    const selectedPrefix = chart.dataset.compact === "true" ? "" : "Selected window ";
    byId("plot-selection").textContent = `${selectedPrefix}${windowLabel(selected)}`;
    const { thresholdLabel } = metrics[metric];
    const marks = [
      ["close", "•", `< ${thresholdLabel}`], ["large", "◆", `≥ ${thresholdLabel}`],
      ["above", "▲", "Above width²/4"], ["nonpositive", "×", "Nonpositive"],
      ["nonfinite", "□", "Nonfinite"], ["unavailable", "—", "Unavailable"],
    ];
    byId("legend").replaceChildren(...marks.filter(([key]) => counts[key]).map(([key, symbol, label]) => {
      const item = document.createElement("span");
      const mark = document.createElement("strong");
      mark.setAttribute("aria-hidden", "true");
      mark.textContent = symbol;
      item.append(mark, `${label} (${counts[key]})`);
      return item;
    }));
    renderDetails();
  }

  function selectRow(row, moveFocus = false) {
    if (row !== selected) resetCopy("grid");
    selected = row;
    renderGrid();
    if (moveFocus) tiles.get(keyOf(row.a, row.nominalWidth)).button.focus();
  }

  function steer(event, row, column) {
    const steps = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      selectRow(grid.get(keyOf(anchors[row], widths[column])));
      return;
    }
    if (!(event.key in steps)) return;
    event.preventDefault();
    const [stepRow, stepColumn] = steps[event.key];
    let y = row + stepRow;
    let x = column + stepColumn;
    while (y >= 0 && y < anchors.length && x >= 0 && x < widths.length) {
      const next = grid.get(keyOf(anchors[y], widths[x]));
      if (next) {
        selectRow(next, true);
        return;
      }
      y += stepRow;
      x += stepColumn;
    }
  }

  const failures = data.rows.map(row => varianceFailure(row.scipy.variance, row.varianceCeiling));
  byId("headline-count").textContent = `${failures.filter(Boolean).length} of ${data.rows.length}`;
  const above = failures.filter(failure => failure === "above").length;
  const nonpositive = failures.filter(failure => failure === "nonpositive").length;
  const nonfinite = failures.filter(failure => failure === "nonfinite").length;
  const breakdown = `${above} variances exceeded the ceiling and ${nonpositive} were nonpositive`;
  byId("headline-breakdown").textContent = nonfinite
    ? `${above} variances exceeded the ceiling, ${nonpositive} were nonpositive, and ${nonfinite} were nonfinite`
    : breakdown;
  const workingPrecision = `${data.referencePrecision} decimal digits of working precision`;
  byId("grid-description").textContent = `Figure 1. Errors at the represented endpoints against reference values computed with ${workingPrecision}.`;
  byId("validation-caption").textContent = `Table 1. Maximum errors across ${data.rows.length} windows.`;
  const tableMethods = [
    ["package", implementations.window], ["quadpack", "Adaptive quadrature"],
    ["scipy", implementations.scipy], ["scipy_truncate", implementations.scipy_truncate],
    ["r", implementations.r],
  ];
  const summaries = ["log_mass_abs_error", "mean_u_abs_error", "variance_u_rel_error"];
  for (const [key, label] of tableMethods) {
    const measured = data.validationMetrics[key];
    if (!measured || (key === "r" && !hasR)) continue;
    const errors = summaries.map(quantity => measured[quantity]?.max);
    if (!errors.some(Number.isFinite)) continue;
    const row = document.createElement("tr");
    row.innerHTML = `<th scope="row">${label}</th>${errors.map(error =>
      `<td>${Number.isFinite(error) ? formatValue(error, 3) : "—"}</td>`
    ).join("")}`;
    byId("validation-results").append(row);
  }

  function layoutGrid() {
    const width = chartFrame.clientWidth;
    if (width === 0 || (tiles.size > 0 && width === chart.viewBox.baseVal.width)) return;
    const compact = width < 550;
    const staggerTicks = width < 340;
    const labelExtra = staggerTicks ? 15 : 0;
    const height = (compact ? 278 : 314) + labelExtra;
    const axis = {
      left: compact ? 38 : 60,
      right: width - (compact ? 5 : 22),
      top: compact ? 26 : 31,
      bottom: height - 46 - labelExtra,
    };
    const dx = (axis.right - axis.left) / widths.length;
    const dy = (axis.bottom - axis.top) / anchors.length;
    const xAt = column => axis.left + (column + .5) * dx;
    const yAt = row => axis.top + (row + .5) * dy;
    const restoreFocus = chart.contains(document.activeElement);
    chart.dataset.compact = String(compact);
    chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
    chart.replaceChildren();
    tiles.clear();

    chartElement("text", { x: 2, y: 19, class: "axis-label" }, "Lower endpoint");
    chartElement("text", { id: "plot-selection", x: axis.right, y: 19, class: "figure-annotation", "text-anchor": "end" });
    for (const [y, anchor] of anchors.entries()) {
      const position = yAt(y);
      chartElement("line", { x1: axis.left, x2: axis.right, y1: position, y2: position, class: "gridline" });
      chartElement("text", { x: axis.left - 6, y: position + 4, class: "tick", "text-anchor": "end" }, String(anchor));
    }
    chartElement("line", { x1: axis.left, x2: axis.right, y1: axis.bottom, y2: axis.bottom, class: "baseline" });
    for (const [x, nominalWidth] of widths.entries()) {
      const offset = staggerTicks && x % 2 === 1 ? labelExtra : 0;
      chartElement("text", {
        x: xAt(x), y: axis.bottom + 18 + offset, class: "tick", "text-anchor": "middle",
      }, widthLabel(nominalWidth));
    }
    chartElement("text", { x: (axis.left + axis.right) / 2, y: height - 7, class: "axis-label", "text-anchor": "middle" }, "Nominal interval width");

    for (const [y, a] of anchors.entries()) {
      for (const [x, nominalWidth] of widths.entries()) {
        const key = keyOf(a, nominalWidth);
        const row = grid.get(key);
        if (!row) continue;
        const button = chartElement("g", { class: "tile", role: "button", "data-case": key, transform: `translate(${xAt(x)} ${yAt(y)})` });
        const title = chartElement("title", {}, "", button);
        chartElement("rect", { x: -dx / 2, y: -dy / 2, width: dx, height: dy, class: "target" }, "", button);
        chartElement("circle", { r: 10, class: "selection" }, "", button);
        const marker = chartElement("path", { class: "marker" }, "", button);
        button.addEventListener("click", () => selectRow(row, true));
        button.addEventListener("keydown", event => steer(event, y, x));
        tiles.set(key, { button, title, marker });
      }
    }
    renderGrid();
    if (restoreFocus) {
      tiles.get(keyOf(selected.a, selected.nominalWidth)).button.focus({ preventScroll: true });
    }
  }
  for (const input of estimateInputs) {
    input.addEventListener("change", () => {
      metric = input.value;
      updateMethodOptions();
      renderGrid();
    });
  }
  methodInput.addEventListener("change", () => {
    method = methodInput.value;
    byId("method-status").textContent = "";
    renderGrid();
  });
  widthInput.addEventListener("input", () => {
    selectRow(grid.get(keyOf(selected.a, widths[Number(widthInput.value)])));
  });
  byId("sloped-window").addEventListener("click", () => {
    selectRow(grid.get(keyOf(8, 0.1)), true);
  });
  updateMethodOptions();
  layoutGrid();
  new ResizeObserver(layoutGrid).observe(chartFrame);

  function inputNumber(id, message) {
    const text = byId(id).value.trim();
    const decimal = /^[+-]?(?:(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;
    const number = Number(text.replaceAll(",", ""));
    if (!decimal.test(text) || !Number.isFinite(number)) throw new RangeError(message);
    return number;
  }

  function calculatorError(message) {
    if (message === "Each window must have a log-density drop no greater than 1") {
      return "The bell curve changes too much across this interval. Move the endpoints closer together or enter a smaller width. For a wider interval, use the CSV command below.";
    }
    if (message.startsWith("rtol cannot be reached")) return "Try a larger tolerance or a narrower interval.";
    return message;
  }

  const reportingFields = byId("calculator").querySelectorAll("tbody td[id]");
  const calculator = byId("calculator-form");
  let calculatorCsv = "";

  function setCalculatorCsv(text) {
    calculatorCsv = text;
    byId("copy-calculator").disabled = !text;
    byId("download-calculator").disabled = !text;
    resetCopy("calculator");
  }

  function clearResults() {
    for (const field of reportingFields) field.textContent = "—";
    setCalculatorCsv("");
  }

  function invalidateResults() {
    clearResults();
    byId("calc-error").textContent = "";
    byId("calc-status").textContent = "Inputs changed. Calculate moments to update the table.";
  }

  function calculate() {
    byId("calc-status").textContent = "";
    try {
      const a = inputNumber("calc-a", "Enter a number for the lower endpoint, such as 1,000 or 0.5.");
      const widthMode = byId("calc-mode").value === "width";
      const second = inputNumber("calc-second", widthMode ? "Enter a number for the width, such as 0.001." : "Enter a number for the upper endpoint, such as 1,000.001.");
      if (widthMode && second <= 0) throw new RangeError("Enter a width greater than zero, such as 0.001.");
      if (!widthMode && second <= a) {
        throw new RangeError("Enter an upper endpoint greater than the lower endpoint. If the values round to the same number, switch to explicit width.");
      }
      const toleranceMessage = "Enter a tolerance greater than 0 and at most 1. Try 1e-12.";
      const rtol = inputNumber("calc-rtol", toleranceMessage);
      if (!(rtol > 0 && rtol <= 1)) throw new RangeError(toleranceMessage);
      const result = widthMode
        ? kernel.windowMomentsFromWidth(a, second, { rtol })
        : kernel.windowMoments(a, second, { rtol });
      for (const field of reportingFields) {
        const quantity = field.id.slice(5);
        const significantDigits = field.closest("#calculator-output") ? 15 : 6;
        field.innerHTML = formatValue(result[quantity], significantDigits);
      }
      const record = {
        mode: widthMode ? "width" : "endpoints",
        a, b: widthMode ? "" : second, explicit_width: widthMode ? second : "",
        rtol, ...result,
      };
      setCalculatorCsv(csvRecords(Object.keys(record), [Object.values(record)]));
      byId("calc-error").textContent = "";
    } catch (error) {
      clearResults();
      byId("calc-error").textContent = calculatorError(error.message);
    }
  }

  byId("calc-mode").addEventListener("change", () => {
    const widthMode = byId("calc-mode").value === "width";
    byId("calc-second-label").textContent = widthMode ? "Explicit width" : "Upper endpoint b";
    invalidateResults();
  });
  for (const input of calculator.querySelectorAll("input")) {
    input.addEventListener("input", invalidateResults);
  }
  calculator.addEventListener("submit", event => {
    event.preventDefault();
    calculate();
  });
  calculate();

  function gridCsv(rows) {
    const columns = ["a", "b", "nominal_width", "represented_width", "variance_ceiling"];
    const series = ["reference", "scipy", "r", "window"];
    if (hasTruncate) series.push("scipy_truncate");
    const quantities = Object.keys(metrics);
    const header = columns.concat(series.flatMap(impl => quantities.map(name => `${impl}_${name}`)));
    const values = rows.map(row => {
      const values = [row.a, row.b, row.nominalWidth, row.width, row.varianceCeiling];
      values.push(...series.flatMap(impl => quantities.map(name =>
        impl === "reference" ? row.referenceDecimal[name] : row[impl]?.[name])));
      return values;
    });
    return csvRecords(header, values);
  }

  byId("copy-grid").addEventListener("click", () => copyCsv("grid", () => gridCsv([selected])));
  byId("download-grid").addEventListener("click", () => {
    downloadCsv("gaussian-window-stress-grid.csv", gridCsv(data.rows));
  });
  byId("copy-calculator").addEventListener("click", () => copyCsv("calculator", () => calculatorCsv));
  byId("download-calculator").addEventListener("click", () => {
    if (calculatorCsv) downloadCsv("gaussian-window-result.csv", calculatorCsv);
  });
})();
