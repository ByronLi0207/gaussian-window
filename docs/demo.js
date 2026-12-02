(() => {
  "use strict";

  const kernel = globalThis.GaussianWindow;
  const data = globalThis.GaussianWindowGrid;
  const byId = id => document.getElementById(id);

  const implementations = { scipy: "SciPy", r: "R truncnorm", window: "Gaussian Window" };
  const metrics = {
    variance: { label: "Conditional variance", threshold: 0.01, thresholdLabel: "1% relative error" },
    log_mass: { label: "Log interval mass", threshold: 1e-8, thresholdLabel: "10⁻⁸ absolute error" },
    mean_u: { label: "Normalized mean", threshold: 1e-8, thresholdLabel: "10⁻⁸ absolute error" },
  };
  const shapes = {
    close: "M -2.3 0 a 2.3 2.3 0 1 0 4.6 0 a 2.3 2.3 0 1 0 -4.6 0",
    large: "M 0 -4 L 4 0 L 0 4 L -4 0 Z",
    invalid: "M -4 -4 L 4 4 M -4 4 L 4 -4",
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
  const estimateInput = byId("estimate");
  const methodInput = byId("implementation");
  const hasR = data.rows.some(row => row.r.variance !== null);
  methodInput.querySelector('[value="r"]').hidden = !hasR;
  let method = "scipy";
  let metric = "variance";
  let selected = grid.get(keyOf(40, 1e-6));

  function toScientific(value, digits = 3) {
    const [digitsText, exponent] = value.toExponential(digits).split("e");
    return `${digitsText.replace("-", "−")} × 10<sup>${String(Number(exponent)).replace("-", "−")}</sup>`;
  }

  function formatValue(value, digits = 3) {
    if (value === null) return "Unavailable";
    if (value === -Infinity) return "−∞";
    if (!Number.isFinite(value)) return "Nonfinite";
    if (value === 0) return "0";
    const size = Math.abs(value);
    if (size < .001 || size >= 100000) return toScientific(value, digits);
    return Number(value.toPrecision(digits + 1)).toString().replace("-", "−");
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

  function varianceImpossible(value, ceiling) {
    return value !== null && (!Number.isFinite(value) || value <= 0 || value > ceiling);
  }

  function cellBand(row) {
    const value = row[method][metric];
    if (metric === "variance" && varianceImpossible(value, row.varianceCeiling)) return "invalid";
    if (!Number.isFinite(value)) return "unavailable";
    return displayedError(value, row) >= metrics[metric].threshold ? "large" : "close";
  }

  function legendDescriptions() {
    const { thresholdLabel } = metrics[metric];
    return {
      close: `error below ${thresholdLabel}`,
      large: `error at or above ${thresholdLabel}`,
      invalid: "impossible variance",
      unavailable: "estimate unavailable",
    };
  }

  function renderDetails() {
    const interval = `[${selected.a}, ${selected.b}]`;
    const name = implementations[method];
    const value = selected[method][metric];
    const state = cellBand(selected);
    const label = metrics[metric].label.toLowerCase();
    const valueLabel = formatValue(value, metric === "variance" ? 3 : 7);
    let finding;
    if (state === "unavailable") {
      finding = `${name} has no finite ${label} in this comparison`;
    } else if (state === "invalid" && Number.isFinite(value) && value > selected.varianceCeiling) {
      finding = `${name} gives a variance of ${valueLabel}, which is ${formatValue(value / selected.varianceCeiling, 2)} times the ceiling of ${formatValue(selected.varianceCeiling)}`;
    } else if (state === "invalid") {
      finding = `${name} gives a ${Number.isFinite(value) ? "nonpositive" : "nonfinite"} variance`;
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
      ...Object.entries(implementations).filter(([id]) => id !== "r" || hasR)
        .map(([id, caption]) => [caption, selected[id][metric]]),
    ];
    byId("case-values").innerHTML = measurements.map(([caption, number]) =>
      `<tr><td>${caption}</td><td>${formatValue(number, metric === "variance" ? 3 : 7)}</td></tr>`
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

  function renderGrid() {
    const legend = legendDescriptions();
    let close = 0;
    let unavailableCount = 0;
    let aboveCeiling = 0;
    for (const [key, { button, marker, title }] of tiles) {
      const row = grid.get(key);
      const state = cellBand(row);
      const active = row === selected;
      if (state === "close") close += 1;
      if (state === "unavailable") unavailableCount += 1;
      if (metric === "variance" && Number.isFinite(row[method].variance)
          && row[method].variance > row.varianceCeiling) aboveCeiling += 1;
      button.dataset.band = state;
      marker.setAttribute("d", shapes[state]);
      button.setAttribute("aria-pressed", String(active));
      button.setAttribute("tabindex", active ? "0" : "-1");
      const description = `${implementations[method]}, ${metrics[metric].label}, lower endpoint ${row.a}, nominal width ${row.nominalWidth}, ${legend[state]}`;
      button.setAttribute("aria-label", description);
      title.textContent = description;
    }
    const name = implementations[method];
    const label = metrics[metric].label.toLowerCase();
    const total = tiles.size;
    let finding;
    if (aboveCeiling > 0) {
      finding = `${name} returned ${aboveCeiling} ${aboveCeiling === 1 ? "variance" : "variances"} above the ceiling.`;
    } else if (unavailableCount === total) {
      finding = `${name} gave no finite ${label} estimates in ${total} windows.`;
    } else {
      const target = metric === "variance" ? "1%" : "10⁻⁸";
      finding = `${name} estimated ${label} within ${target} of the reference in ${close} of ${total} windows.`;
    }
    byId("figure-title").textContent = finding;
    widthInput.min = String(widths.findIndex(width => grid.has(keyOf(selected.a, width))));
    widthInput.value = String(widths.indexOf(selected.nominalWidth));
    const width = widthLabel(selected.nominalWidth);
    widthInput.setAttribute("aria-valuetext", width);
    byId("width-value").textContent = width;
    byId("width-context").innerHTML = `Nominal width at <var>a</var> = ${selected.a}`;
    const selectedPrefix = chart.dataset.compact === "true" ? "" : "Selected window ";
    byId("plot-selection").textContent = `${selectedPrefix}[${selected.a}, ${selected.b}]`;
    const { thresholdLabel } = metrics[metric];
    const marks = [["•", `< ${thresholdLabel}`], ["◆", `≥ ${thresholdLabel}`]];
    if (metric === "variance") marks.push(["×", "Nonpositive, nonfinite, or above width²/4"]);
    if (unavailableCount > 0) marks.push(["—", "No finite estimate"]);
    byId("legend").replaceChildren(...marks.map(([symbol, label]) => {
      const item = document.createElement("span");
      const mark = document.createElement("strong");
      mark.setAttribute("aria-hidden", "true");
      mark.textContent = symbol;
      item.append(mark, label);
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

  const impossibleCount = data.rows.filter(row => varianceImpossible(row.scipy.variance, row.varianceCeiling)).length;
  const findingCount = `${impossibleCount} of ${data.rows.length}`;
  byId("headline-count").textContent = findingCount;
  byId("grid-description").textContent = `Figure 1. Errors against a ${data.referencePrecision}-digit reference at the represented endpoints.`;
  byId("validation-caption").textContent = `Table 1. Maximum error against the ${data.referencePrecision}-digit reference across the ${data.rows.length} synthetic stress windows.`;
  const tableMethods = [
    ["package", "Gaussian Window"], ["quadpack", "Adaptive quadrature"],
    ["scipy", "SciPy"], ["r", "R truncnorm"],
  ];
  const summaries = ["log_mass_abs_error", "mean_u_abs_error", "variance_u_rel_error"];
  for (const [key, label] of tableMethods) {
    const measured = data.validationMetrics[key];
    if (!measured || (key === "r" && !hasR)) continue;
    const errors = summaries.map(quantity => measured[quantity]?.max);
    if (!errors.some(Number.isFinite)) continue;
    const row = document.createElement("tr");
    row.innerHTML = `<th scope="row">${label}</th>${errors.map(error =>
      `<td>${Number.isFinite(error) ? formatValue(error, 2) : "—"}</td>`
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
  estimateInput.addEventListener("change", () => {
    metric = estimateInput.value;
    renderGrid();
  });
  methodInput.addEventListener("change", () => {
    method = methodInput.value;
    renderGrid();
  });
  widthInput.addEventListener("input", () => {
    selectRow(grid.get(keyOf(selected.a, widths[Number(widthInput.value)])));
  });
  byId("sloped-window").addEventListener("click", () => {
    const sloped = grid.get(keyOf(8, 0.1));
    metric = estimateInput.value = "variance";
    method = methodInput.value = sloped.r.variance === null ? "scipy" : "r";
    selectRow(sloped, true);
  });
  layoutGrid();
  new ResizeObserver(layoutGrid).observe(chartFrame);

  function inputNumber(id, message) {
    const text = byId(id).value.trim();
    const number = Number(text);
    if (text === "" || !Number.isFinite(number) || /^[-+]?0[xob]/i.test(text)) throw new RangeError(message);
    return number;
  }

  const reportingFields = byId("calculator-output").querySelectorAll("tbody td[id]");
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
      const a = inputNumber("calc-a", "Enter a finite lower endpoint.");
      const widthMode = byId("calc-mode").value === "width";
      const second = inputNumber("calc-second", widthMode ? "Enter a finite width." : "Enter a finite upper endpoint.");
      const rtol = inputNumber("calc-rtol", "Enter a finite relative tolerance.");
      const result = widthMode
        ? kernel.windowMomentsFromWidth(a, second, { rtol })
        : kernel.windowMoments(a, second, { rtol });
      for (const field of reportingFields) {
        const value = result[field.id.slice(5)];
        field.textContent = decimalValue(value);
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
      byId("calc-error").textContent = error.message;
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
    const quantities = Object.keys(metrics);
    const header = columns.concat(series.flatMap(impl => quantities.map(name => `${impl}_${name}`)));
    const values = rows.map(row => {
      const values = [row.a, row.b, row.nominalWidth, row.width, row.varianceCeiling];
      values.push(...series.flatMap(impl => quantities.map(name =>
        impl === "reference" ? row.referenceDecimal[name] : row[impl][name])));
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
