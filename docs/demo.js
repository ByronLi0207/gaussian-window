(() => {
  "use strict";

  const kernel = globalThis.GaussianWindow;
  const data = globalThis.GaussianWindowGrid;
  const byId = id => document.getElementById(id);
  const buttons = query => [...document.querySelectorAll(query)];

  const implementations = {
    scipy: "SciPy",
    r: "R truncnorm",
    window: "Gaussian Window",
  };
  const metrics = {
    variance: { label: "Conditional variance", threshold: 0.01, thresholdLabel: "1% relative error" },
    log_mass: { label: "Log interval mass", threshold: 1e-8, thresholdLabel: "10⁻⁸ absolute error" },
    mean_u: { label: "Normalized mean", threshold: 1e-8, thresholdLabel: "10⁻⁸ absolute error" },
  };
  const symbols = { close: "·", large: "≈", invalid: "×", unavailable: "—", outside: "" };

  const keyOf = (a, nominalWidth) => `${a}:${nominalWidth}`;
  const grid = new Map(data.rows.map(row => {
    row.window = kernel.windowMoments(row.a, row.b);
    return [keyOf(row.a, row.nominalWidth), row];
  }));
  const anchors = [...new Set(data.rows.map(row => row.a))].sort((a, b) => a - b);
  const widths = [...new Set(data.rows.map(row => row.nominalWidth))].sort((a, b) => b - a);
  const hasR = data.rows.some(row => row.r.variance !== null);
  document.querySelector("[data-method=r]").hidden = !hasR;
  const tiles = new Map();
  const chart = byId("chart");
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

  function displayedError(value, row) {
    const ref = row.reference[metric];
    return metric === "variance" ? Math.abs(value / ref - 1) : Math.abs(value - ref);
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
      close: `Below ${thresholdLabel}`,
      large: `At or above ${thresholdLabel}`,
      ...(metric === "variance" ? { invalid: "Impossible variance" } : {}),
      ...(metric === "log_mass" || data.rows.some(row => row[method][metric] === null)
        ? { unavailable: "Estimate unavailable" } : {}),
      outside: "Outside supported scope",
    };
  }

  function detailStory(row, state, value) {
    const name = implementations[method];
    if (state === "unavailable") return `${name} provides no finite estimate of this quantity in the comparison.`;
    if (state === "invalid") {
      if (!Number.isFinite(value)) return `<strong>${name}</strong> returns a nonfinite variance.`;
      if (value <= 0) return `<strong>${name}</strong> returns a nonpositive variance for a window with positive width.`;
      return `<strong>${name}</strong> is ${formatValue(value / row.varianceCeiling, 2)} times the variance ceiling.`;
    }
    const error = displayedError(value, row);
    const description = metric === "variance"
      ? `${formatValue(100 * error)}% relative error`
      : `${formatValue(error)} absolute error`;
    return `<strong>${name}</strong> has ${description} on this window.`;
  }

  function renderDetails() {
    const row = selected;
    const selectedMetric = metrics[metric].label;
    const selectedValue = row[method][metric];
    const description = {
      variance: "Any distribution supported on this interval has variance at most the squared width divided by four.",
      log_mass: "Log probability of the standard normal falling within this window, using the natural logarithm.",
      mean_u: "The mean on the scale from 0 at the lower endpoint to 1 at the upper endpoint.",
    }[metric];
    const measurements = [
      ...(metric === "variance" ? [["Variance ceiling", row.varianceCeiling, ""]] : []),
      ["High-precision reference", row.reference[metric], ""],
      ...Object.entries(implementations).map(([id, caption]) => [
        caption,
        row[id][metric],
        id === "window" ? "computed" : metric === "variance" &&
          varianceImpossible(row[id][metric], row.varianceCeiling) ? "is-impossible" : "",
      ]),
    ];
    byId("case").innerHTML = `
      <h3>${selectedMetric}</h3>
      <p class="interval">[${row.a}, ${row.b}]</p>
      <p class="case-description">${description}</p>
      <dl class="case-data">
        ${measurements.map(([caption, value, style]) =>
          `<div class="${style}"><dt>${caption}</dt><dd>${formatValue(value, metric === "variance" ? 3 : 7)}</dd></div>`
        ).join("")}
      </dl>
      <p class="case-story">${detailStory(row, cellBand(row), selectedValue)}</p>`;
  }

  function renderGrid() {
    const legend = legendDescriptions();
    for (const [key, button] of tiles) {
      const row = grid.get(key);
      const state = cellBand(row);
      const name = implementations[method];
      button.dataset.band = state;
      button.textContent = symbols[state];
      button.setAttribute("aria-pressed", String(row === selected));
      button.tabIndex = row === selected ? 0 : -1;
      const description = `${name}, ${metrics[metric].label}, lower endpoint ${row.a}, nominal width ${row.nominalWidth}: ${legend[state] ?? "Estimate unavailable"}`;
      button.setAttribute("aria-label", description);
      button.title = description;
    }
    byId("legend").innerHTML = Object.entries(legend).map(([state, label]) =>
      `<span><i class="swatch ${state}" aria-hidden="true">${symbols[state]}</i>${label}</span>`
    ).join("");
    renderDetails();
  }

  function chartElement(tag, className, text = "") {
    const element = document.createElement(tag);
    element.className = className;
    element.textContent = text;
    chart.append(element);
    return element;
  }

  function selectRow(row, moveFocus = false) {
    selected = row;
    renderGrid();
    if (moveFocus) tiles.get(keyOf(row.a, row.nominalWidth)).focus();
  }

  function markPressed(group, active) {
    for (const button of buttons(`[data-${group}]`)) {
      button.setAttribute("aria-pressed", String(button.dataset[group] === active));
    }
  }

  function steer(event, row, column) {
    const steps = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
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
  byId("headline-count").innerHTML = `${impossibleCount} <span class="denominator">/ ${data.rows.length}</span>`;
  byId("headline-count").setAttribute("aria-label", `${impossibleCount} of ${data.rows.length} SciPy cases`);
  const referencePrecision = data.referencePrecision ? ` with ${data.referencePrecision}-digit arithmetic` : "";
  byId("grid-description").textContent =
    `Compare standard normal windows with results computed${referencePrecision}. Select a cell to inspect the estimates.`;
  chartElement("div", "axis-title", "Nominal interval width");
  chartElement("div", "vertical-axis", "Lower bound");
  for (const width of widths) {
    const label = chartElement("div", "tick");
    label.innerHTML = `10<sup>${String(Math.round(Math.log10(width))).replace("-", "−")}</sup>`;
  }
  for (const [y, a] of anchors.entries()) {
    chartElement("div", "tick-row", String(a));
    for (const [x, width] of widths.entries()) {
      const key = keyOf(a, width);
      const row = grid.get(key);
      if (!row) {
        const outside = chartElement("div", "outside");
        outside.title = "Outside supported scope";
        outside.setAttribute("aria-hidden", "true");
        continue;
      }
      const button = chartElement("button", "tile");
      button.type = "button";
      button.dataset.case = key;
      button.addEventListener("click", () => selectRow(row));
      button.addEventListener("keydown", event => steer(event, y, x));
      tiles.set(key, button);
    }
  }
  for (const button of buttons("[data-method]")) {
    button.addEventListener("click", () => {
      method = button.dataset.method;
      markPressed("method", method);
      renderGrid();
    });
  }
  for (const button of buttons("[data-metric]")) {
    button.addEventListener("click", () => {
      metric = button.dataset.metric;
      markPressed("metric", metric);
      renderGrid();
    });
  }
  byId("sloped-window").addEventListener("click", () => {
    const sloped = grid.get(keyOf(8, 0.1));
    metric = "variance";
    method = sloped.r.variance === null ? "scipy" : "r";
    markPressed("metric", metric);
    markPressed("method", method);
    selectRow(sloped, true);
  });
  renderGrid();

  function inputNumber(id, message) {
    const text = byId(id).value.trim();
    const number = Number(text);
    if (text === "" || !Number.isFinite(number) || /^[-+]?0[xob]/i.test(text)) throw new RangeError(message);
    return number;
  }

  function calculate() {
    const reportingFields = [...byId("calculator-output").querySelectorAll("dd")];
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
        field.innerHTML = formatValue(value, 8);
      }
      byId("calc-error").textContent = "";
    } catch (error) {
      for (const field of reportingFields) field.textContent = "—";
      byId("calc-error").textContent = error.message;
    }
  }

  byId("calc-mode").addEventListener("change", () => {
    const widthMode = byId("calc-mode").value === "width";
    byId("calc-second-label").textContent = widthMode ? "Explicit width" : "Upper endpoint b";
    byId("calc-error").textContent = "";
  });
  byId("calculator-form").addEventListener("submit", event => {
    event.preventDefault();
    calculate();
  });
  calculate();

  byId("download-grid").addEventListener("click", () => {
    const columns = ["a", "b", "nominal_width", "represented_width", "variance_ceiling"];
    const series = ["reference", "scipy", "r", "window"];
    const quantities = Object.keys(metrics);
    const header = columns.concat(series.flatMap(impl => quantities.map(name => `${impl}_${name}`)));
    const csv = [header.join(",")];
    for (const row of data.rows) {
      const values = [row.a, row.b, row.nominalWidth, row.width, row.varianceCeiling];
      values.push(...series.flatMap(impl => quantities.map(name => row[impl][name])));
      csv.push(values.join(","));
    }
    const url = URL.createObjectURL(new Blob([csv.join("\n") + "\n"], { type: "text/csv;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "gaussian-window-stress-grid.csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
})();
