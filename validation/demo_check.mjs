import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { setTimeout as delay } from "node:timers/promises";

const docs = new URL("../docs/", import.meta.url);

async function kernelResults() {
  await import(new URL("quadrature-rules.js", docs));
  await import(new URL("gaussian-window.js", docs));
  const kernel = globalThis.GaussianWindow;
  let input = "";
  for await (const chunk of process.stdin) input += chunk;
  const requests = JSON.parse(input);
  const replies = requests.map(({ mode, a, second, options }) => {
    try {
      const result = mode === "width"
        ? kernel.windowMomentsFromWidth(a, second, options)
        : kernel.windowMoments(a, second, options);
      return { result };
    } catch (error) {
      return { error: error.message };
    }
  });
  const encodeNumber = (_, value) => {
    if (typeof value === "number" && !Number.isFinite(value)) return String(value);
    return value;
  };
  console.log(JSON.stringify({ node: process.version, replies }, encodeNumber));
}

async function readPort(profile, chrome) {
  const info = join(profile, "DevToolsActivePort");
  for (let attempt = 0; attempt < 100; attempt++) {
    if (chrome.exitCode !== null) throw new Error("Chrome stopped before DevTools opened.");
    try {
      return (await readFile(info, "utf8")).split("\n")[0];
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
    }
    await delay(100);
  }
  throw new Error("Chrome did not announce a local DevTools port.");
}

function callDevTools(socket) {
  let id = 0;
  return (method, params) => new Promise((resolve, reject) => {
    const request = ++id;
    const deadline = setTimeout(() => {
      socket.removeEventListener("message", receive);
      reject(new Error(`DevTools timed out in ${method}`));
    }, 6000);
    function receive(event) {
      const reply = JSON.parse(event.data);
      if (reply.id !== request) return;
      clearTimeout(deadline);
      socket.removeEventListener("message", receive);
      if (reply.error) reject(new Error(reply.error.message));
      else resolve(reply.result);
    }
    socket.addEventListener("message", receive);
    socket.send(JSON.stringify({ id: request, method, params }));
  });
}

async function browserSmoke(executable) {
  if (typeof WebSocket === "undefined") throw new Error("Use Node 22+ for the browser check.");
  const validation = fileURLToPath(new URL(".", import.meta.url));
  const profile = await mkdtemp(join(validation, ".demo-profile-"));
  const page = new URL("index.html", docs).href;
  const chrome = spawn(executable, [
    "--headless=new", "--disable-background-networking", "--disable-extensions",
    "--no-first-run", "--remote-debugging-port=0", "--force-device-scale-factor=1",
    `--user-data-dir=${profile}`, "--window-size=1600,1200", page,
  ], { env: { ...process.env, TMPDIR: profile }, stdio: "ignore" });
  const exited = new Promise(resolve => {
    chrome.once("exit", resolve);
    chrome.once("error", resolve);
  });
  let socket;
  try {
    const port = await Promise.race([
      readPort(profile, chrome),
      exited.then(() => { throw new Error("The Chrome executable failed to start."); }),
    ]);
    const request = await fetch(`http://127.0.0.1:${port}/json`, { signal: AbortSignal.timeout(6000) });
    const tabs = await request.json();
    const tab = tabs.find(target => target.type === "page" && target.url === page);
    assert(tab, "The demo opened at its local file URL.");
    socket = new WebSocket(tab.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {
      const deadline = setTimeout(() => reject(new Error("DevTools connection timed out.")), 6000);
      socket.addEventListener("open", () => { clearTimeout(deadline); resolve(); }, { once: true });
      socket.addEventListener("error", () => { clearTimeout(deadline); reject(new Error("DevTools connection failed.")); }, { once: true });
    });
    const call = callDevTools(socket);
    const evaluate = async expression => {
      const response = await call("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
      assert.equal(response.exceptionDetails, undefined, JSON.stringify(response.exceptionDetails));
      return response.result.value;
    };
    await evaluate("document.readyState === 'complete' || new Promise(resolve => addEventListener('load', resolve, {once: true}))");
    await call("Emulation.setDeviceMetricsOverride", { width: 1600, height: 1200, deviceScaleFactor: 1, mobile: false });
    const initial = await evaluate(`({
      title: document.querySelector("h1").textContent,
      cells: document.querySelectorAll(".tile").length,
      selected: document.querySelector(".tile[aria-pressed=true]").dataset.case,
      headline: document.querySelector("#headline-count").textContent,
      breakdown: document.querySelector("#headline-breakdown").textContent,
      figureTitle: document.querySelector("#figure-title").textContent,
      detail: document.querySelector("#case-values").textContent,
      caption: document.querySelector("#grid-description").textContent,
      above: document.querySelectorAll('[data-band="above"]').length,
      nonpositive: document.querySelectorAll('[data-band="nonpositive"]').length,
      badLinks: [...document.querySelectorAll("a[href^='#']")].filter(a => !a.hash || !document.querySelector(a.hash)).length,
      horizontalOverflow: document.documentElement.scrollWidth > innerWidth,
      resources: performance.getEntriesByType("resource").map(resource => resource.name)
    })`);
    assert.match(initial.title, /Gaussian Window: moments of narrow normal intervals/);
    assert.equal(initial.cells, 81);
    assert.equal(initial.selected, "40:0.000001");
    assert.equal(initial.headline, "60 of 81");
    assert.equal(initial.breakdown, "35 variances exceeded the ceiling and 25 were nonpositive");
    assert.equal(initial.figureTitle, "Conditional variance error across the grid");
    assert.match(initial.caption, /110 decimal digits of working precision/);
    assert.equal(initial.above, 35);
    assert.equal(initial.nonpositive, 25);
    assert.match(initial.detail, /Variance ceiling/);
    assert.match(initial.detail, /scipy\.stats\.truncnorm\.stats/);
    assert.equal(initial.badLinks, 0);
    assert.equal(initial.horizontalOverflow, false);
    assert(initial.resources.every(url => url.startsWith("file:")), "The local demo requested no remote assets.");
    const alternateScipy = await evaluate(`(() => {
      const method = document.querySelector("#implementation");
      const alternate = method.querySelector('[value="scipy_truncate"]');
      const recorded = globalThis.GaussianWindowGrid.rows.some(row => row.scipy_truncate?.variance != null);
      if (alternate.hidden) return { hidden: true, recorded };
      method.value = "scipy_truncate";
      method.dispatchEvent(new Event("change"));
      const above = document.querySelectorAll('[data-band="above"]').length;
      const nonpositive = document.querySelectorAll('[data-band="nonpositive"]').length;
      const result = document.querySelector("#case").textContent;
      document.querySelector('#estimate [value="log_mass"]').click();
      const missing = document.querySelectorAll('[data-band="unavailable"]').length;
      const missingText = document.querySelector("#case").textContent;
      method.value = "scipy";
      method.dispatchEvent(new Event("change"));
      document.querySelector('#estimate [value="variance"]').click();
      return { hidden: false, recorded, above, nonpositive, result, missing, missingText };
    })()`);
    assert.equal(alternateScipy.hidden, !alternateScipy.recorded);
    if (alternateScipy.recorded) {
      assert.equal(alternateScipy.above, 38);
      assert.equal(alternateScipy.nonpositive, 0);
      assert.match(alternateScipy.result, /scipy\.stats\.truncate\(Normal\(\)\)\.variance\(\)/);
      assert.equal(alternateScipy.missing, 81);
      assert.match(alternateScipy.missingText, /no log interval mass estimate/);
    }
    const metrics = await evaluate(`(() => {
      document.querySelector('#estimate [value="log_mass"]').click();
      const mass = document.querySelector("#detail-heading").textContent;
      const massTitle = document.querySelector("#figure-title").textContent;
      document.querySelector('#estimate [value="mean_u"]').click();
      return [mass, document.querySelector("#detail-heading").textContent,
        massTitle, document.querySelector("#figure-title").textContent];
    })()`);
    assert.match(metrics[0], /Log interval mass/);
    assert.match(metrics[1], /Normalized mean/);
    assert.equal(metrics[2], "Log interval mass error across the grid");
    assert.equal(metrics[3], "Normalized mean error across the grid");

    await evaluate('document.querySelector(".tile[aria-pressed=true]").focus()');
    await call("Input.dispatchKeyEvent", { type: "keyDown", key: "ArrowRight", code: "ArrowRight", windowsVirtualKeyCode: 39 });
    await call("Input.dispatchKeyEvent", { type: "keyUp", key: "ArrowRight", code: "ArrowRight", windowsVirtualKeyCode: 39 });
    assert.equal(await evaluate('document.activeElement.dataset.case'), "40:1e-7");
    assert.equal(await evaluate('document.activeElement.getAttribute("aria-pressed")'), "true");

    const width = await evaluate(`(() => {
      const width = document.querySelector("#window-width");
      width.value = "7";
      width.dispatchEvent(new Event("input"));
      return [
        document.querySelector(".tile[aria-pressed=true]").dataset.case,
        document.querySelector("#width-value").textContent,
      ];
    })()`);
    assert.deepEqual(width, ["40:1e-8", "10⁻⁸"]);

    const sloped = await evaluate(`(() => {
      document.querySelector("#sloped-window").click();
      return [
        document.activeElement.dataset.case,
        document.querySelector("#implementation").value,
        document.querySelector("#estimate input:checked").value,
        document.querySelector("#case").textContent,
        document.querySelector("#implementation [value=r]").hidden,
        document.querySelector("#width-context").textContent,
      ];
    })()`);
    assert.equal(sloped[0], "8:0.1");
    assert.equal(sloped[1], sloped[4] ? "scipy" : "r");
    assert.equal(sloped[2], "variance");
    assert.match(sloped[3], /\[8, 8\.1\]/);
    assert.equal(sloped[5], "Nominal width at a = 8");

    const calculator = await evaluate(`(() => {
      const a = document.querySelector("#calc-a");
      const second = document.querySelector("#calc-second");
      const mode = document.querySelector("#calc-mode");
      const form = document.querySelector("#calculator-form");
      const results = () => [...document.querySelectorAll("#calculator-output td[id]")]
        .map(cell => cell.textContent);
      const cleared = () => results().every(text => text === "—");
      const originalVariance = document.querySelector("#calc-variance").textContent;
      mode.value = "width";
      mode.dispatchEvent(new Event("change"));
      const modeCleared = cleared();
      const modeStatus = document.querySelector("#calc-status")?.textContent;
      form.requestSubmit();
      const widthError = document.querySelector("#calc-error").textContent;
      mode.value = "endpoints";
      mode.dispatchEvent(new Event("change"));
      a.value = "40";
      second.value = "40";
      form.requestSubmit();
      const error = document.querySelector("#calc-error").textContent;
      mode.value = "width";
      mode.dispatchEvent(new Event("change"));
      second.value = "1e-20";
      form.requestSubmit();
      const variance = document.querySelector("#calc-variance").textContent;
      const inputsCleared = [];
      for (const [id, value] of [["calc-a", "20"], ["calc-second", "2e-20"], ["calc-rtol", "1e-8"]]) {
        const input = document.getElementById(id);
        input.value = value;
        input.dispatchEvent(new Event("input", { bubbles: true }));
        inputsCleared.push(cleared());
        form.requestSubmit();
      }
      return {
        originalVariance, modeCleared, modeStatus, widthError, inputsCleared,
        finalStatus: document.querySelector("#calc-status")?.textContent,
        error, finalError: document.querySelector("#calc-error").textContent,
        logMass: document.querySelector("#calc-log_mass").textContent,
        variance,
      };
    })()`);
    assert.match(calculator.originalVariance, /e-\d+|× 10/);
    assert.match(calculator.widthError, /log-density drop/i);
    assert.match(calculator.error, /endpoints|width/i);
    assert.equal(calculator.finalError, "");
    assert.match(calculator.logMass, /[−-]\d/);
    assert.match(calculator.variance, /e-\d+|× 10/);
    assert.match(calculator.modeStatus, /calculate moments/i);
    assert.equal(calculator.finalStatus, "");
    const tolerance = await evaluate(`(() => {
      const mode = document.querySelector("#calc-mode");
      mode.value = "endpoints";
      mode.dispatchEvent(new Event("change"));
      document.querySelector("#calc-a").value = "0";
      document.querySelector("#calc-second").value = "1";
      const limit = document.querySelector("#calc-rtol");
      limit.value = "1e-150";
      document.querySelector("#calculator-form").requestSubmit();
      return {
        note: document.getElementById(limit.getAttribute("aria-describedby")).textContent,
        error: document.querySelector("#calc-error").textContent,
        empty: document.querySelector("#calc-variance").textContent === "—",
      };
    })()`);
    assert.match(tolerance.note, /\(0, 1\].*at most 64 nodes/);
    assert.match(tolerance.error, /cannot be reached with at most 64 nodes/);
    assert.equal(tolerance.empty, true);
    const narrowMean = await evaluate(`(() => {
      const mode = document.querySelector("#calc-mode");
      mode.value = "endpoints";
      mode.dispatchEvent(new Event("change"));
      document.querySelector("#calc-a").value = "40";
      document.querySelector("#calc-second").value = "40.000000001";
      document.querySelector("#calc-rtol").value = "1e-12";
      document.querySelector("#calculator-form").requestSubmit();
      return {
        display: document.querySelector("#calc-mean").textContent,
        value: globalThis.GaussianWindow.windowMoments(40, 40.000000001).mean,
      };
    })()`);
    const exportChecks = await evaluate(`(async () => {
      const byId = id => document.getElementById(id);
      const records = text => {
        const [header, ...lines] = text.trimEnd().split("\\n");
        const names = header.split(",");
        return lines.map(line => Object.fromEntries(line.split(",")
          .map((value, index) => [names[index], value])));
      };
      const clipboardDescriptor = Object.getOwnPropertyDescriptor(navigator, "clipboard");
      const createObjectURL = URL.createObjectURL;
      const anchorClick = HTMLAnchorElement.prototype.click;
      const downloads = [];
      let clipboard = "";
      let nextBlob;
      const clipboardStub = { writeText: async text => { clipboard = text; } };
      Object.defineProperty(navigator, "clipboard", { configurable: true, value: clipboardStub });
      URL.createObjectURL = blob => { nextBlob = blob; return "blob:test"; };
      HTMLAnchorElement.prototype.click = function() { downloads.push(this.download); };
      const copy = async id => {
        byId(id).click();
        await Promise.resolve();
        return clipboard;
      };
      try {
        const calcText = await copy("copy-calculator");
        byId("download-calculator").click();
        const calcDownload = await nextBlob.text();
        const calc = records(calcText)[0];
        const expected = globalThis.GaussianWindow.windowMoments(40, 40.000000001);
        const calculatorMatches = ["mode", "a", "b", "explicit_width", "rtol", ...Object.keys(expected)]
          .every((name, i) => Object.keys(calc)[i] === name) &&
          calc.mode === "endpoints" && Number(calc.a) === 40 &&
          Number(calc.b) === 40.000000001 && calc.explicit_width === "" &&
          Number(calc.rtol) === 1e-12 &&
          Object.entries(expected).every(([name, value]) => Object.is(Number(calc[name]), value));
        const displayMatches = [...document.querySelectorAll("#calculator-output td[id]")]
          .every(cell => Object.is(Number(cell.textContent), expected[cell.id.slice(5)]));

        const oneRow = await copy("copy-grid");
        byId("download-grid").click();
        const allRows = await nextBlob.text();
        const selected = records(oneRow)[0];
        const reference = globalThis.GaussianWindowGrid.rows.find(row => row.a === 8 && row.nominalWidth === 0.1);
        const momentNames = ["variance", "log_mass", "mean_u"];
        const comparatorNames = reference.scipy_truncate?.variance == null
          ? ["scipy", "r", "window"] : ["scipy", "r", "window", "scipy_truncate"];
        const gridMatches = records(oneRow).length === 1 && records(allRows).length === 81 &&
          Number(selected.a) === 8 && Number(selected.b) === 8.1 &&
          momentNames.every(name => selected["reference_" + name] === reference.referenceDecimal[name]) &&
          comparatorNames.every(method => momentNames.every(name => {
            const result = reference[method][name];
            const expected = result === null ? "" : Object.is(result, -0) ? "-0" : String(result);
            return selected[method + "_" + name] === expected;
          })) &&
          oneRow.split("\\n")[0] === [
            "a", "b", "nominal_width", "represented_width", "variance_ceiling",
            ...["reference", ...comparatorNames].flatMap(method => momentNames.map(name => method + "_" + name)),
          ].join(",") &&
          allRows.split("\\n").includes(oneRow.split("\\n")[1]);

        clipboardStub.writeText = async () => { throw new Error("Clipboard permission denied."); };
        await copy("copy-calculator");
        const fallback = byId("calculator-copy-text");
        const selectable = !fallback.hidden && fallback.value === calcText &&
          fallback.selectionStart === 0 && fallback.selectionEnd === calcText.length;
        byId("calc-a").dispatchEvent(new Event("input", { bubbles: true }));
        const invalidated = fallback.hidden && byId("copy-calculator").disabled &&
          byId("download-calculator").disabled;

        clipboardStub.writeText = async text => { clipboard = text; };
        byId("calc-mode").value = "width";
        byId("calc-mode").dispatchEvent(new Event("change"));
        byId("calc-a").value = "1e160";
        byId("calc-second").value = "1e-161";
        byId("calculator-form").requestSubmit();
        const extreme = records(await copy("copy-calculator"))[0];
        const retainsNonfinite = extreme.mode === "width" && extreme.b === "" &&
          Number(extreme.explicit_width) === 1e-161 && extreme.log_mass === "-Infinity";

        return { calculatorMatches, displayMatches, gridMatches, downloads, selectable, invalidated,
          sameCalculatorCsv: calcText === calcDownload, retainsNonfinite };
      } finally {
        if (clipboardDescriptor) Object.defineProperty(navigator, "clipboard", clipboardDescriptor);
        else delete navigator.clipboard;
        URL.createObjectURL = createObjectURL;
        HTMLAnchorElement.prototype.click = anchorClick;
      }
    })()`);
    assert.deepEqual(exportChecks, {
      calculatorMatches: true,
      displayMatches: true,
      gridMatches: true,
      downloads: ["gaussian-window-result.csv", "gaussian-window-stress-grid.csv"],
      selectable: true,
      invalidated: true,
      sameCalculatorCsv: true,
      retainsNonfinite: true,
    });
    const mobile = [];
    for (const width of [390, 400, 320]) {
      await call("Emulation.setDeviceMetricsOverride", { width, height: 844, deviceScaleFactor: 1, mobile: true });
      mobile.push(await evaluate(`new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => {
        const chart = document.querySelector("#chart");
        const frame = chart.parentElement;
        const ticks = [...chart.querySelectorAll('.tick[text-anchor="middle"]')]
          .map(tick => tick.getBoundingClientRect());
        resolve({
          width: innerWidth,
          pageOverflow: document.documentElement.scrollWidth > innerWidth,
          chartOverflow: frame.scrollWidth > frame.clientWidth,
          cells: chart.querySelectorAll(".tile").length,
          tickCount: ticks.length,
          readableTicks: ticks.every((tick, i) => tick.height >= 11 &&
            ticks.slice(0, i).every(other => other.right <= tick.left ||
              tick.right <= other.left || other.bottom <= tick.top || tick.bottom <= other.top)),
        });
      })))`));
    }
    assert.deepEqual({
      modeCleared: calculator.modeCleared,
      inputsCleared: calculator.inputsCleared,
      displayedMean: Number(narrowMean.display),
      mobile,
    }, {
      modeCleared: true,
      inputsCleared: [true, true, true],
      displayedMean: narrowMean.value,
      mobile: [390, 400, 320].map(width => ({
        width, pageOverflow: false, chartOverflow: false, cells: 81,
        tickCount: 11, readableTicks: true,
      })),
    }, `Exact calculator mean is ${narrowMean.value} and the displayed mean was ${narrowMean.display}.`);
    assert(narrowMean.value > 40 && narrowMean.value < 40.000000001);
    await evaluate('document.querySelector(".tile[aria-pressed=true]").focus()');
    await call("Input.dispatchKeyEvent", { type: "keyDown", key: "ArrowRight", code: "ArrowRight", windowsVirtualKeyCode: 39 });
    await call("Input.dispatchKeyEvent", { type: "keyUp", key: "ArrowRight", code: "ArrowRight", windowsVirtualKeyCode: 39 });
    assert.equal(await evaluate('document.activeElement.dataset.case'), "8:0.01");

    const precision = await evaluate(`(() => {
      const choose = (id, value) => {
        if (id === "estimate") {
          document.querySelector('#estimate [value="' + value + '"]').click();
          return;
        }
        const select = document.getElementById(id);
        select.value = value;
        select.dispatchEvent(new Event("change"));
      };
      const selectWindow = key => document.querySelector('[data-case="' + key + '"]')
        .dispatchEvent(new MouseEvent("click"));
      const readout = () => document.querySelector("#case").textContent;
      choose("implementation", "window");
      choose("estimate", "log_mass");
      selectWindow("40:0.000001");
      const showcase = readout();
      selectWindow("1000:0.0001");
      const deeperTail = readout();
      choose("estimate", "variance");
      selectWindow("0:1e-11");
      return [showcase, deeperTail, readout()];
    })()`);
    await call("Page.addScriptToEvaluateOnNewDocument", {
      source: `Object.defineProperty(globalThis, "GaussianWindowGrid", {
        configurable: true,
        set(data) {
          for (const row of data.rows) {
            for (const metric of Object.keys(row.r)) row.r[metric] = null;
          }
          if (data.validationMetrics) delete data.validationMetrics.r;
          Object.defineProperty(globalThis, "GaussianWindowGrid", { value: data });
        }
      });`,
    });
    await call("Page.enable");
    const loaded = new Promise((resolve, reject) => {
      const deadline = setTimeout(() => reject(new Error("Core-only demo load timed out.")), 6000);
      function receive(event) {
        if (JSON.parse(event.data).method !== "Page.loadEventFired") return;
        clearTimeout(deadline);
        socket.removeEventListener("message", receive);
        resolve();
      }
      socket.addEventListener("message", receive);
    });
    await call("Page.navigate", { url: page + "?core-only-test" });
    await loaded;
    const coreOnly = await evaluate(`({
      rHidden: document.querySelector("#implementation [value=r]").hidden,
      staleR: document.querySelector('[aria-labelledby="validation"] table').textContent.includes("R truncnorm"),
      methods: [...document.querySelectorAll("#validation-results th")].map(cell => cell.textContent),
    })`);
    assert.deepEqual({
      showcaseError: /2\.733 × 10−14 absolute error/.test(precision[0]),
      deepTailError: /4\.656 × 10−12 absolute error/.test(precision[1]),
      tinyVarianceError: /6\.550 × 10−15% relative error/.test(precision[2]),
      ...coreOnly,
    }, {
      showcaseError: true, deepTailError: true, tinyVarianceError: true,
      rHidden: true, staleR: false,
      methods: ["Gaussian Window", "Adaptive quadrature", "scipy.stats.truncnorm.stats",
        ...(alternateScipy.recorded ? ["scipy.stats.truncate(Normal())"] : [])],
    }, `Precision and core-only regression: ${JSON.stringify({ precision, coreOnly })}`);
    console.log("Chrome demo check passed (controls, exact CSV, precision, core-only data, 320/390/400px).");
  } finally {
    if (socket) socket.close();
    chrome.kill();
    await exited;
    await rm(profile, { recursive: true });
  }
}

const args = process.argv.slice(2);
if (args[0] === "--browser" && args.length === 2) await browserSmoke(args[1]);
else if (args.length === 0) await kernelResults();
else throw new Error("Usage: node validation/demo_check.mjs [--browser /path/to/chrome]");
