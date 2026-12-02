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
      figureTitle: document.querySelector("#figure-title").textContent,
      detail: document.querySelector("#case-values").textContent,
      badLinks: [...document.querySelectorAll("a[href^='#']")].filter(a => !a.hash || !document.querySelector(a.hash)).length,
      horizontalOverflow: document.documentElement.scrollWidth > innerWidth,
      resources: performance.getEntriesByType("resource").map(resource => resource.name)
    })`);
    assert.match(initial.title, /Gaussian Window: moments of narrow normal intervals/);
    assert.equal(initial.cells, 81);
    assert.equal(initial.selected, "40:0.000001");
    assert.equal(initial.headline, "60 of 81");
    assert.equal(initial.figureTitle, "SciPy returned 35 variances above the ceiling.");
    assert.match(initial.detail, /Variance ceiling/);
    assert.equal(initial.badLinks, 0);
    assert.equal(initial.horizontalOverflow, false);
    assert(initial.resources.every(url => url.startsWith("file:")), "The local demo requested no remote assets.");
    const metrics = await evaluate(`(() => {
      const estimate = document.querySelector("#estimate");
      estimate.value = "log_mass";
      estimate.dispatchEvent(new Event("change"));
      const mass = document.querySelector("#detail-heading").textContent;
      const massTitle = document.querySelector("#figure-title").textContent;
      estimate.value = "mean_u";
      estimate.dispatchEvent(new Event("change"));
      return [mass, document.querySelector("#detail-heading").textContent,
        massTitle, document.querySelector("#figure-title").textContent];
    })()`);
    assert.match(metrics[0], /Log interval mass/);
    assert.match(metrics[1], /Normalized mean/);
    assert.match(metrics[2], /^SciPy estimated log interval mass within 10⁻⁸ of the reference in \d+ of 81 windows\.$/);
    assert.match(metrics[3], /^SciPy estimated normalized mean within 10⁻⁸ of the reference in \d+ of 81 windows\.$/);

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
        document.querySelector("#estimate").value,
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
    assert.match(calculator.originalVariance, /10/);
    assert.match(calculator.widthError, /log-density drop/i);
    assert.match(calculator.error, /endpoints|width/i);
    assert.equal(calculator.finalError, "");
    assert.match(calculator.logMass, /[−-]\d/);
    assert.match(calculator.variance, /10/);
    assert.match(calculator.modeStatus, /calculate moments/i);
    assert.equal(calculator.finalStatus, "");
    const mobile = [];
    for (const width of [390, 400]) {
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
          readableTicks: ticks.every((tick, i) =>
            tick.height >= 11 && (!i || ticks[i - 1].right < tick.left)),
        });
      })))`));
    }
    assert.deepEqual({
      modeCleared: calculator.modeCleared,
      inputsCleared: calculator.inputsCleared,
      mobile,
    }, {
      modeCleared: true,
      inputsCleared: [true, true, true],
      mobile: [390, 400].map(width => ({
        width, pageOverflow: false, chartOverflow: false, cells: 81,
        tickCount: 11, readableTicks: true,
      })),
    });
    await evaluate('document.querySelector(".tile[aria-pressed=true]").focus()');
    await call("Input.dispatchKeyEvent", { type: "keyDown", key: "ArrowRight", code: "ArrowRight", windowsVirtualKeyCode: 39 });
    await call("Input.dispatchKeyEvent", { type: "keyUp", key: "ArrowRight", code: "ArrowRight", windowsVirtualKeyCode: 39 });
    assert.equal(await evaluate('document.activeElement.dataset.case'), "8:0.01");

    const precision = await evaluate(`(() => {
      const choose = (id, value) => {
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
      methods: ["Gaussian Window", "Adaptive quadrature", "SciPy"],
    }, `Precision and core-only regression: ${JSON.stringify({ precision, coreOnly })}`);
    console.log("Chrome demo check passed (controls, calculator, precision, core-only data, mobile).");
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
