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
      detail: document.querySelector("#case-values").textContent,
      badLinks: [...document.querySelectorAll("a[href^='#']")].filter(a => !a.hash || !document.querySelector(a.hash)).length,
      horizontalOverflow: document.documentElement.scrollWidth > innerWidth,
      resources: performance.getEntriesByType("resource").map(resource => resource.name)
    })`);
    assert.match(initial.title, /Gaussian Window: moments of narrow normal intervals/);
    assert.equal(initial.cells, 81);
    assert.equal(initial.selected, "40:0.000001");
    assert.equal(initial.headline, "60 of 81");
    assert.match(initial.detail, /Variance ceiling/);
    assert.equal(initial.badLinks, 0);
    assert.equal(initial.horizontalOverflow, false);
    assert(initial.resources.every(url => url.startsWith("file:")), "The local demo requested no remote assets.");
    const metrics = await evaluate(`(() => {
      const estimate = document.querySelector("#estimate");
      estimate.value = "log_mass";
      estimate.dispatchEvent(new Event("change"));
      const mass = document.querySelector("#detail-heading").textContent;
      estimate.value = "mean_u";
      estimate.dispatchEvent(new Event("change"));
      return [mass, document.querySelector("#detail-heading").textContent];
    })()`);
    assert.match(metrics[0], /Log interval mass/);
    assert.match(metrics[1], /Normalized mean/);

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
      ];
    })()`);
    assert.equal(sloped[0], "8:0.1");
    assert.equal(sloped[1], sloped[4] ? "scipy" : "r");
    assert.equal(sloped[2], "variance");
    assert.match(sloped[3], /\[8, 8\.1\]/);

    const calculator = await evaluate(`(() => {
      const a = document.querySelector("#calc-a");
      const second = document.querySelector("#calc-second");
      a.value = "40";
      second.value = "40";
      document.querySelector("#calculator-form").requestSubmit();
      const error = document.querySelector("#calc-error").textContent;
      document.querySelector("#calc-mode").value = "width";
      document.querySelector("#calc-mode").dispatchEvent(new Event("change"));
      second.value = "1e-20";
      document.querySelector("#calculator-form").requestSubmit();
      return {
        error, finalError: document.querySelector("#calc-error").textContent,
        logMass: document.querySelector("#calc-log_mass").textContent,
        variance: document.querySelector("#calc-variance").textContent,
      };
    })()`);
    assert.match(calculator.error, /endpoints|width/i);
    assert.equal(calculator.finalError, "");
    assert.match(calculator.logMass, /[−-]\d/);
    assert.match(calculator.variance, /10/);
    await call("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
    assert.equal(await evaluate("document.documentElement.scrollWidth > innerWidth"), false);
    console.log("Chrome demo check passed (local file, 81 cells, selects, width slider, arrow keys, sloped case, calculator, mobile).");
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
