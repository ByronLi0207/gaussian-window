const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { test } = require("node:test");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright-core");

test("default calculator results match the guide and show the mean below the midpoint", async () => {
  const docs = new URL("../docs/", pathToFileURL(__filename));
  const guide = readFileSync(new URL("details.md", docs), "utf8").split("\n");
  const browser = await chromium.launch({ channel: "chrome" });
  try {
    const page = await browser.newPage();
    await page.goto(new URL("index.html", docs).href);
    const rows = await page.locator("#calculator-output tbody tr").evaluateAll(elements =>
      elements.map(row => [row.cells[0].textContent, row.cells[1].textContent]),
    );
    const displayed = Object.fromEntries(rows.map(([label, value]) => [
      label, Number(value.replaceAll("−", "-").replace(/\s*×\s*10/, "e")),
    ]));
    const midpoint = (40 + 40.000001) / 2;
    assert.ok(displayed["Conditional mean"] < midpoint, `Expected the displayed mean to be below ${midpoint}`);

    for (const label of ["Log interval mass", "Conditional mean", "Conditional variance"]) {
      const entry = guide.find(line => line.startsWith(`| ${label} | \``));
      assert.ok(entry, `Expected the calculator example to document ${label}`);
      const documented = Number(entry.split("`")[1]);
      assert.ok(Math.abs(displayed[label] / documented - 1) < 5e-15,
        `${label} displays ${displayed[label]} but the guide gives ${documented}`);
    }
  } finally {
    await browser.close();
  }
});
