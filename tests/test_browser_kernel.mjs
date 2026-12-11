import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import "../docs/quadrature-rules.js";
import "../docs/gaussian-window.js";

const { windowMoments, windowMomentsFromWidth } = globalThis.GaussianWindow;
const referenceMean = 7.870092413622207e-17;

function closeRelative(actual, expected) {
  assert.ok(Math.abs(actual / expected - 1) < 2e-14, `${actual} differs from ${expected}`);
}

test("crossing mean preserves one-ulp asymmetry and reflection", () => {
  const upper = 1 + Number.EPSILON;
  closeRelative(windowMoments(-1, upper).mean, referenceMean);
  closeRelative(windowMoments(-upper, 1).mean, -referenceMean);
});

test("anchored crossing mean preserves the unrounded midpoint", () => {
  const anchor = -(1 - Number.EPSILON / 2);
  assert.equal(anchor + 2, 1);
  closeRelative(windowMomentsFromWidth(anchor, 2).mean, referenceMean);
});

test("adaptive selection checks the exact bound around adjacent tolerances", () => {
  const justBelow = 3.3502436023258006e-12;
  const justAbove = 3.350243602325801e-12;
  assert.equal(windowMoments(0, 0.5, { rtol: justBelow }).order, 9);
  assert.equal(windowMoments(0, 0.5, { rtol: justAbove }).order, 8);
  assert.equal(windowMomentsFromWidth(0, 0.5, { rtol: justBelow }).order, 9);
});

test("adaptive selection resolves a bound slightly above the least subnormal tolerance", () => {
  const upper = 2 ** -537;
  assert.equal(windowMoments(0, upper, { rtol: Number.MIN_VALUE }).order, 3);
  assert.equal(windowMoments(0, upper, { rtol: 2 * Number.MIN_VALUE }).order, 2);
});

test("least subnormal width preserves reflected original-scale means", () => {
  const h = Number.MIN_VALUE;
  assert.equal(windowMoments(0, h).mean, 0);
  assert.equal(windowMoments(-h, 0).mean, -0);
  assert.equal(windowMoments(h, 2 * h).mean, h);
  assert.equal(windowMoments(-2 * h, -h).mean, -h);
  assert.equal(windowMomentsFromWidth(-h, h).mean, -0);
  assert.equal(windowMomentsFromWidth(-2 * h, h).mean, -h);
  assert.equal(windowMoments(-0, h).mean, 0);
  assert.equal(windowMomentsFromWidth(-0, h).mean, 0);
});

test("reported bound respects a tolerance verified in exact arithmetic", () => {
  const rtol = 0.008872314962568708;
  const result = windowMoments(0, 0.5, { rtol });
  assert.equal(result.order, 3);
  assert.ok(result.variance_quadrature_rel_bound <= rtol);
  assert.ok(result.log_variance_quadrature_rel_bound <= Math.log(rtol));
});

test("tiny means round on the mode side of the exact midpoint", () => {
  const h = Number.MIN_VALUE;
  for (const [a, b, expected] of [[0.01, 0.010000000000000002, 0.01], [0, 3*h, h], [-h, 4*h, h]]) {
    assert.equal(windowMoments(a, b).mean, expected);
    assert.equal(windowMoments(-b, -a).mean, -expected);
    assert.equal(windowMomentsFromWidth(a, b-a).mean, expected);
    assert.equal(windowMomentsFromWidth(-b, b-a).mean, -expected);
  }
});

test("width input preserves a mean shift even if upper endpoints round equally", () => {
  const a = 0.01;
  const b = 0.010000000000000002;
  const gap = b - a;
  const smaller = gap - gap * Number.EPSILON / 2;
  const larger = gap + gap * Number.EPSILON;
  assert.equal(a + smaller, a + larger);
  assert.equal(windowMomentsFromWidth(a, smaller).mean, a);
  assert.equal(windowMomentsFromWidth(a, larger).mean, b);
});

test("natural variance rounds across the least subnormal threshold", () => {
  const anchor = 1.150618488497806e+161;
  const width = 5.499071005120713e-162;
  const previousWidth = 5.499071005120712e-162;
  assert.equal(windowMomentsFromWidth(anchor, previousWidth).variance, 0);
  assert.equal(windowMomentsFromWidth(anchor, width).variance, Number.MIN_VALUE);
});

test("the browser directs users who enter wide windows to the CSV command", () => {
  assert.throws(() => windowMoments(-4, 4), /log-density drop/);
  const page = readFileSync(new URL("../docs/index.html", import.meta.url), "utf8");
  const besideError = page.match(/id="calc-error"[^>]*><\/p>\s*<p id="calc-range-help"[^>]*>([\s\S]*?)<\/p>/);
  assert.ok(besideError, "Expected range guidance next to the calculator error");
  assert.match(besideError[1], /#score-inspection-limits-from-a-csv/);
  assert.match(besideError[1], /gaussian-window input\.csv &gt; scored\.csv/);
});

test("the browser calculator links to the CSV quality report before the form", () => {
  const page = readFileSync(new URL("../docs/index.html", import.meta.url), "utf8");
  const introduction = page.match(/id="calculator"[^>]*>([\s\S]*?)<form/);
  assert.ok(introduction, "Expected an introduction before the calculator form");
  assert.match(
    introduction[1],
    /<a href="[^"]+#score-inspection-limits-from-a-csv">CSV quality report<\/a>/,
  );
});
