import assert from "node:assert/strict";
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
