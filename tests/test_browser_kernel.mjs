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
