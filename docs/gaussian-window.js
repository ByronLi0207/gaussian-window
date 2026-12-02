/* Scalar browser implementation of the package's positive quadrature rule. */
(() => {
  "use strict";

  const { rules, logFactorial, logSqrt2Pi, maxOrder } = globalThis.GaussianWindowRuleData;
  const MIN_NORMAL = 2 ** -1022;
  const ROUNDING_ZONE = 8 * Number.EPSILON;
  const BOUNDARY_MESSAGE = "Each window must have a log-density drop no greater than 1";
  const bits = new DataView(new ArrayBuffer(8));

  function logAddExp(a, b) {
    const hi = Math.max(a, b);
    return hi + Math.log1p(Math.exp(Math.min(a, b) - hi));
  }

  function binaryParts(number) {
    bits.setFloat64(0, number);
    const representation = bits.getBigUint64(0);
    const field = Number((representation >> 52n) & 0x7ffn);
    const fraction = representation & 0xfffffffffffffn;
    const magnitude = field === 0 ? fraction : (1n << 52n) | fraction;
    const significand = (representation >> 63n) === 0n ? magnitude : -magnitude;
    return [significand, field === 0 ? -1074 : field - 1023 - 52];
  }

  // Called only near d = 1. Preserve the exact value of the user's binary64
  // inputs so a rounded upper endpoint cannot change support classification.
  function exactBoundaryDrop(a, second, fromWidth) {
    const [aSignificand, aExponent] = binaryParts(a);
    const [secondSignificand, secondExponent] = binaryParts(second);
    const common = Math.min(aExponent, secondExponent, 0);
    const lower = aSignificand << BigInt(aExponent - common);
    const scaledSecond = secondSignificand << BigInt(secondExponent - common);
    const upper = fromWidth ? lower + scaledSecond : scaledSecond;
    const mode = lower >= 0n ? lower : upper <= 0n ? upper : 0n;
    const lowerSquare = lower * lower;
    const upperSquare = upper * upper;
    const greatestSquare = lowerSquare > upperSquare ? lowerSquare : upperSquare;
    const numerator = greatestSquare - mode * mode;
    const exponent = 2 * common - 1;
    if (numerator > (1n << BigInt(-exponent))) throw new RangeError(BOUNDARY_MESSAGE);

    const lost = Math.max(0, numerator.toString(2).length - 53);
    let significand = numerator >> BigInt(lost);
    if (lost > 0) {
      const remainder = numerator - (significand << BigInt(lost));
      const half = 1n << BigInt(lost - 1);
      if (remainder > half || (remainder === half && significand % 2n !== 0n)) significand++;
    }
    return Number(significand) * 2 ** (exponent + lost);
  }

  function logRelativeBound(drop, logDrop, order) {
    const power = order - 1;
    const logDelta = Math.LN2 + drop + power * (logDrop - Math.LN2) - logFactorial[order];
    return logDelta + logAddExp(Math.LN2, logDelta);
  }

  function selectedOrder(drop, logDrop, rtol, fixedOrder) {
    if (typeof rtol !== "number" || !(rtol > 0 && rtol <= 1)) {
      throw new RangeError("rtol must be a real scalar in (0, 1]");
    }
    if (fixedOrder !== null) {
      if (!Number.isInteger(fixedOrder) || fixedOrder < 2 || fixedOrder > maxOrder) {
        throw new RangeError(`order must be an integer from 2 to ${maxOrder}`);
      }
      return fixedOrder;
    }
    const target = Math.log(rtol);
    for (let order = 2; order <= maxOrder; order++) {
      if (logRelativeBound(drop, logDrop, order) <= target) return order;
    }
    throw new RangeError(`rtol cannot be reached with at most ${maxOrder} nodes`);
  }

  function sum(values) {
    let total = 0;
    let correction = 0;
    for (const value of values) {
      const increment = value - correction;
      const next = total + increment;
      correction = (next - total) - increment;
      total = next;
    }
    return total;
  }

  function crossingMean(twiceMidpoint, width, nodes, weight, normalizer) {
    // At m ± d the weighted pair mean is m - d*tanh(m*d). Exposing m
    // retains small asymmetries that would vanish in a + width*meanU.
    const terms = nodes.map((u, i) => {
      const distance = width * (u - 0.5);
      const tilt = (0.5 * twiceMidpoint) * distance;
      const tanhc = tilt === 0 ? 1 : Math.tanh(tilt) / tilt;
      return weight[i] * (1 - distance * distance * tanhc);
    });
    return twiceMidpoint * (0.5 * (sum(terms) / normalizer));
  }

  function evaluate(a, second, fromWidth, { rtol = 1e-12, order = null } = {}) {
    const finite = Number.isFinite(a) && Number.isFinite(second);
    if (fromWidth && !(finite && second > 0)) {
      throw new RangeError("Require a finite anchor and a finite positive width");
    }
    if (!fromWidth && !(finite && a < second)) {
      throw new RangeError("Require finite endpoints with a < b");
    }
    const b = fromWidth ? a + second : second;
    const width = fromWidth ? second : b - a;
    const leftTail = b <= 0;
    const crossesMode = a < 0 && b > 0;
    const mode = a >= 0 ? a : Math.min(b, 0);
    const radius = Math.max(Math.abs(a), Math.abs(b));
    const linear = width * Math.abs(mode);
    const quadratic = width * (0.5 * width);
    let drop = crossesMode ? radius * (0.5 * radius) : linear + quadratic;
    if (drop > 1 + ROUNDING_ZONE) throw new RangeError(BOUNDARY_MESSAGE);
    if (Math.abs(drop - 1) <= ROUNDING_ZONE) drop = exactBoundaryDrop(a, second, fromWidth);

    const logWidth = Math.log(width);
    let logDrop = Math.log(drop);
    if (drop < MIN_NORMAL) {
      logDrop = crossesMode
        ? 2 * Math.log(radius) - Math.LN2
        : logWidth + logAddExp(Math.log(Math.abs(mode)), logWidth - Math.LN2);
    }
    const chosen = selectedOrder(drop, logDrop, rtol, order);
    const [nodes, weights] = rules[chosen];
    const weight = nodes.map((u, i) => {
      let exponent;
      if (crossesMode) {
        const x = (1 - u) * a + u * b;
        exponent = (0.5 * x) * x;
      } else {
        const t = leftTail ? 1 - u : u;
        exponent = t * (linear + t * quadratic);
      }
      return weights[i] * Math.exp(-exponent);
    });
    const normalizer = sum(weight);
    const symmetric = fromWidth ? width === -2 * a : a === -b;
    const meanU = symmetric ? 0.5 : sum(nodes.map((u, i) => weight[i] * u)) / normalizer;
    let mean = symmetric ? 0 : a + width * meanU;
    if (crossesMode && !symmetric) {
      const twiceMidpoint = fromWidth ? width + 2 * a : a + b;
      mean = crossingMean(twiceMidpoint, width, nodes, weight, normalizer);
    }
    const varianceU = sum(nodes.map((u, i) => {
      const centered = u - meanU;
      return weight[i] * (centered * centered);
    })) / normalizer;
    const logVariance = 2 * logWidth + Math.log(varianceU);
    const logRelBound = logRelativeBound(drop, logDrop, chosen);
    const logAbsBound = logVariance + logRelBound;
    const anchoredLeft = fromWidth && leftTail;
    const massAnchor = anchoredLeft ? a : mode;
    // Restore the unrounded upper mode's density via its drop from the anchor.
    const logMassOffset = logWidth + Math.log(normalizer) - logSqrt2Pi + (anchoredLeft ? drop : 0);
    return {
      width,
      mean,
      mean_u: meanU,
      variance: width * (width * varianceU),
      variance_u: varianceU,
      log_variance: logVariance,
      log_mass: -(0.5 * massAnchor) * massAnchor + logMassOffset,
      order: chosen,
      log_density_drop: drop,
      variance_quadrature_rel_bound: Math.exp(logRelBound),
      variance_quadrature_abs_bound: Math.exp(logAbsBound),
      log_variance_quadrature_rel_bound: logRelBound,
      log_variance_quadrature_abs_bound: logAbsBound,
    };
  }

  globalThis.GaussianWindow = Object.freeze({
    windowMoments: (a, b, options) => evaluate(a, b, false, options),
    windowMomentsFromWidth: (a, width, options) => evaluate(a, width, true, options),
  });
})();
