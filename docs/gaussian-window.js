/* Scalar browser implementation of the package's positive quadrature rule. */
(() => {
  "use strict";

  const { rules, logFactorial, logSqrt2Pi, maxOrder } = globalThis.GaussianWindowRuleData;
  const MIN_NORMAL = 2 ** -1022;
  const ROUNDING_ZONE = 8 * Number.EPSILON;
  const ORDER_ROUNDING_ZONE = 128 * Number.EPSILON;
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

  function exactDensityDrop(a, second, fromWidth) {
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
    if (numerator === 0n) return [0n, 0];
    const trailing = (numerator & -numerator).toString(2).length - 1;
    const shift = Math.min(-exponent, trailing);
    return [numerator >> BigInt(shift), exponent + shift];
  }

  function roundDyadic(value, exponent, tiesTowardZero = false) {
    const numerator = value < 0n ? -value : value;
    const lost = Math.max(0, numerator.toString(2).length - 53, -1074 - exponent);
    let significand = numerator >> BigInt(lost);
    if (lost > 0) {
      const remainder = numerator - (significand << BigInt(lost));
      const half = 1n << BigInt(lost - 1);
      if (remainder > half
          || (remainder === half && !tiesTowardZero && significand % 2n !== 0n)) significand++;
    }
    const rounded = Number(significand) * 2 ** (exponent + lost);
    return value < 0n ? -rounded : rounded;
  }

  // Near d = 1 a rounded upper endpoint cannot determine support.
  function exactBoundaryDrop(a, second, fromWidth) {
    const [numerator, exponent] = exactDensityDrop(a, second, fromWidth);
    if (numerator > (1n << BigInt(-exponent))) throw new RangeError(BOUNDARY_MESSAGE);
    return roundDyadic(numerator, exponent);
  }

  function logRelativeBound(drop, logDrop, order) {
    const power = order - 1;
    const logDelta = Math.LN2 + drop + power * (logDrop - Math.LN2) - logFactorial[order];
    return logDelta + logAddExp(Math.LN2, logDelta);
  }

  function exactBoundFits(numerator, exponent, order, rtol) {
    if (numerator === 0n) return true;
    const denominator = 1n << BigInt(-exponent);
    const pow = BigInt(order - 1);
    let factorial = 1n;
    for (let i = 2n; i <= pow; i++) factorial *= i;
    const baseNum = 2n * numerator ** pow;
    const baseDen = (2n * denominator) ** pow * factorial;
    const [targetNum, targetExponent] = binaryParts(rtol);
    const targetDen = 1n << BigInt(-targetExponent);
    function fits(expNum, expDen) {
      const num = baseNum * expNum;
      const den = baseDen * expDen;
      return num * (2n * den + num) * targetDen <= targetNum * den * den;
    }
    let partialNum = 1n;
    let partialDen = 1n;
    let termPower = 1n;
    for (let i = 1n; i <= 128n; i++) {
      if (!fits(partialNum, partialDen)) return false;
      termPower *= numerator;
      // The first omitted term bounds the tail by a geometric series.
      const tailFactor = i * ((i + 1n) * denominator - numerator);
      if (fits(partialNum * tailFactor + termPower * (i + 1n), partialDen * tailFactor)) {
        return true;
      }
      const nextFactor = i * denominator;
      partialNum = partialNum * nextFactor + termPower;
      partialDen *= nextFactor;
    }
    return false;
  }

  function selectedOrder(drop, logDrop, rtol, fixedOrder, a, second, fromWidth) {
    if (typeof rtol !== "number" || !(rtol > 0 && rtol <= 1)) {
      throw new RangeError("rtol must be a real scalar in (0, 1]");
    }
    if (fixedOrder !== null) {
      if (!Number.isInteger(fixedOrder) || fixedOrder < 2 || fixedOrder > maxOrder) {
        throw new RangeError(`order must be an integer from 2 to ${maxOrder}`);
      }
      return [fixedOrder, false];
    }
    const target = Math.log(rtol);
    let exactDrop;
    for (let order = 2; order <= maxOrder; order++) {
      const estimate = logRelativeBound(drop, logDrop, order);
      const guard = ORDER_ROUNDING_ZONE * (1 + Math.abs(estimate) + Math.abs(target));
      if (estimate < target - guard) return [order, false];
      if (estimate <= target + guard) {
        exactDrop ??= exactDensityDrop(a, second, fromWidth);
        if (exactBoundFits(...exactDrop, order, rtol)) return [order, true];
      }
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

  function restoreMidpointMean(a, second, displacementU, fromWidth) {
    const [aSignificand, aExponent] = binaryParts(a);
    const [secondSignificand, secondExponent] = binaryParts(second);
    const common = Math.min(aExponent, secondExponent);
    const lower = aSignificand << BigInt(aExponent - common);
    const input = secondSignificand << BigInt(secondExponent - common);
    const span = fromWidth ? input : input - lower;
    const twiceMidpoint = 2n * lower + span;
    const midpointExponent = common - 1;
    if (displacementU === 0) return roundDyadic(twiceMidpoint, midpointExponent, true);

    const [shiftSignificand, shiftExponent] = binaryParts(displacementU);
    const displacementExponent = common + shiftExponent;
    const exponent = Math.min(midpointExponent, displacementExponent);
    const midpoint = twiceMidpoint << BigInt(midpointExponent - exponent);
    const displacement = (span * shiftSignificand) << BigInt(displacementExponent - exponent);
    return roundDyadic(midpoint < 0n ? midpoint + displacement : midpoint - displacement, exponent);
  }

  function refineSubnormalVariance(anchor, width) {
    // At these widths the quadratic term is beneath the fixed-point
    // resolution. Integrate the remaining linear tilt on the unit interval.
    const scale = 1n << 160n;
    const [aSignificand, aExponent] = binaryParts(anchor);
    const [hSignificand, hExponent] = binaryParts(width);
    const tiltExponent = aExponent + hExponent + 160;
    const product = aSignificand * hSignificand;
    const tilt = tiltExponent >= 0
      ? product << BigInt(tiltExponent)
      : product / (1n << BigInt(-tiltExponent));
    let term = scale;
    let mass = 0n;
    let first = 0n;
    let second = 0n;
    for (let j = 0n; j < 64n && term !== 0n; j++) {
      mass += term / (j + 1n);
      first += term / (j + 2n);
      second += term / (j + 3n);
      term = -tilt * term / (scale * (j + 1n));
    }
    let numerator = (mass * second - first * first) * hSignificand * hSignificand;
    let denominator = mass * mass;
    const exponent = 2 * hExponent + 1074;
    if (exponent >= 0) numerator <<= BigInt(exponent);
    else denominator <<= BigInt(-exponent);
    let units = numerator / denominator;
    const twiceRemainder = 2n * (numerator % denominator);
    if (twiceRemainder > denominator
        || (twiceRemainder === denominator && units % 2n !== 0n)) units++;
    return Number(units) * Number.MIN_VALUE;
  }

  function naturalVariance(anchor, width, local) {
    const variance = width * (width * local);
    if (variance <= MIN_NORMAL && width < 2 ** -500) {
      const scaledWidth = width * 2 ** 537;
      const units = scaledWidth * (scaledWidth * local);
      const guard = 64 * Number.EPSILON * Math.max(1, units);
      if (Math.abs(units - Math.floor(units) - 0.5) <= guard) {
        return refineSubnormalVariance(anchor, width);
      }
    }
    return variance;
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
    const [chosen, verifiedTolerance] = selectedOrder(drop, logDrop, rtol, order, a, second, fromWidth);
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
    const narrow = !symmetric && width >= 0.25 * Number.EPSILON * Math.abs(a)
      && (width <= ROUNDING_ZONE * radius || drop <= ROUNDING_ZONE);
    if (narrow) {
      const twiceMidpoint = fromWidth ? width + 2 * a : a + b;
      const slope = crossesMode ? (0.5 * Math.abs(twiceMidpoint)) * width : drop;
      const shift = sum(nodes.map((u, i) => {
        const offset = u - 0.5;
        return weight[i] * (offset * Math.tanh(slope * offset));
      }));
      mean = restoreMidpointMean(a, second, shift / normalizer, fromWidth);
    }
    const varianceU = sum(nodes.map((u, i) => {
      const centered = u - meanU;
      return weight[i] * (centered * centered);
    })) / normalizer;
    const logVariance = 2 * logWidth + Math.log(varianceU);
    const formulaLogBound = logRelativeBound(drop, logDrop, chosen);
    const logRelBound = verifiedTolerance ? Math.min(formulaLogBound, Math.log(rtol)) : formulaLogBound;
    const relBound = Math.exp(logRelBound);
    const logAbsBound = logVariance + logRelBound;
    const anchoredLeft = fromWidth && leftTail;
    const massAnchor = anchoredLeft ? a : mode;
    // Restore the unrounded upper mode's density via its drop from the anchor.
    const logMassOffset = logWidth + Math.log(normalizer) - logSqrt2Pi + (anchoredLeft ? drop : 0);
    return {
      width,
      mean,
      mean_u: meanU,
      variance: naturalVariance(a, width, varianceU),
      variance_u: varianceU,
      log_variance: logVariance,
      log_mass: -(0.5 * massAnchor) * massAnchor + logMassOffset,
      order: chosen,
      log_density_drop: drop,
      variance_quadrature_rel_bound: verifiedTolerance ? Math.min(relBound, rtol) : relBound,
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
