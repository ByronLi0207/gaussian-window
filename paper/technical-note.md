# Moments of a narrow Gaussian window

Gaussian Window computes the mass and conditional moments of a standard normal in a finite interval. The numerical method combines established positive quadrature and exponential scaling with a per-window error bound for the variance. Its operating domain is the set of windows whose log density drops by at most one from its maximum to its minimum. That domain includes intervals many standard deviations into either tail when the width is small enough.

## Local integration

Let the window be $[a,b]$, let $h=b-a>0$, and let $m$ be the point in the window closest to zero. Write $x=a+hu$ with $u\in[0,1]$ and set

$$
D(u)=\tfrac12\big[(a+hu)^2-m^2\big],\qquad M=\max_{0\le u\le1}D(u).
$$

The convexity of the squared position gives $M=\max\{D(0),D(1)\}$. Let $I(p)=\int_0^1 p(u)\exp(-D(u))\,du$. The exact outputs satisfy

$$
\begin{aligned}
\log P(a\le Z\le b) &= -m^2/2-\tfrac12\log(2\pi)+\log h+\log I(1),\\
E(U\mid a\le Z\le b) &= I(u)/I(1),\\
E(Z\mid a\le Z\le b) &= a+hE(U\mid a\le Z\le b),\\
\operatorname{Var}(Z\mid a\le Z\le b) &= h^2\min_{0\le c\le 1}I((u-c)^2)/I(1).
\end{aligned}
$$

The minimum identity follows by expanding the squared deviation around the mean. In the discrete quadrature distribution, the analogous minimum is attained at the positively weighted mean of the nodes. The implementation evaluates the centered squares directly. The normalization uses a density between $e^{-M}$ and one. On a one-sided window, writing $d\in[0,1]$ for the fractional distance from $m$ gives $D=d(h|m|+d h^2/2)$. This computes the tilt without subtracting nearly equal squared coordinates. Log mass and log variance are assembled without first calculating the original-scale probability or variance.

### Mean on windows that cross zero

The algebraic transformation $a+hE(U)$ can discard the conditional mean when the window is nearly symmetric. Let $s$ be the midpoint and consider any pair of Gauss–Legendre nodes at $s-d$ and $s+d$ on the original scale. The density ratio of the upper node to the lower node is $\exp(-2sd)$. The conditional mean within that pair is therefore

$$
\frac{(s-d)e^{sd}+(s+d)e^{-sd}}{e^{sd}+e^{-sd}}
 = s-d\tanh(sd)
 = s\left(1-d^2\frac{\tanh(sd)}{sd}\right).
$$

The ratio in parentheses uses the continuous extension $\tanh(t)/t=1$ at $t=0$. Accumulating the pair coefficients with their normalizer weights and applying the common midpoint at the end retains even small midpoint asymmetries. The endpoint interface forms $2s$ from $a+b$. The explicit-width interface forms it from $2a+h$. For the window starting at $-1$ and ending at the next binary64 value above $1$, the high-precision and package means both round to $7.87\times10^{-17}$ at three significant digits. [Matched-input mean diagnostics](../validation/accuracy.csv)

The weighted coefficient is bounded away from zero on the supported crossing domain. There $|s|\le\sqrt{2}/2$ and $h\le 2\sqrt{2}$. The pair mass is proportional to $e^{-d^2/2}\cosh(sd)$, which decreases in $|d|$ since its log derivative for $d>0$ is $-d+s\tanh(sd)\le -(1-s^2)d$. This reweighting can only reduce the base quadrature average of $d^2$, which is $h^2/12$ by polynomial exactness. Together with $0<\tanh(sd)/(sd)\le 1$, the averaged coefficient is at least $1-h^2/12\ge 1/3$ in exact arithmetic.

## Variance error bound in exact arithmetic

Let $Q(p)$ be the $n$-node Gauss–Legendre approximation to $I(p)$ on $[0,1]$, with $n\ge2$. The rule has positive weights and integrates polynomials through degree $2n-1$ exactly. Taylor-expand $e^{-D}$ as a function of $D$ about $M/2$ through degree $n-2$. The uniform remainder is bounded by $\epsilon=(M/2)^{n-1}/(n-1)!$ because $|\exp(-D)|\le1$ on this range, including at every derivative order. Since $D$ is quadratic in $u$, multiplying the Taylor approximation by a polynomial of degree at most two leaves the degree at most $2n-2$.

For a nonnegative polynomial $p$ of degree at most two, positivity and exactness give

$$
|I(p)-Q(p)|\le 2\epsilon\int_0^1 p(u)\,du,
\qquad \min\{I(p),Q(p)\}\ge e^{-M}\int_0^1 p(u)\,du.
$$

For each nonzero such polynomial, both ratios $I(p)/Q(p)$ and $Q(p)/I(p)$ are at most $1+\delta$, where $\delta=2e^M\epsilon$. Apply the same bound to the normalizer $p=1$. For every $c\in[0,1]$, the normalized expectations of $(u-c)^2$ therefore agree within a multiplicative factor $(1+\delta)^2$ in both directions. Taking the minimum of each expectation over $c$ preserves these two order inequalities. The factor $h^2$ preserves them on the original scale. If $V$ is the exact variance and $V_Q$ is the exact quadrature variance, the result is

$$
\frac{|V-V_Q|}{\min(V,V_Q)} \le B_n(M)=\delta(2+\delta),\qquad
|V-V_Q|\le V_Q B_n(M).
$$

Both denominators are positive for a nondegenerate window. The bound increases with $M$ and decreases with $n$ on the supported domain because $\delta_{n+1}/\delta_n=M/(2n)$. This lets one scan from the smallest admissible order and choose a common order using the largest drop in a batch. Near a tolerance boundary, the implementation computes the density drop from the exact represented inputs and encloses its exponential with the positive Taylor series and a geometric upper bound on the tail. The public result exposes the relative and absolute bounds, with natural logarithms for values too small for ordinary representation. The returned numbers evaluate these exact-arithmetic formulas in binary64. They do not bound rounding in the inputs, nodes, elementary functions, or accumulation. The [bound study](../validation/bound_study.csv) separates resolved quadrature error from the binary64 discrepancies by evaluating the quadrature rule itself in high precision.

### Sharper bound using normalizer exactness

For the normalizer $p=1$, the Taylor polynomial through degree $n-1$ in $D$ still lies within Gauss–Legendre exactness. Its two-way ratio factor is $1+\delta_0$, with $\delta_0=\delta M/(2n)$. The factor for each centered square remains $1+\delta$. Combining the two factors and minimizing as above gives

$$
\frac{|V-V_Q|}{\min(V,V_Q)}
\le (1+\delta)(1+\delta_0)-1
= \delta+\delta_0+\delta\delta_0.
$$

The validation table records this sharper bound alongside the public bound used for order selection. It compares the fixed rule with a 250-digit local adaptive integral and cross-checks that integral against the closed form at the same precision. It verifies that the two references agree far below each reported rule error. In the headline narrow window, this resolves the ten-node error near $1.63\times10^{-106}$. This is an exact-arithmetic quadrature comparison. The binary64 arithmetic error has a distinct scale. [Bound study](../validation/bound_study.csv)

The same study measures a floating-point error budget by evaluating the stored binary64 nodes and weights at 250 digits. The difference from the high-precision rule isolates encoding the rule. The remaining difference to the binary64 calculation includes computing density, normalizing, and accumulating the centered moments. The table scales all three absolute components by the reference variance, so they add to an observed upper bound on the total for each fixture. [Error components](../validation/bound_study.csv)

![Relative variance error and its quadrature bound by quadrature order](../validation/bound_study.png)

<sub>Figure 1. Exact-arithmetic bound, high-precision quadrature error, and total binary64 discrepancy for the near-limit quadratic window.</sub>

## Inputs and numerical comparisons

The endpoint API converts $a$ and $b$ to binary64 and takes those two represented endpoints as its input definition. The width API uses the real sum $a+h$ of the two independently represented inputs as the conceptual upper endpoint. It can retain an interval whose upper endpoint would round back to the anchor. The [input comparison](../validation/input_definitions.csv) measures the difference between exact decimal endpoints and their binary64 versions. The [accuracy table](../validation/accuracy.csv) compares methods at matched binary inputs. Absolute log-mass error, absolute local-mean error, and relative variance error describe different scales and are reported separately.

An unrepresentable original-scale variance can round to zero even though the log variance and local variance remain useful. Near a subnormal halfway point, a higher-precision local tilt calculation refines the rounding of the original-scale variance. On that width scale the omitted quadratic exponent lies below the refinement's working precision. The local moments remain the quadrature outputs. A conditional mean can round to an endpoint. At extremely large anchors, even the logarithm of the mass can exceed the finite binary64 range in magnitude and the result is negative infinity. The operating domain is enforced for every interval in a broadcast call.

### Log probability ratios under a shared anchor

With positive width $h$, the mass written at lower anchor $a$ is $\phi(a)hJ_a(h)$, where $J_a(h)=\int_0^1\exp(-ahu-h^2u^2/2)\,du$. The log ratio for two widths therefore uses $\log(h_1/h_0)+\log(J_a(h_1)/J_a(h_0))$. The implementation factors the exponent difference as $-(h_1-h_0)[au+(h_1+h_0)u^2/2]$, and obtains the change relative to the denominator integral with `expm1` and `log1p`. This avoids subtracting absolute log masses and preserves nearby width differences. [Ratio experiment](../validation/mass_ratio.csv)

## Likelihood curvature for selected and rounded observations

For $X\sim N(\mu,\sigma^2)$, write $v=\operatorname{Var}(X\mid A\le X\le B)$ in the original units. If an exact observation is sampled conditional on falling in a fixed window, the location curvature of the log likelihood is $-v/\sigma^4$ per observation. If the only observation is the event that $X$ fell in a rounding bin, the log likelihood is the log mass and its curvature is $v/\sigma^4-1/\sigma^2$. To see both identities, the derivative of the bin log mass is $(E[X\mid A\le X\le B]-\mu)/\sigma^2$ and the derivative of the conditional mean is $v/\sigma^2$. Subtract the bin log mass from the raw normal log likelihood to obtain the exact-observation curvature. The [inference analysis](../validation/README.md#statistical-consequences) evaluates the two mechanisms separately.

For a rounded observation retained in a contiguous selection band $S$, let $p_j(\mu)$ be the mass of rounding bin $j$ and $p_S(\mu)$ the mass of the selection band. For counts $n_j$ and $N=\sum_jn_j$, the conditional likelihood is $\sum_j n_j\log p_j(\mu)-N\log p_S(\mu)$. Its score is the difference between the count-weighted conditional bin means and $N$ times the conditional band mean, divided by $\sigma^2$. The observed information is $(NV_S-\sum_jn_jV_j)/\sigma^4$. The validation fits this likelihood for a narrow selection band in the rounded data using a common scale. A separate policy calls scaled adaptive integration on any bin or selection band outside the package's density-drop scope. [Selected-bin fit](../validation/weather_selected_fit.csv)

Gauss–Legendre exactness and positivity are standard. Scaling a far-tail interval before integrating its density also has prior art. Here the contribution is the specific variance bound, adaptive order selection, and a reproducible matched-input comparison of the three outputs. [NIST quadrature reference](https://dlmf.nist.gov/3.5#v) · [Truncated normal numerical notes](https://warrenweckesser.github.io/notes/truncnorm.html)
