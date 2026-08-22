# SASR: Experimental Procedure

This document describes **how** the SASR Platform is evaluated. For what the system is,
see [case-study.md](case-study.md); for the results, see [report.md](report.md).

---

## 1. Question and hypotheses

DASA (Dimensional Analysis for Software Architecture) treats an architecture as a physical
system and derives dimensionless coefficients for it through the Buckingham Pi theorem.
The claim under test here is a **detection** claim, not a recovery claim:

> Can a dimensionless reading of the architecture tell us that the gateway needs to adapt,
> and can it say *which* part of the architecture is under stress?

That framing matters because the published platform fires its own adaptation on a single
scalar, the weighted utility $u(sd)_t \leq T$ with $T = 0.15$. A scalar can say the
gateway is degrading; it cannot say which perspective or which station caused it. The
study asks whether per-perspective coefficients can.

The focus is on **detecting the need to adapt** against the baseline reference, not on
measuring the adaptation's recovery outcome.

Two scenarios differ in what there is to detect:

- **E1** (unforeseen event) is a breach of the design conditions that has *already*
  occurred. A reactive reading should catch it.
- **E3** (periodic event) is a *tendency* toward a breach that the proactive planner is
  supposed to pre-empt. A static reading may well miss it.

## 2. The DASA method

### 2.1 Three perspectives, one operating point

The architecture is read through three complementary perspectives rather than one model.
They are tied together by the classical edge-to-edge latency decomposition of a discovery
request:

$$t_{net} = t_{prop} + t_{trans} + t_{proc} + t_{queue}$$

Each term is then scoped into exactly one perspective. The Network perspective keeps the
wire-level terms and folds per-packet processing and output-buffer queueing into an
effective transmission term $t_{trans}^{*} \approx t_{trans} / Z_{net}$, valid at IoT
throughputs where raw transmission dominates the per-packet terms by one to two orders of
magnitude:

$$t_{net} = t_{prop} + t_{trans}^{*}$$

The gateway-internal time moves to the other two perspectives, giving:

$$t_{e2e} = t_{prop} + t_{trans}^{*} + t_{proc}^{req}$$

where $t_{proc}^{req}$ can be read two independent ways, which is precisely why three
perspectives are worth having. The **Software Components** perspective reads it as the
visit-ratio-weighted sum over the gateway-internal station chain:

$$t_{components}^{req} = \sum_{j} V_j W_j = \sum_{j} V_j \left( W_{q,j} + \frac{1}{\mu_j} \right)$$

The **Hardware Deployment** perspective reads it from the layered queueing network, each
task's host demand over its thread count plus its lower-layer queueing wait:

$$t_{deployment}^{req} = \sum_{t} V_t \left( \frac{D_t}{c_t} + W_{q,t} \right)$$

The two estimates cross-validate each other at the shared operating point, where the
Components writer station `CMW` must agree with the Deployment write task `MDB_{w}`.

| Perspective | Model | Solver | Binding element |
| --- | --- | --- | --- |
| Components | 13-station flat M/M/1/K Jackson network | LINE flat QN | `CMW` |
| Deployment | 3-host / 4-task layered queueing network | LINE LQN, plus an open visit-ratio flow | `MDB_{w}` |
| Network | peer-to-peer propagation plus transfer | closed form, plus a Monte-Carlo forwarding walk | binding peer link |

The Deployment perspective additionally solves an open visit-ratio flow,

$$V = b (I - M)^{-1}, \qquad \rho = \lambda \sum_e V_e D_e / m$$

which admits the fork-to-many call multipliers a flat routing matrix cannot express. This
is exact for per-device utilisation but omits the simultaneous-resource response-time
inflation a full layered solve captures, which is why the simulated solve is run alongside
it.

**The perspectives are read separately and never summed.** The physical times do add up,
and the Pi theorem guarantees that a dimensionless counterpart of that sum exists, but not
that the coefficients combine by the same rule. Each stall divides its delay by a
different quantity: $\sigma_{prop}$ by the speed of light, $\sigma_{trans}$ by the
provisioned rate, $\sigma_{comp} = \lambda W / K$ by the station capacity. They sit in
different dimensional domains, and forcing them onto one scale would mean choosing an
arbitrary weighting, which is exactly the decision the coefficients exist to avoid. A
breach in any one perspective is treated as the adaptation trigger.

### 2.2 Three solution methods

Every perspective is solved three independent ways, so that agreement between them is
evidence and disagreement is a finding:

| Method | How | Notebook |
| --- | --- | --- |
| **Analytical** | closed-form queueing solution (LINE `mva` for the flat network, visit-ratio flow for the layered one) | `01-analytic.ipynb` |
| **Computational** | simulation (LINE `jmt` for the flat network, `lqsim` for the layered one, Monte-Carlo walk for the network) | `02-stochastic.ipynb` |
| **Dimensional** | the same simulated solve, with the DASA coefficient overlay computed on top of it | `03-dimensional.ipynb` |

The dimensional method deliberately reuses the stochastic operational solve, with the same
seed and engine parameters, so its verdict is congruent with the stochastic one *by
construction*. Its contribution is not a fourth opinion on the numbers but a re-framing of
the threshold check as a condition in dimensionless space.

### 2.3 The coefficients

Components and Deployment reduce to M/M/c/K stations and share the same canonical four
coefficients:

$$\theta = \frac{L}{K}, \qquad \sigma = \frac{\lambda W}{K}, \qquad
\eta = \frac{\chi K}{c \mu}, \qquad \phi = \frac{M_{act}}{M_{buf}}$$

read as occupancy, stall, effective yield and memory efficiency. Because the sources report
no per-call failure model, the study sets $\varepsilon = 0$ throughout, so $\chi = \lambda$
and the effective yield reduces to the dimensionless form of steady-state utilisation:

$$\eta_j = K_j \rho_j$$

The Network perspective is not an M/M/c/K family and carries its own seven coefficients
across two submodels: a propagation pair $\sigma_{prop}$, $\alpha_{prop}$, and a transfer
set $\sigma_{trans}$, $\alpha_{trans}$, $\beta_{src}$, $\beta_{cl}$, $\psi_{dist}$, with

$$\sigma_{prop} = \kappa_s + \kappa_m, \qquad
\sigma_{trans} = \mathrm{MAX}(\beta_{src}, \beta_{cl}, \psi_{dist}), \qquad
\alpha_{trans} = \frac{R_{prov}}{R_{eff}}$$

PyDASA derives each Pi-monomial; the non-monomial binding rules (the MAX, the sums) are
applied in Python.

**Performance** is read from the stall coefficients, **Availability** from the effective
yield, memory and medium-penalty coefficients.

### 2.4 Bounds

| Coefficient | Bound | Origin |
| --- | --- | --- |
| $\rho$ | $\leq 0.65$ | utilisation ceiling at the inflection point |
| $\eta_{comp}$ | $\leq 78 \cdot 0.65 = 50.7$ | $K \cdot 0.65$ at the Components buffer |
| $\eta_{dep}$ | $\leq 16 \cdot 0.65 = 10.4$ | $K \cdot 0.65$ at the Deployment buffer |
| $\rho_{Proc}$ | $\leq 0.57$ | CPython steady-state ceiling on the shared CPU host |
| $\sigma$ | $< 0.3$ | safe-operating zone |
| $\theta$, $\phi$ | $\leq 1$ | structural: occupancy and active memory cannot exceed capacity |
| $\alpha_{prop}$, $\alpha_{trans}$ | floor at 1, detect on a rise over baseline | no published limit, so baseline is the only reference |

The medium penalties have no absolute ceiling in the source material, so they detect on a
rise over their own baseline. That is a modelling choice, and is flagged as such.

## 3. The notebooks

Run them in order. Each is thin: it imports `src.methods.<method>`, calls `run()` across
the scenario matrix, and holds the narrative.

| Notebook | Purpose |
| --- | --- |
| [`01-analytic.ipynb`](../01-analytic.ipynb) | closed-form solve of all three perspectives across `baseline`, `E1`, `E3` |
| [`02-stochastic.ipynb`](../02-stochastic.ipynb) | the same by simulation, plus confidence bands from 10 seeded replications |
| [`03-dimensional.ipynb`](../03-dimensional.ipynb) | the DASA coefficient overlay on the simulated solve |
| [`04-yoly.ipynb`](../04-yoly.ipynb) | the design-space view: coefficient clouds swept over the design grid |
| [`05-search.ipynb`](../05-search.ipynb) | the search for a proactive early-warning signal |
| [`06-comparison.ipynb`](../06-comparison.ipynb) | cross-validation of the three methods plus the search |

### What `05-search.ipynb` does

Section 2.4 above gives a *static* reading: a coefficient is compared against its ceiling at
one operating point. That catches E1, which has already breached, and misses E3, which has
not breached yet but is heading there. Notebook 05 addresses that gap directly.

It ramps a load factor $k$ on the City-Entity arrival rate at the nominal configuration and
walks the binding station's effective yield $\eta = K\rho$ along it. The recommended
detection point is placed midway between the baseline and E1 operating points:

$$\eta_{detect} = \tfrac{1}{2} \left( \eta_{base} + \eta_{E1} \right)$$

Because $\eta$ is linear in $k$, the midpoint is where the trajectory is maximally
separated from both extremes. The runway is then $k_{breach} - k_{detect}$, the margin a
controller would have to act in.

This is a **candidate metric, not a validated detector**, and the $0.5$ midpoint is a
heuristic design choice rather than a bound derived from the utility function. A different
fraction moves both the point and the reported runway.

### Confidence intervals

LINE returns point estimates only, with no confidence-interval columns, so the bands in
`02-stochastic.ipynb` come from $R = 10$ independent seeded replications:

$$\bar{x} \pm z \frac{s}{\sqrt{R}}$$

at a 95 % confidence level. The analytic result is overlaid on the simulated band as a
calibration check. The Components analytic value is expected to fall *inside* the band; the
Deployment analytic value is expected to fall *outside* it, by design, because the
visit-ratio flow omits the layered inflation the simulation captures.

## 4. Reproducing the runs

Configuration lives in `data/config/`, and is the single source of truth for every
parameter. Results are written to `data/results/<method>/<perspective>/<scenario>/` and
figures to `data/img/<method>/<perspective>/<scenario>/`.

Each method also has a command-line entry point:

```bash
python -m src.methods.analytic --all
python -m src.methods.stochastic --all
python -m src.methods.stochastic --all --confidence
python -m src.methods.dimensional --all
```

`data/results/` is regenerated, not tracked. Run the notebooks in order to produce it.

## 5. Threats to the procedure

- The three perspectives share the single-hotspot-gateway assumption. The 500-gateway
  federation enters only through symmetric-protocol peer-arrival estimates, so a
  federation-wide cascade is approximated by a single-gateway surge.
- The Controller's own MAPE-K loop is outside the modelled scope, so adaptation latency and
  planner inference cost are not represented.
- $\varepsilon = 0$ across all stations, because the sources report no per-call failure
  model. This leaves the failure channel of the effective yield dormant.
- The dimensional pass conditions are algebraic restatements of the utility-function
  bounds, not independent corroboration. The dimensional solution contributes
  regime-discrimination geometry, not an orthogonal numerical verdict.
- The load-factor axis in `05-search.ipynb` is a controlled scaling of the request rate,
  not an observed operational trajectory.

---

## References

[1] C. Cabrera and S. Clarke, "A Self-Adaptive Service Discovery Model for Smart Cities,"
*IEEE Transactions on Services Computing*, 2019. doi: 10.1109/TSC.2019.2944356

[2] C. Cabrera, A. Palade, G. White, and S. Clarke, "The Right Service at the Right Place:
A Service Model for Smart Cities," in *2018 IEEE International Conference on Pervasive
Computing and Communications (PerCom)*, 2018. doi: 10.1109/PERCOM.2018.8444606

[3] P. J. Denning and J. P. Buzen, "The Operational Analysis of Queueing Network Models,"
*ACM Computing Surveys*, vol. 10, no. 3, pp. 225-261, 1978. doi: 10.1145/356724.356735

[4] G. Franks and M. Woodside, "Performance of Multi-Level Client-Server Systems with
Parallel Service Operations," in *Proceedings of the 1st International Workshop on Software
and Performance (WOSP)*, 1998, pp. 120-130. doi: 10.1145/287318.287344

[5] A. Crape and L. Eeckhout, "A Rigorous Benchmarking and Performance Analysis Methodology
for Python Workloads," in *2020 IEEE International Symposium on Workload Characterization
(IISWC)*, 2020, pp. 83-93. doi: 10.1109/IISWC50251.2020.00017
