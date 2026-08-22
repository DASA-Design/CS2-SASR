# SASR: DASA Evaluation Report

This document folds the DASA modelling derivation together with the results. For what the
system is, see [case-study.md](case-study.md); for how it is run, see
[procedure.md](procedure.md).

Every number quoted here is produced by the notebooks in this repository. `data/results/`
is regenerated rather than tracked, so the authoritative copy of each figure is the output
of the notebook named beside it, which ships with its outputs intact.

---

## 1. Executive summary

**This is not a trade-off.** Under stress the Availability coefficients breach while the
Performance coefficients hold. Nothing is traded: the register goes stale while discovery
latency stays comfortable.

| Perspective | Availability coefficient (bound) | baseline | E1 | E3 |
| --- | --- | :--: | :--: | :--: |
| Network (transfer) | $\alpha_{trans} = R_{prov}/R_{eff}$ (rise over baseline) | 1.48 | **2.86 DETECTED** | 1.48 |
| Hardware Deployment | Proc-CPU $\rho$ (cap 0.57) | 0.2515 | **0.66 DETECTED** | 0.294 |
| Software Components | $\eta_{comp} = K\rho$ (cap 50.7) | 20.25 | **61.65 DETECTED** | 23.77 |
| **Aggregate** | any-perspective breach | **NOT DETECTED** | **DETECTED** | **NOT DETECTED** |

The Performance coefficients tell the opposite story, and stay well inside their bounds
throughout:

| Perspective | Performance coefficient (bound) | baseline | E1 | E3 |
| --- | --- | :--: | :--: | :--: |
| Hardware Deployment | $\sigma_{dep} = \lambda W / K$ ($< 0.3$) | 0.0146 | 0.0272 | 0.0173 |
| Software Components | $\sigma_{comp} = \lambda W / K$ ($< 0.3$) | 0.0045 | 0.0477 | 0.0053 |

> **Which solve these come from.** The Availability and Performance values above are the
> **simulated** solve reported by `03-dimensional.ipynb`, except the Proc-CPU figure, which
> is a measured anchor scaled by load. The detection search in Section 5 uses the
> **analytic** solve instead, and the two differ. Section 6 tabulates the differences and
> shows that no verdict turns on them.

That Performance reads healthy precisely while requests go unsolved is the substantive
result, and it is one the platform's own scalar utility cannot express. It is also not an
assumption carried into the experiment: it is what the dimensional decomposition
discovers.

### 1.1 Why Performance cannot see it

The reason is structural, not incidental. The occupancy $\theta_j$ and the stall
$\sigma_j$ read queue congestion, but the adaptation here is driven by **register
freshness**, not by throughput. The station buffers are large ($K = 78$ at the Components
tier, $K = 16$ at the Deployment tier) and absorb the E1 surge without saturating, so the
stalls stay below $0.3$ and latency holds even as per-station utilisation climbs. On the
Network side $\sigma_{prop}$ and $\sigma_{trans}$ are structural transfer costs with no
operating limit at all.

The failure surfaces only on Availability, where the effective yield $\eta = K\rho$ climbs
toward its $K \cdot 0.65$ ceiling and the medium penalties rise over baseline. **Detection
rides on the Availability coefficients**; the time coefficients would contribute only
rows that never detect.

## 2. DASA modelling

### 2.1 Fundamental dimensions

All three perspectives commit to the SAFDU triple $\lbrace [S], [T], [D] \rbrace$, that is
requests, time and data. Connectivity $[N]$ and entropy $[E]$ are excluded at this
iteration for a measurability reason: connectivity would carry mesh-topology metrics that
are not measurable from the available testbed data, and no empirical disorder measures
(message loss rate, churn rate, transaction error spread) are independently reported.

### 2.2 Components and Deployment

Both reduce to M/M/c/K stations, so both instrument the same ten variables:

| Symbol | Definition | Dimensions |
| --- | --- | --- |
| $\lambda_j$ | per-station arrival rate | $[S \cdot T^{-1}]$ |
| $\mu_j$ | per-station service rate | $[S \cdot T^{-1}]$ |
| $\chi_j$ | per-station effective throughput | $[S \cdot T^{-1}]$ |
| $K_j$ | per-station buffer capacity | $[S]$ |
| $c_j \vert m_j$ | task or host multiplicity | $[S]$ |
| $L_j$ | mean number in system | $[S]$ |
| $W_j$ | mean response time | $[T]$ |
| $M_{act,j}$ | active RAM attributable to station $j$ | $[D]$ |
| $M_{buf}$ | workload-buffer capacity | $[D]$ |
| $d_{req}^{\max}$ | worst-case per-request memory footprint | $[D \cdot S^{-1}]$ |

The dimensional matrix has rank $r = 3$, so Buckingham's Pi theorem yields
$m = 10 - 3 = 7$ independent dimensionless groups:

$$\Pi_1 = \frac{L}{K}, \quad \Pi_2 = \frac{W\lambda}{K}, \quad \Pi_3 = \frac{\mu}{\lambda},
\quad \Pi_4 = \frac{\chi}{\lambda}, \quad \Pi_5 = \frac{c \vert m}{K}, \quad
\Pi_6 = \frac{M_{act}}{K d_{req}}, \quad \Pi_7 = \frac{M_{buf}}{K d_{req}}$$

These collapse onto the canonical four-coefficient family:

$$\theta_j = \Pi_1 = \frac{L_j}{K_j}, \qquad
\sigma_j = \Pi_2 = \frac{W_j \lambda_j}{K_j}, \qquad
\eta_j = \frac{\Pi_4}{\Pi_3 \Pi_5} = \frac{K_j \chi_j}{(c \vert m)_j \mu_j}, \qquad
\phi_j = \frac{\Pi_6}{\Pi_7} = \frac{M_{act,j}}{M_{buf}}$$

Two deviations are worth naming. First, because the sources report no per-call failure
model this study sets $\varepsilon = 0$ everywhere, so $\chi = \lambda$ and the effective
yield reduces to $\eta_j = K_j \rho_j$, the dimensionless form of steady-state utilisation.
Second, at the Deployment tier $\phi_j$ collapses to a single gateway-wide

$$\phi^{system} = \frac{M_{min} + \sum_j L_j \cdot d_{req}^{\max}}{M_{buf}}$$

because the processor host's RAM is physically shared across all four tasks. That is a
deliberate departure from the per-station $\phi_j \leq 1$ pattern.

### 2.3 Network

The Network perspective is not an M/M/c/K family and carries its own coefficients across
two submodels: propagation on $\lbrace [L], [T] \rbrace$ (rank 2, four groups) and transfer
on $\lbrace [S], [D], [T] \rbrace$ (rank 3, ten variables, seven groups). The binding
identities are:

$$\sigma_{prop} = \kappa_s + \kappa_m, \qquad
\sigma_{trans} = \mathrm{MAX}(\beta_{src}, \beta_{cl}, \psi_{dist}), \qquad
\alpha_{trans} = \frac{R_{prov}}{R_{eff}}$$

PyDASA derives each Pi-monomial coefficient; the non-monomial binding rules, the MAX and
the sums, are applied in Python because they are not monomials and the library correctly
refuses to invent them.

This is a deliberate choice of basis. A different basis would give numerically different,
though dimensionally equivalent, viable-region predicates.

## 3. Results

### 3.1 Binding elements

Each perspective has one element that governs its breach:

| Perspective | Binding element | Performance $\sigma$ | Availability |
| --- | --- | --- | --- |
| Network (propagation) | wireless path segment | $\sigma_{prop}$: 1.12 / 1.00 / 1.12 | $\alpha_{prop}$: 1.12 / 1.00 / 1.12, floor 1 |
| Network (transfer) | binding peer link | $\sigma_{trans}$: band over payload size | $\alpha_{trans}$: 1.48 / 2.86 / 1.48, floor 1 |
| Hardware Deployment | `MDB_{w}` task, $K = 16$ | $\sigma_{dep}$: 0.0146 / 0.0272 / 0.0173 | $\eta_{dep}$: 3.75 / 6.97 / 4.45, cap 10.4 |
| Software Components | `CMW` station, $K = 78$ | $\sigma_{comp}$: 0.0045 / 0.0477 / 0.0053 | $\eta_{comp}$: 20.25 / **61.65** / 23.77, cap 50.7 |

Triples read baseline / E1 / E3, from the simulated solve.

The binding per-station utilisations behind those readings are $\rho_{CMW} =$ 0.251 /
**0.800** / 0.291 against the 0.65 ceiling, and $\rho_{MDB,w} =$ 0.234 / 0.435 / 0.277.

![Components queueing topology](img/components_topology.svg)

![Deployment layered topology](img/deployment_topology.svg)

Two readings deserve care.

**The broker's effective yield is a buffer-size artefact.** At the Deployment tier the
largest $\eta$ belongs to the broker `BRK` (27.3 at baseline, 80.7 under E1), purely
because its in-flight queue default is large. The broker is CPU-bound at low utilisation
and never binds. The meaningful occupancy and stall binding is at `MDB_{w}`, and the
broker's $\eta$ should be read as capacity headroom, not as a bottleneck signal. This is
worth stating plainly because a naive "take the maximum $\eta$" rule would pick the broker
in every scenario and be wrong every time.

**The E1 Deployment trigger rests on the CPU host, not the disk.** Under E1 the shared
processor host breaches its ceiling at $\rho_{Proc} = 0.66 > 0.57$, while the binding
`MDB_{w}` stays under the SD-write inflection. So the E1 deployment signal is a CPU-host
utilisation-headroom breach, not buffer overflow. This is why the detection search reports
`proc_cpu` as the Deployment breach signal rather than $\eta$.

**The memory guard never fires.** $\phi^{system}$ reads 0.0080 / 0.0173 / 0.0094 against
its ceiling of 1, so the shared RAM absorbs the surge with orders of magnitude to spare and
no memory-tier adaptation is implied.

### 3.2 The detection verdict

![Verdict grid](img/verdict_grid.svg)

| Perspective | QA | Coefficient | baseline | E1 | E3 | Detect when | E1 | E3 |
| --- | --- | --- | --: | --: | --: | --- | --- | --- |
| Network (prop) | Perf | $\sigma_{prop}$ | 1.12 | 1.00 | 1.12 | no limit | NOT DET | NOT DET |
| | Avail | $\alpha_{prop}$ | 1.12 | 1.00 | 1.12 | rise over 1.12 | NOT DET | NOT DET |
| Network (trans) | Perf | $\sigma_{trans}$ | band | band | band | no limit | NOT DET | NOT DET |
| | Avail | $\alpha_{trans}$ | 1.48 | 2.86 | 1.48 | rise over 1.48 | **DETECTED** | NOT DET |
| Deployment | Perf | $\theta_{dep}$ | 0.0146 | 0.0272 | 0.0173 | 1 | NOT DET | NOT DET |
| | Perf | $\sigma_{dep}$ | 0.0146 | 0.0272 | 0.0173 | 0.3 | NOT DET | NOT DET |
| | Avail | $\rho_{Proc}$ | 0.2515 | **0.66** | 0.294 | 0.57 | **DETECTED** | NOT DET |
| | Avail | $\phi^{system}$ | 0.0080 | 0.0173 | 0.0094 | 1 | NOT DET | NOT DET |
| Components | Perf | $\theta_{comp}$ | 0.0044 | 0.0507 | 0.0053 | 1 | NOT DET | NOT DET |
| | Perf | $\sigma_{comp}$ | 0.0045 | 0.0477 | 0.0053 | 0.3 | NOT DET | NOT DET |
| | Avail | $\eta_{comp}$ | 20.25 | **61.65** | 23.77 | 50.7 | **DETECTED** | NOT DET |

**E1 is DETECTED** on three independent coefficients: the transfer penalty more than
doubling over baseline, the Components effective yield crossing its 50.7 ceiling, and the
Deployment CPU host crossing 0.57 while $\eta_{dep}$ sits at its own ceiling.

**E3 is NOT DETECTED** anywhere. No coefficient crosses its limit, so the static reading
returns nothing across every perspective. This is the honest limitation of a static
dimensional reading: it catches the reactive breach and misses the proactive need. Section
5 is the response to that miss.

### 3.3 What the dimensional reading adds

The platform's own controller fires on $u(sd) \leq 0.15$, which says the gateway is
degrading without saying why. Reading each coefficient against its own per-perspective
threshold means a breach **names a specific station and quality attribute**: here the
writer `CMW`'s effective yield, and the mobile medium penalty. The scalar cannot do this,
because it folds five weighted metrics into one number.

The divergence under E1 reinforces the point. The coefficients move in *opposite*
directions across domains: $\alpha_{prop}$ eases toward its floor as the path turns
wireless (air is closer to light speed) while $\alpha_{trans}$ and $\eta_{comp}$ climb. No
single cross-domain figure could track that coherently.

![Cross-method metric comparison](img/metric_bars.svg)

## 4. Cross-validation

`06-comparison.ipynb` reads all three methods from disk and checks concordance across
Components and Deployment. Network is excluded from the detection comparison because its
Availability face is load-invariant, which Section 5 explains.

All cross-method cells **agree**, with E1 the sole trigger. This is partly by
construction: the dimensional method reuses the stochastic operational solve with the same
seed, so its verdict is congruent with the stochastic verdict by design. The analytical
solution is the independent check, and it agrees.

The confidence-interval analysis in `02-stochastic.ipynb` is the calibration check, run
over $R = 10$ seeded replications:

- **Components**: the analytic value falls **inside** the simulated band. The two solvers
  agree.
- **Deployment**: the analytic value falls **outside** the band, on all three banded
  metrics, for a tally of 0 out of 12. This is expected and by design: the visit-ratio
  flow omits the simultaneous-resource inflation the layered simulation captures. It is a
  known modelling gap, not a solver disagreement.
- **Network**: no analytic reference exists for the simulated hop count.

## 5. The proactive detection search

The static reading misses E3. `05-search.ipynb` asks whether a different reading of the
same coefficients could give a controller advance warning.

It ramps a load factor $k$ on the City-Entity arrival rate at the nominal configuration and
walks the binding station's effective yield along it, placing the recommended detection
point midway between the baseline and E1 operating points,
$\eta_{detect} = \tfrac{1}{2}(\eta_{base} + \eta_{E1})$.

![Components detection point](img/search_components_yoly_op_chart.svg)

| Perspective | binding | $\eta_{base}$ | $\eta_{E1}$ | $\eta_{detect}$ | $k_{detect}$ | $k_{breach}$ | runway | breach signal |
| --- | --- | --: | --: | --: | --: | --: | --: | --- |
| Components | `CMW` | 20.27 | 60.59 | 40.43 | 1.99 | 2.50 | 0.51 | $\eta$ |
| Deployment | `MDB_{w}` | 4.08 | 10.18 | 7.13 | 1.75 | 2.27 | 0.52 | Proc-CPU |

These are the **analytic** ramp at the nominal configuration, so the binding station keeps
its real buffer size; see Section 6 for how they relate to the simulated readings.

The congruent detection point is $k^{\ast} \approx 1.99$, the later of the two so that both
perspectives are past detection. The first breach belongs to **Deployment**, on the
Proc-CPU signal at $k \approx 2.27$, ahead of its own $\eta$ cap. The congruent runway is
$0.27$ in load factor.

![Deployment detection point](img/search_deployment_yoly_op_chart.svg)

### The honest asymmetry

The Network perspective cannot join this signal. Its availability face
$A_{net} = R_{eff}/R_{prov}$ depends on the mobility mix alone, not on demand, so it is
**load-invariant**: 67.5 % at baseline, 67.5 % under E3, and 35 % under E1 against a 60 %
floor. It carries no proactive trajectory and is a reactive-only E1 indicator. It is
reported as an asymmetry rather than dressed up as a corroborating third view.

This is a **candidate metric, not a validated detector**. The $0.5$ midpoint is a heuristic
design choice, not a bound derived from the utility function; a different fraction moves
both the point and the runway.

## 6. Data-consistency verification

The tables above quote what the code produces. Several values differ from the working
notes, and they are reported rather than silently reconciled.

**Most of the spread is the analytic-versus-simulated gap, not error.** The dimensional
method runs on the *simulated* solve, while the detection search ramps the *analytic* one.
Both are legitimate readings of the same architecture, and the confidence analysis in
Section 4 quantifies exactly this gap for Deployment.

| Quantity | Analytic | Simulated | Working notes |
| --- | --: | --: | --: |
| $\eta_{comp}$ baseline | 20.27 | 20.25 | 20.3 |
| $\eta_{comp}$ E1 | 60.59 | 61.65 | 60.8 |
| $\eta_{comp}$ E3 | 23.60 | 23.77 | 23.7 |
| $\eta_{dep}$ baseline | 4.08 | 3.75 | 4.08 |
| $\eta_{dep}$ E1 | 10.18 | 6.97 | 10.19 |
| $\eta_{dep}$ E3 | 4.74 | 4.45 | 4.77 |

The Components readings agree closely across all three columns, and every one of them puts
E1 over the 50.7 ceiling. **The Deployment readings do not agree under E1**, where the
analytic value sits at its 10.4 cap while the simulated value reaches only 6.97. The E1
Deployment verdict is unaffected, because it rests on the Proc-CPU ceiling rather than on
$\eta_{dep}$, but anyone reading $\eta_{dep}$ alone as the Deployment trigger would reach
different conclusions from the two solves. That is a real caveat, not a rounding note.

**One value is not a solver gap.** The working notes give $\phi^{system} \approx 0.385$
across all scenarios; the shipped result is 0.0080 / 0.0173 / 0.0094. The two differ by
roughly a factor of 20 to 40, which is a different buffer normalisation rather than a
different solve. The verdict is unchanged either way, since both readings sit far below
the ceiling of 1, but the shipped value is the one quoted here and the discrepancy is
unresolved.

A further inconsistency exists *within* the working notes, where a figure caption gives the
E3 Deployment utilisation as $\rho_{MDB,w} = 0.325$ while the same document's table gives
$0.298$. The analytic result is $0.296$, consistent with the table.

## 7. Threats to validity

### Modelling

- **Single-gateway scope.** The Components network models one active hotspot gateway. The
  500-gateway federation enters only through symmetric-protocol peer-arrival estimates, so
  a federation-wide cascade is approximated by a single-gateway surge rather than
  simulated across the overlay.
- **Controller out of scope.** The MAPE-K loop is excluded from the 13-station model. Its
  actuation reaches the target system only as an outbound-tag distribution, so adaptation
  latency and planner inference cost are not modelled.
- **No failure model.** $\varepsilon_j = 0$ at every station, because the sources report
  none. This leaves the failure channel of the effective yield dormant throughout.
- **Uniform buffers.** $K_j = 78$ and $c_j = 1$ are applied uniformly across all 13
  Components stations. Heterogeneous sizing would shift the per-station coefficients and
  the bottleneck ordering.
- **Assumed routing.** The routing splits rest on modelled conventions, not on logged
  testbed traces.
- **One calibration anchor.** The Deployment model is calibrated against the single 25.15 %
  CPU measurement. The per-process apportionment and individual task demands are literature
  priors. The broker host demand is the single most uncertain input, being a
  throughput-argument estimate rather than a measurement; the binding-station conclusion is
  nonetheless robust to it, because the broker stays below `MDB_{w}` for any broker demand
  under 43 ms.
- **Engineering midpoint.** The E1 surge factor $k = 2.5$ is a midpoint between a
  1.7-times consumer-direct lower bound and a roughly 4-times hotspot-cascade upper bound,
  not a measured value.
- **Coarse mobility model.** The mobility envelope is five discrete scenarios rather than a
  continuous distribution, which cannot resolve mobility-driven phase transitions inside a
  scenario. The medium mix is binary wired-versus-wireless.

### Method

- **Basis non-uniqueness.** Buckingham's theorem fixes the *number* of groups, not the
  choice. A different basis yields numerically different, dimensionally equivalent
  predicates.
- **Not independent corroboration.** The dimensional pass conditions are algebraic
  restatements of the utility bounds. The dimensional solution contributes
  regime-discrimination geometry, not an orthogonal numerical verdict.
- **Excluded dimensions.** Connectivity and entropy are out at this iteration, so
  node-degree and disorder-driven readings are unavailable.
- **A non-classical availability reading.** $A_{net} = R_{eff}/R_{prov}$ reads availability
  as the steady-state fraction of provisioned channel rate actually delivered. This is not
  the classical $MTTF/(MTTF + MTTR)$ reading. The mapping is explicit and consistent with
  the freshness-as-availability convention used throughout, but it is a mapping.
- **A CPU ceiling by extrapolation.** The 0.57 CPython steady-state ceiling is an
  x86-to-ARM extrapolation, supported by a qualitative argument but not measured on the
  target board.
- **Detection heuristic.** The midpoint fraction is a design choice, congruence is
  established only across the two load-sensitive perspectives, and the load axis is
  controlled scaling rather than an observed trajectory.

## 8. Discussion

### A conjecture worth stating carefully

The published proactive planner does not fully learn the city pattern, and its authors
state this as an open problem. Its reward is the same blended utility, so its adaptation
signal is mixed across five weighted metrics and blurred across perspectives. The
coefficients could in principle feed a learner a cleaner signal, since each holds its own
proportionality and names its own perspective. **This study does not test that claim.** It
is a direction, not a result.

---

## References

[1] C. Cabrera and S. Clarke, "A Self-Adaptive Service Discovery Model for Smart Cities,"
*IEEE Transactions on Services Computing*, 2019. doi: 10.1109/TSC.2019.2944356

[2] C. Cabrera, A. Palade, G. White, and S. Clarke, "The Right Service at the Right Place:
A Service Model for Smart Cities," in *2018 IEEE International Conference on Pervasive
Computing and Communications (PerCom)*, 2018. doi: 10.1109/PERCOM.2018.8444606

[3] L. Bass, P. Clements, and R. Kazman, *Software Architecture in Practice*, 3rd ed.
Addison-Wesley Professional, 2012.

[4] P. J. Denning and J. P. Buzen, "The Operational Analysis of Queueing Network Models,"
*ACM Computing Surveys*, vol. 10, no. 3, pp. 225-261, 1978. doi: 10.1145/356724.356735

[5] G. Franks and M. Woodside, "Performance of Multi-Level Client-Server Systems with
Parallel Service Operations," in *Proceedings of the 1st International Workshop on Software
and Performance (WOSP)*, 1998, pp. 120-130. doi: 10.1145/287318.287344

[6] A. Crape and L. Eeckhout, "A Rigorous Benchmarking and Performance Analysis Methodology
for Python Workloads," in *2020 IEEE International Symposium on Workload Characterization
(IISWC)*, 2020, pp. 83-93. doi: 10.1109/IISWC50251.2020.00017

[7] M. M. Eyada, W. Saber, M. M. El Genidy, and F. Amer, "Performance Evaluation of IoT Data
Management Using MongoDB Versus MySQL Databases in Different Cloud Environments," *IEEE
Access*, vol. 8, pp. 110656-110668, 2020. doi: 10.1109/ACCESS.2020.3002164

[8] R. W. Taylor, N. Medvidovic, and E. M. Dashofy, *Software Architecture: Foundations,
Theory, and Practice*. Wiley, 2009.

[9] C. Stanton, "A Comprehensive Raspberry Pi 3 Benchmark," Element14 Community, 2016.
