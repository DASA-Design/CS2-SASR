# SASR Platform Reference Data Summary

This folder carries the **SASR Platform** ground truth: the operating anchors and requirement thresholds that the analytic, stochastic, and dimensional methods are validated against. The reference is a single structured file, [`baseline.json`](baseline.json), whose numbers are lifted from the case-study primary sources. This note documents what those numbers are and where each one comes from.

The primary sources are the two Cabrera papers:

- **Cabrera and Clarke (2019)**, *A Self-Adaptive Service Discovery Model for Smart Cities*, IEEE Transactions on Services Computing, DOI 10.1109/TSC.2019.2944356 (Trinity College Dublin). The SASR model itself: the autonomic manager, the utility function, the adaptation algorithms, the simulation, and the real IoT testbed.
- **Cabrera, White, Palade, and Clarke (2018)**, *The Right Service at the Right Place: A Service Model for Smart Cities*, PerCom 2018, DOI 10.1109/PERCOM.2018.8444606. The urban-context service-organisation predecessor the 2019 model builds on: the knowledge model, the urban-context grouping (100 m recognition radius), and the service dataset.

## 1. The SASR model (Cabrera and Clarke 2019)

**System.** A network of static and mobile IoT gateways covers the city and forms an overlay that organises city service descriptions by urban context (Section 3, Figure 1). Each gateway holds a local **Service Register** (`SR`) plus a list of neighbouring gateways (identifier, location, close places, managed domains). Static gateways monitor neighbours with periodic confirmation messages; mobile gateways update their neighbour and place information as they move. A service description is `sdesc = <id, I, O, D>` (identifier, input types, output types, domains); a request is `r = <I, O, D>`. Gateways forward requests by urban context when they cannot solve them locally.

**Autonomic Manager** (Section 4, Figure 2). Each gateway runs an autonomic manager (goals, utility, rules, models, planner) over sensors and effectors, following the Lalanda et al. principles. The main goal is to keep the service-information organisation efficient: increase solved requests, provide the right results (precision), reduce latency, reduce network overhead, and reduce resource usage.

**Metrics** (Equations 1 to 5). The manager aggregates per-request measurements into metrics at time `t`:

- `rsr_t` rate of solved requests = solved / received (Eq 1).
- `asp_t` average search precision of solved requests (Eq 2).
- `art_t` average response time of solved requests (Eq 3).
- `anh_t` average number of hops of solved requests (Eq 4).
- `v(art_t)` latency variation, the change in `art` from `t-1` to `t` (Eq 5).
- `pus_t` percentage of used storage in the gateway.

**Utility function** (Equation 6). The manager maximises a single weighted scalar:

```
u(sd)_t = w1*rsr_t + w2*asp_t - w3*v(art_t) - w4*anh_t - w5*pus_t
```

with `sum(wi) = 1`, `rsr, asp, anh, pus >= 0`, and `rsr, asp, pus <= 1`. The positive terms (`rsr`, `asp`) raise discovery efficiency; the negative terms (`v(art)`, `anh`, `pus`) lower it. From the weight-sensitivity analysis (Figure 5), the authors adopt **`w = {0.4, 0.2, 0.2, 0.1, 0.1}`**, the set that weighs all five metrics and yields a utility around 0.5 (a balanced, objective operating point, page 7).

**Adaptation trigger.** The reactive planner (Algorithm 1) fires when `u(sd)_t <= T`. The authors set **`T = 0.15`**, in the lower 15 % of the `[0, 1]` utility range: a `T` near 1.0 would keep the gateway forever asking neighbours for descriptions (network overhead) and never update, while a low `T` lets the manager raise the threshold to the actual efficiency after the first iteration (page 7, Scenario 1).

**City events and algorithms** (Section 3 to 4). The authors identify three event types that trigger adaptation:

- **Unforeseen Events** (natural disaster, impromptu protest): handled reactively by **Algorithm 1** (`if u <= T then askForServices`).
- **Scheduled Events** (a known concert): handled reactively by **Algorithm 2** (start moving descriptions before the event starts, keep them while it happens, remove them after).
- **Periodic Events** (commuting patterns): handled proactively by **Algorithm 3**, a Deep-Q Network over a Markov Decision Process of city states (`S0` updated, `S1` outdated by defect, `S2` outdated by excess) and actions (`A0` do nothing, `A1` move services, `A2` remove services), with reward `r_t = u(sd)_t - u(sd)_{t-1}` (Eq 7, Figure 4).

The project maps these to its scenarios: **baseline** = Cabrera Scenario 1 (no events), **E1** = Scenario 2 (Unforeseen, reactive Algorithm 1), **E3** = Scenario 4 (Periodic, proactive DQN Algorithm 3). The scheduled variant **E2** (Scenario 3, Algorithm 2) is a time-triggered relative of E1 and is deferred.

## 2. The evaluation contexts (what the reference anchors)

**Simulation** (Section 5.1). A network of **500 gateways** covers Dublin city centre (approximately **2 km2**) in Simonstrator, compared against location-, domain-, and urban-based baselines. Three mobility environments: static (all fixed), semi-mobile (250 static + 250 mobile), fully-mobile (all mobile); mobile speed 2.7 m/s (about 10 km/h) to 13.8 m/s (about 50 km/h). The dataset is 10,000 descriptions and 360 requests, with 100,000 descriptions registered per experiment at three replication levels: low (requests solvable by 20 % of services), medium (60 %), high (100 %). Each experiment is repeated 10 times. The self-adaptive model reaches a utility around **0.5** and outperforms the baselines under reactive adaptation; the DQN periodic case fluctuates and does not fully learn the city pattern (Figures 6 to 10), which the authors state as an open problem.

**Real IoT testbed** (Section 5.2). A prototype in **Python 3.5** on **5 Raspberry Pi 3** boards, each with **1 GB RAM**, a **16 GB SD card**, a **MongoDB 2.4** local store, and an **MQTT broker**. One board is the consumer; the others are gateways. **Gateway 1** runs the full self-adaptive functionality (receives requests, monitors the utility, asks neighbours for descriptions) in two parallel threads (discovery plus adaptation); Gateways 2 to 4 only receive and respond. Each gateway holds 2,500 of the 10,000 descriptions; Scenarios 1, 2, 3 run for 8 to 10 hours, repeated 10 times (Scenario 4 was not run on the testbed). The measured quantities are the utility, CPU usage, and sent/received bytes (Figure 11):

- Testbed utility stays **above 0.3**, lower than the simulation's 0.5 because real latency and storage are higher (Figure 11a, page 12).
- **Gateway 1 CPU = 25.15 %**, slightly above the other gateways because it runs the full adaptive plus discovery workload in parallel; CPU dips below 25 % during adaptation tasks, which are lighter than the background discovery (Figure 11b, page 12).
- Network overhead is high at the start (**above 250 KB**, Gateway 1 asking neighbours before it holds enough descriptions) and rises to **around 150 KB** when events are happening or about to happen (Figures 11c and 11d, page 12).

The project's single-gateway unit of analysis is Gateway 1: the federation behaviour is read through the one gateway that carries the full adaptive workload, which is why the Dublin 500-gateway simulation and the 5-board testbed are treated uniformly.

## 3. What `baseline.json` encodes

[`baseline.json`](baseline.json) is the profile-agnostic reference the verdict reads (`src.analytic.check_reqs`). Because CS-2 Phase 1 is model-only, the runtime utility `u(sd)` and `rsr` are not solved; the queueing perspectives read the **operational face** of the utility instead (the per-station utilisation ceiling, the operational proxy for the availability metrics `rsr` and `asp`). The verdict per (perspective, scenario) is DETECT / NO-DETECT, not pass/fail, and it rides on the **Availability** axis only; the Performance term `v(art)` is reported as evidence and never detects.

| Reference value | `baseline.json` key | Primary-source anchor |
| :-- | :-- | :-- |
| Utility weights `{0.4, 0.2, 0.2, 0.1, 0.1}` | `utility_model.weights` | Cabrera 2019 Eq 6 + Figure 5 weight selection (page 7). |
| Adaptation trigger `T = 0.15` | `utility_model.trigger_T` | Cabrera 2019 Scenario 1 threshold rationale (page 7). |
| Typical utility, sim 0.5 / real 0.3 | `utility_model.u_sd_typical` | Cabrera 2019 Figures 6 to 10 (sim ~ 0.5) and Figure 11a (real > 0.3). |
| CPU anchor 0.2515 | `utility_model.cpu_anchor` | Cabrera 2019 Figure 11b, Gateway 1 = 25.15 % at the testbed load. |
| Net overhead 250 / 150 / 50 kB | `utility_model.net_overhead_kb` | Cabrera 2019 Figures 11c/11d (initial ~ 250 KB, event ~ 150 KB); the steady 50 kB is the project's baseline-idle interpolation. |
| Availability floor `rsr >= 60 %` (R1) | `requirements.<perspective>.<scn>.R1` | Cabrera 2019 medium-replication level (60 % of services can solve requests), the baseline solved-request rate; read as the register-freshness Availability target. |
| Performance budget `v(art) <= 0.2` (R2) | `requirements.<perspective>.<scn>.R2` | Cabrera 2019 Eq 5 latency-variation term `v(art)`, reported as evidence only (`can_detect = false`). |
| Operating ceiling `rho <= 0.65` | `operating.rho_eqs` | Queue-Theory utilisation inflection, the operational face of `eta = K*rho <= K*0.65`; the model-only proxy for the utility breach. |
| Deployment CPU ceiling `rho <= 0.57` | `operating.rho_cpu` | CPython steady-state ceiling (Crapé and Eeckhout 2020), applied to the shared Proc-CPU host that co-hosts the two CPU-bound tasks. |

The hardware and runtime anchors that calibrate the deployment model (the ARM Cortex-A53 / BCM2837 processor, the LPDDR2 RAM, the CPython steady-state range, and the MongoDB-on-IoT latency behaviour) come from the supporting datasheets and studies cited in `docs/report.md`. Note on units (Cabrera 2019): the metrics `rsr`, `asp`, `pus` are bounded in `[0, 1]`; the R-label convention used in the result envelopes is documented in the `_semantics` block of [`baseline.json`](baseline.json).

## 4. Provenance and edit rule

Edit the reference values in [`baseline.json`](baseline.json), never in code (the note field in that file states the same). Any change to a threshold or anchor should cite its primary source, as the table above does, so the ground truth stays traceable to the Cabrera papers rather than to a solver run.
