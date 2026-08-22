# Case Study: Self-Adaptive Service Register Platform for Urban Environments (SASR)

The *Self-Adaptive Service Register Platform for Urban Environments* (SASR) is
a federated peer-to-peer service register for service discovery in large, heterogeneous,
mobile urban environments. Cabrera and Clarke introduced it in 2019 [1] as a smart-city
discovery model engineered to cope with variable network conditions, rapidly changing
service availability, and a mix of stationary and mobile gateways, while holding discovery
latency, network overhead, and per-gateway resource use low. The 2018 predecessor [2]
supplies the urban-context service-organisation model the 2019 system builds on.

Every gateway runs its own MAPE-K (Monitor, Analyse, Plan, Execute, Knowledge) autonomic
manager over a local service register, and the gateways collectively expose a logically
unified discovery surface with no central directory and no global coordinator.

This document describes **what the system is**. For how the study runs it, see
[procedure.md](procedure.md); for what it found, see [report.md](report.md).

---

## 1. Overview

![SASR Platform context diagram](img/cs_iotsdp_context.svg)

Urban entities reach the nearest gateway over REST; gateways synchronise with one another
over MQTT. Four actor groups drive the platform: city authorities, citizens, places, and
events. Any actor can issue a *City Request*, typically a discovery for a service such as
city navigation, metro line status, or ticket sale.

A service description is $sdesc = \langle id, I, O, D \rangle$ (identifier, input types,
output types, domains), and a request is $r = \langle I, O, D \rangle$. A request lands on
the nearest gateway and resolves either locally through that gateway's register or by
forwarding to a peer chosen by urban context. Discovery requests arrive over REST while
city events ride the MQTT fabric, so requests and adaptation triggers reach the gateway
through separate channels.

![SASR Platform use-case view](img/cs_iotsdp_use_case.svg)

## 2. Architecture

### 2.1 Gateway composition

Every gateway co-locates the two subsystems of its MAPE-K loop on one machine, so each
node in the federation carries the same stack.

![SASR Platform gateway composition](img/cs_iotsdp_components.svg)

The **Target System** (the managed subsystem) holds the `Service Register`, a local
MongoDB database, together with the handlers that field inbound REST and MQTT traffic. The
**Controller** (the managing subsystem) holds the `Autonomic Manager`, which observes the
register and selects which adaptation to run.

### 2.2 The concurrent handler mesh

An inbound message forks immediately into one of three parallel processes: a
discovery-request handler when a city entity asks for a service, a register-update handler
when a peer pushes a Ping/Echo or Heartbeat exchange, and a notification handler when the
Controller signals an adaptation outcome. That fork forces an internal broker into the
Target System so the three processes never block one another.

![SASR Platform target-system detail](img/cs_iotsdp_tgtsys.svg)

The resulting mesh is what this study models as a 13-station queueing network: the City
Entity Handler (`EH`), the Notification Handler (`NH`), the Reply Handler (`RH`), the two
outbound broadcasters (`RB`, `UB`), a bank of six processors (`RP`, `UP`, `SP`, `MP`,
`OP`, `WP`), and the two Collection Manager faces onto the register, a reader (`CMR`) and
a writer (`CMW`).

### 2.3 Controller

The `Autonomic Manager` senses the five utility metrics per request, aggregates them at
time $t$, evaluates the utility $u(sd)_t$, and lets its `Planner` select an adaptation
branch by event class. Its knowledge holds the goals, the utility weights, the rule set,
and, for the periodic scenario, a Markov Decision Process over city-register states. The
loop is decentralised: one Manager per gateway.

![SASR Platform controller detail](img/cs_iotsdp_ctrl.svg)

### 2.4 Deployment

Each node runs Python with a local MongoDB register on hardware in the Raspberry Pi 3
class (1 GB RAM, 16 GB SD storage, quad-core ARM Cortex-A53), with an MQTT connection to
its peers. Mobile and stationary gateways run almost the same logic; they differ only in
how each updates its neighbours, Heartbeat on the move and Ping/Echo in place.

![SASR Platform deployment view](img/cs_iotsdp_deployment.svg)

### 2.5 Network

At its highest level the federation is a graph of gateways linked to city entities. Every
gateway is a peer on the same MQTT network; there is no directory role, so stationary and
mobile gateways appear as the same kind of node. City entities attach to the nearest
gateway and reach any other through it.

![SASR Platform network view](img/cs_iotsdp_network.svg)

The two published evaluation contexts share this topology at different scales: a
simulation placing 500 gateways across a 2 km<sup>2</sup> city-centre footprint, and a
laboratory testbed of 5 Raspberry Pi 3 boards. What stays invariant is the adaptation
logic, so this study takes the single-gateway event as its unit of analysis and lets the
federation's behaviour emerge from the sync tactics between gateways rather than from
their count.

## 3. Quality attributes

Cabrera and Clarke frame the platform around a single *Performance* attribute decomposed
into latency, network overhead, and resource use [1]. This study additionally reads the
positive register-freshness metrics as an *Availability* axis: a stale register degrades
both the rate of solved requests and search precision, and the Ping/Echo and Heartbeat
tactics that keep it fresh are Availability primitives in Bass et al. [3]. The source
numbers are not changed by this re-reading.

| Attribute | Metric |
| --- | --- |
| Performance: latency | average response time of solved requests $art$; latency variation $v(art)$ |
| Performance: network overhead | register-sync traffic, about 150 kB of adaptation overhead on the testbed |
| Performance: resource use | $pus$, percentage of used storage; per-gateway CPU and RAM |
| Availability (this study's re-reading) | register freshness: rate of solved requests $rsr$, average search precision $asp$ |

The platform states its target as a weighted utility to maximise at runtime:

$$u(sd)_t = w_1 \cdot rsr_t + w_2 \cdot asp_t - w_3 \cdot v(art_t) - w_4 \cdot anh_t - w_5 \cdot pus_t$$

with $\sum_i w_i = 1$. The positive metrics $rsr$ and $asp$ raise discovery efficiency; the
negative metrics $v(art)$, $anh$ (average number of hops), and $pus$ lower it. All are
bounded by definition or normalised to $[0, 1]$. From their weight-sensitivity analysis the
authors adopt $w = \lbrace 0.4, 0.2, 0.2, 0.1, 0.1 \rbrace$, which weighs all five metrics
and yields a utility near $0.5$ [1].

The reactive planner fires when the utility drops to the trigger threshold:

$$u(sd)_t \leq T, \qquad T = 0.15$$

set in the lower 15 % of the $[0, 1]$ range to avoid both excess inter-gateway traffic
(near 1) and never triggering (near 0).

Under the Performance-versus-Availability reading, that weight set splits 60 % / 40 %
between the Availability metrics ($rsr$, $asp$ at $0.4 + 0.2$) and the Performance metrics
($v(art)$, $anh$, $pus$ at $0.2 + 0.1 + 0.1$).

### Design goals

Crossing the two quality axes with the two focus scenarios gives four design goals [1]:

| Id | Scenario | Quality attribute | Target |
| :--: | --- | --- | --- |
| `R1` | E1 (unforeseen) | Performance | $v(art)$, $anh$, $pus$ recover to baseline within 3 adaptation cycles |
| `R2` | E1 (unforeseen) | Availability | $rsr$, $asp$ recover to the pre-event baseline |
| `R3` | E3 (periodic) | Performance | $v(art)$, $anh$, $pus$ stay at baseline ahead of the event |
| `R4` | E3 (periodic) | Availability | $rsr$, $asp$ maintained ahead of the event by the proactive update |

> **Label warning.** These `R1` to `R4` are *goal* labels, where `R1` and `R3` are
> Performance and `R2` and `R4` are Availability. The result files in `data/results/` use
> an independent wire-schema convention in which the per-scenario keys `R1` and `R2` are
> *axis* labels, with `R1` the Availability check and `R2` the Performance check, the
> opposite sense. The authoritative source for any check's quality attribute is its `qa`
> field; the full crosswalk is recorded in the `_semantics` block of
> [`data/reference/baseline.json`](../data/reference/baseline.json).

## 4. Adaptation

The published model defines three city-event classes, each with its own planner [1]:

| Id | City event | Planner | Time horizon |
| :--: | --- | --- | --- |
| `E1` | unforeseen (disaster, protest, accident) | rule-based, fires on $u(sd)_t \leq T$ | reactive, no warning |
| `E2` | scheduled (a known concert) | rule-based scheduled, pre-fetch before start | reactive, time-triggered |
| `E3` | periodic (weekday commuting) | Deep-Q Network over the utility slope | proactive, ahead of the event |

`E1` and `E3` are the two extremes of the horizon spectrum and both carry quantified
anchors, so **this study models `baseline`, `E1` and `E3`**. `E2` is structurally a
time-triggered variant of `E1` and is out of scope here.

![Scenario E1, unforeseen event](img/cs_iotsdp_event_e1.svg)

On `E1` the manager identifies the required service domains from the unsolved requests,
queries neighbour gateways, and inserts the returned descriptors into the local register.

![Scenario E3, periodic event](img/cs_iotsdp_event_e3.svg)

On `E3` a Deep-Q Network over a Markov Decision Process of register states (updated,
outdated by defect, outdated by excess) and actions (do nothing, move services, remove
services) is rewarded by the utility slope $r_t = u(sd)_t - u(sd)_{t-1}$, and learns to
pre-update the register before the next instance of a recurring pattern.

The authors prove the two reactive planners asymptotically stable across all nine
mobility-replication scenarios. That proof does **not** extend to the proactive planner,
which fluctuates and does not fully learn the city pattern in their simulation; the authors
state this as an open problem [1]. This study's `E3` results should be read with that
caveat.

## 5. Operating point and parameters

The baseline fixes one active hotspot gateway, mirroring Gateway 1 of the 2019 testbed [1],
with workload information from the 2018 predecessor [2]. The gateway arrival rate
decomposes as:

$$\lambda_{req} = \lambda_{CE} + \lambda_{notif}, \qquad
\lambda_{notif} = \lambda_{upd} + \lambda_{GReqMsg} + \lambda_{GResp}$$

| Symbol | baseline | E1 | E3 | Units |
| --- | :--: | :--: | :--: | :--: |
| $\lambda_{CE}$ | 0.278 | 0.695 | 0.325 | req/s |
| $\lambda_{upd}$ | 5.56 | 13.90 | 6.51 | desc/s |
| $\lambda_{GReqMsg}$ | 0.111 | 3.128 | 0.111 | msg/s |
| $\lambda_{GResp}$ | 0.111 | 3.128 | 0.111 | msg/s |
| $\lambda_{notif}$ | 5.78 | 20.16 | 6.73 | msg/s |
| $\lambda_{req}$ | 6.06 | 20.86 | 7.05 | req/s |

Register maintenance carries about 92 % of $\lambda_{req}$, so registry sync, not request
handling, is the load-bearing flow at the active gateway. `E1` lifts the gateway to
20.86 req/s through the peer cascade, a load factor of $k = 2.5$; `E3` adds a milder
component at 7.05 req/s, $k = 1.17$.

The single external calibration anchor is the 25.15 % aggregate CPU utilisation measured on
Gateway 1 at $\lambda_{req} \approx 6.06$ req/s [1], which implies an effective per-gateway
service rate $\mu_{eff} \approx 6.06 / 0.2515 \approx 24.1$ req/s.

### Shipped station parameters

The values below are the ones in
[`data/config/profile/dflt.json`](../data/config/profile/dflt.json), which is what the
notebooks actually solve. Every Components station is M/M/1/K with $c = 1$ and $K = 78$
requests, the latter derived from the worst-case in-flight envelope.

| Station | Role | $\mu$ (req/s) |
| --- | --- | --: |
| `EH`, `NH`, `RH`, `RB`, `UB` | handlers and broadcasters | 200.0 |
| `RP`, `UP`, `SP`, `MP`, `OP`, `WP` | processors | 24.1 |
| `CMR` | collection manager, reader | 200.0 |
| `CMW` | collection manager, writer | 21.8 |

`CMW` is the slowest station and therefore the binding one; the study's Components results
turn on it throughout.

The Deployment perspective resolves the same gateway onto three real hosts (a shared
gateway CPU `Proc_{GW}`, an SD read host and an SD write host) carrying four real tasks
(`TGT_{RH}`, `BRK`, `MDB_{r}`, `MDB_{w}`), plus two pseudo-hosts that close the model (a
peers reference source with think time $Z = 1.65$ s, and a network delay element at 20 ms
per hop). Its binding task is the SD writer `MDB_{w}`, and the shared CPU host carries a
separate resource-utilisation trigger because two CPU-bound tasks co-reside on it.

The Network perspective reads the federation as propagation plus transfer, where the
effective channel rate depends on the stationary-versus-mobile composition: 100 Mbps
all-stationary, about 67.5 Mbps at the 50/50 baseline, and 35 Mbps all-mobile.

## 6. Limits of the source material

- The utility function collapses latency, overhead and resource use into one weighted
  scalar, so a single number cannot say which sub-dimension degraded.
- The 25.15 % CPU figure is the only external calibration number. The per-process
  apportionment and the individual task demands are literature priors [7], [8], [9], not
  measurements, so the deployment model is structurally calibrated rather than empirically
  fitted.
- Reading $rsr$ and $asp$ as Availability is this study's lens, not the authors'
  vocabulary.
- The queueing structure is inferred from the published component and deployment figures
  without re-running the original experiments, so any reporting error in [1] is inherited.

---

## References

[1] C. Cabrera and S. Clarke, "A Self-Adaptive Service Discovery Model for Smart Cities,"
*IEEE Transactions on Services Computing*, 2019. doi: 10.1109/TSC.2019.2944356

[2] C. Cabrera, A. Palade, G. White, and S. Clarke, "The Right Service at the Right Place:
A Service Model for Smart Cities," in *2018 IEEE International Conference on Pervasive
Computing and Communications (PerCom)*, 2018. doi: 10.1109/PERCOM.2018.8444606

[3] L. Bass, P. Clements, and R. Kazman, *Software Architecture in Practice*, 3rd ed.
Addison-Wesley Professional, 2012.

[4] P. Runeson and M. Host, "Guidelines for Conducting and Reporting Case Study Research in
Software Engineering," *Empirical Software Engineering*, vol. 14, no. 2, pp. 131-164, 2009.
doi: 10.1007/s10664-008-9102-8

[5] C. B. Seaman, "Qualitative Methods in Empirical Studies of Software Engineering," *IEEE
Transactions on Software Engineering*, vol. 25, no. 4, pp. 557-572, 1999.
doi: 10.1109/32.799955

[6] H. V. Coombs, "Case Study Research Defined [White Paper]," Zenodo, 2022.
doi: 10.5281/zenodo.7604301

[7] A. Crape and L. Eeckhout, "A Rigorous Benchmarking and Performance Analysis Methodology
for Python Workloads," in *2020 IEEE International Symposium on Workload Characterization
(IISWC)*, 2020, pp. 83-93. doi: 10.1109/IISWC50251.2020.00017

[8] M. M. Eyada, W. Saber, M. M. El Genidy, and F. Amer, "Performance Evaluation of IoT Data
Management Using MongoDB Versus MySQL Databases in Different Cloud Environments," *IEEE
Access*, vol. 8, pp. 110656-110668, 2020. doi: 10.1109/ACCESS.2020.3002164

[9] C. Stanton, "A Comprehensive Raspberry Pi 3 Benchmark," Element14 Community, 2016.
