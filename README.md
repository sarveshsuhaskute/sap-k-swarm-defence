# Simulation and Analysis of a Layered Air Defence System Against Low-Cost Drone Swarms

Evaluating kill-chain performance, interceptor allocation and cost-effectiveness, with a
proposed **saturation-adaptive active probing** method for telling real drones from decoys.

**Final method: SAP-K.** One saturation index decides both *whether* the defence can afford to
spend capacity on discrimination and *how* it spends capacity on engagement. Probes are
keyed, time-locked challenges that decoys cannot answer by guessing, and a per-raid self-check
switches probing off if decoys start answering anyway. SAP-K beats a standard greedy
weapon-target assignment baseline in all 8 test cases (0.85–7.08 real drones saved per attack,
p < 0.0001) and across 500 random parameter worlds (+1.42 ± 0.35). See "SAP-K, the final
method" below, and [docs/THEORY.md](docs/THEORY.md) for why SI = 1 is the switch point.

> All performance and cost values in this project are **notional** (assumed, order-of-magnitude
> values from open literature). Nothing here describes a real weapon system.

## What it does

A protected base sits at the centre of a 2D map. A swarm of drones (small quadcopters,
fast kamikaze drones and cheap decoys) attacks in waves. Four defence layers try to stop them:

| Layer | Range | Channels | Cost per shot (INR lakh) | Notes |
|---|---|---|---|---|
| Jammer (EW) | 3 km | 2 | 0.01 | Weak against autonomous drones; also used to **probe** |
| Missile | 0.5–6 km | 2 | 100 | 12 rounds, very effective, very expensive |
| Gun | 1.5 km | 2 | 0.5 | 40 bursts |
| Laser | 1 km | 1 | ~0 | Range and dwell time worsen in poor visibility |

Every drone passes through a **6-step kill chain**, and each step is measured separately:

1. **Detection:** radar picks it up (smaller drones are seen later)
2. **Tracking and classification:** firm track plus a noisy passive estimate of P(decoy)
3. **Decision:** command delay, then the allocation policy picks a weapon and a target
4. **Engagement:** the weapon is busy for its service time and uses ammunition
5. **Kill assessment:** the result is known after a delay, and misses return to the pool
6. **Leak:** a drone that reaches the base has got through

## The proposed method (the novelty)

1. **Active probing:** instead of only watching, the defence hits uncertain drones with its
   cheapest effector (a short jamming burst) and watches the response. Real drones tend to
   manoeuvre, while pre-programmed decoys tend not to. P(decoy) is updated with Bayes' rule.
   As in a real jamming burst, a probe can itself bring a drone down (0.3 times its jamming
   susceptibility: 0.18 for a quadcopter, 0.03 for a one-way attack drone, 0.09 for a decoy).
   With that effect switched off, SAP-K still leaks fewer real drones than greedy WTA in all 8
   test cases (0.6 to 6.7 per raid, p < 0.01; `run_probe_checks.py`).
2. **Saturation index (SI):** a live measure of how overloaded the defence is:

   `SI = expected real threats arriving in the next 60 s / expected kills the defence can still deliver in that window`

   Capacity is limited by channels, service time, the time a target spends inside each
   weapon's range, and remaining ammunition.
3. **Saturation-gated probing:** the SI decides how much probing the defence can afford.
   - **NORMAL** (SI < 1.0, spare capacity): probe every uncertain drone before spending expensive interceptors
   - **STRESS** (1.0 ≤ SI < 3.0, demand exceeds capacity): stop probing; keep holding likely
     decoys for the cheap inner layers
   - **COLLAPSE** (SI ≥ 3.0): no holding back, triage by threat, and missiles are allowed on more
     uncertain targets

   These thresholds were tuned on separate seeds (see "Saturation-gating study" below). The tuned
   switch point SI = 1 has a physical meaning: probe only while expected demand is below the
   defence's remaining capacity.
4. **Expected cost per real threat neutralised:** weapons are chosen by
   `cost / (kill probability × P(real))`, so the defence does not "save money" by shooting decoys.
5. **Time-locked challenge-response (SAP-2):** an attacker can defeat basic probing with decoys
   that jink at random times to fake a reaction. SAP-2 starts each probe at a random instant and
   only counts a manoeuvre that begins inside the 1.2 s latency window in which a real autopilot
   or operator responds. Timer-driven jinks rarely land in an unpredictable window. Tracks that
   are still ambiguous get a second challenge, but only while SI < 1.

## Results (100 drones, 50% decoys, 300 Monte Carlo runs per policy)

| Policy | Real drones leaked | Missiles on decoys | Correctly classified |
|---|---|---|---|
| Naive (first come, first served) | 9.37 | 6.50 | 69% |
| Threat-first | 5.97 | 1.51 | 69% |
| Cost-aware (baseline) | 5.91 | 8.30 | 69% |
| Proposed, probing switched off | 4.28 | 6.20 | 69% |
| Proposed, probing always on | 3.06 | 4.89 | 84% |
| **Proposed (SAP)** | **2.93** | 4.49 | **84%** |

- The proposed policy lets through **about half as many real drones** as the best baseline,
  and wastes about half as many missiles on decoys as the cost-aware baseline.
- In the saturation sweep (`results/fig2_saturation_sweep.png`), the proposed policy delays
  the collapse point. At 120 drones it leaks about 6.7 real drones, against about 12.3 for the
  baselines. Above about 200 drones every policy is overwhelmed and the curves converge.
- At 100 drones, gating adds little over "probing always on" (2.93 vs 3.06), because the
  defence is rarely saturated at that size. Its value shows once the attack exceeds capacity;
  see the paired study below.
- Threat-first wastes the fewest missiles on decoys only because it fires all its missiles
  early, at whatever is closest. It still leaks twice as many real drones.

Re-run `python run_experiments.py` to regenerate every number above.

## Saturation-gating study (`run_gating_study.py`)

**1. Threshold tuning.** 42 settings of the STRESS threshold, the COLLAPSE threshold and the
STRESS probe cap were each run 60 times at 5 swarm sizes (100–180). Tuning used seeds
100000 and up, so it never saw the evaluation attacks. The best setting was to **stop
probing entirely once SI ≥ 1.0**, with COLLAPSE at 3.0 (`results/fig6_threshold_tuning.png`).

**2. Paired test on separate seeds.** The tuned method and "probing always on" each faced the
same 1000 attacks at each size, so each pair of runs shares the same attack plan. The table
shows real drones saved per attack (`results/fig7_gating_paired.png`):

| Swarm size | Saved by gating (95% CI) | p-value | Proposed vs cost-aware baseline |
|---|---|---|---|
| 100 | 0.10 ± 0.08 | 0.009 | 3.0 vs 5.7 leaked |
| 120 | 0.88 ± 0.18 | < 0.0001 | 6.8 vs 12.5 |
| 140 | 1.35 ± 0.21 | < 0.0001 | 12.5 vs 17.9 |
| 160 | 1.27 ± 0.19 | < 0.0001 | 18.1 vs 21.6 |
| 180 | 1.09 ± 0.17 | < 0.0001 | 23.1 vs 24.7 |

Saturation gating gives a statistically significant benefit at every size, about 1 to 1.35
real drones saved per attack once the defence is saturated (120+ drones). The thresholds
before tuning (1.0 / 1.5, one probe allowed in STRESS) were also significant from 120 drones
up, but gained less.

**3. When does probing pay off?** The true probe-reaction rates of real drones and decoys
were varied, both with the defender assuming fixed rates (0.80 / 0.15) and with it knowing
the true rates (`results/fig8_probe_reaction.png`, 100 drones, 150 runs per cell, against
4.0 leaks with probing switched off):

- **Probing helps when real drones react clearly more often than decoys:** up to +2.1 drones
  saved when the rates are 0.9 against 0.05.
- **Probing hurts when decoys are built to imitate a reaction** (decoy reaction rate 0.45–0.6),
  costing up to about 0.9 drones per attack. This is the method's main weakness, and an
  attacker could exploit it.
- **The rule of thumb:** probing pays off when the reaction-rate gap is about 0.3 or more.
- **A finding to investigate:** with weak separation, the defender that assumes fixed rates
  (and is overconfident) sometimes does better than the one that knows the truth. It ignores
  more likely decoys and so frees up capacity.

## Mimic-decoy study (`run_mimic_study.py`)

Decoys are either **passive** or **scripted**: they jink at random times (0.35 per second by
default) to imitate a reaction. Every method faced the same 500 attacks per point. SAP-2's
parameters were fixed from the latency model before this study, not tuned on it
(`results/fig9_mimic_decoys.png`).

Real drones that got through:

| Decoys | Swarm | Cost-aware | No probing | Basic probing (SAP) | **SAP-2** |
|---|---|---|---|---|---|
| Passive | 100 | 5.82 | 4.24 | 2.95 | **1.94** |
| Passive | 120 | 12.41 | 9.46 | 6.77 | **5.85** |
| Scripted | 100 | 5.82 | 4.24 | 4.86 | **3.38** |
| Scripted | 120 | 12.41 | 9.46 | 9.91 | **8.14** |

- **Scripted decoys break basic probing.** With mimic decoys, basic SAP does *worse* than not
  probing at all (−0.2 to −0.6 drones at 80–120 drones, significant). That confirms the
  weakness the earlier reaction study found.
- **SAP-2 fixes it.** It beats basic SAP at every size with both kinds of decoy:
  - scripted decoys: **0.36–1.78** real drones saved per attack (p < 0.0001)
  - passive decoys: **0.32–1.01** saved (p < 0.0001)
  
  It also beats no probing against scripted decoys (0.17–1.55 saved).
- **Classification accuracy** at 100 drones:
  - passive decoys: 84% for SAP, 90% for SAP-2
  - scripted decoys: 62% for SAP, 74% for SAP-2
- **The second challenge** matters most at moderate load. It saves 0.80 drones at 100 drones
  with passive decoys. Above 120 drones the defence is rarely below SI = 1, so it seldom triggers.
- **Limit (jink-rate sweep):** SAP-2 beats no probing up to about 0.5 jinks per second. Decoys
  that manoeuvre almost constantly (0.8+ per second) defeat every form of probing. Such decoys
  would be conspicuous, though, and spotting constant manoeuvring outside a probe is a candidate
  next feature.

## SAP-3 and the final study (`run_final_study.py`)

**SAP-3 (behavioural-baseline challenge-response).** Between probes, the defender counts each
track's own manoeuvres. A probe response is scored against that track's baseline, and the
baseline is evidence in its own right. Three safeguards keep it robust:
- **Raid-level tactic estimate:** a per-raid estimate of how much more sensor-flagged decoys jink
  than sensor-flagged real drones. It only counts above a significance margin.
- **Bounded evidence:** behaviour can shift the odds by at most 20×, so it can never by itself
  stop a track being engaged.
- **Safe fallback:** if nothing in the raid looks decoy-specific, SAP-3 is exactly SAP-2.

**Three defence packages** sized from public unit data (see `docs/ASSUMPTIONS.md`): the
conservative package, an Akash battery + 4 × 40 mm guns + a D4 kit with EO/IR fusion, and a
QRSAM-scale heavy package. Each was run 200 times on paired attacks
(`results/fig10_packages.png`). Real drones that got through:

| Package | Swarm | Decoys | Cost-aware | SAP | SAP-2 | **SAP-3** |
|---|---|---|---|---|---|---|
| Conservative | 140 | passive | 17.86 | 12.20 | 11.20 | **11.20** |
| Conservative | 140 | jinking | 17.86 | 15.40 | 13.92 | **7.02** |
| Akash + L-70 + D4 | 160 | passive | 16.29 | 3.70 | 2.96 | **3.12** |
| Akash + L-70 + D4 | 160 | jinking | 16.29 | 6.90 | 5.56 | **1.18** |
| Akash + L-70 + D4 | 220 | jinking | 27.74 | 21.83 | 20.10 | **8.85** |
| Heavy | 300 | passive | 32.38 | 9.08 | 7.23 | **6.89** |
| Heavy | 300 | jinking | 32.38 | 15.81 | 13.06 | **1.86** |

- **Jinking decoys:** SAP-3 saves 1.3–11.3 real drones per attack against SAP-2 (p < 0.0001
  in every package).
- **Passive decoys:** SAP-3 is never significantly worse than SAP-2. It's identical in the
  conservative package, and within ±0.34 (not significant) in the others.
- **The decoy-design dilemma** (`fig11_dilemma.png`): SAP-3 beats no probing at every jink
  rate from 0 to 1.6 per second. Basic SAP and SAP-2 both lose to no probing once decoys jink
  hard. A cheap decoy has no safe design.
- **Adaptive attackers** (`fig12_adaptive_attackers.png`, Akash package, 160 drones):

  | Attack | SAP-2 | SAP-3 |
  |---|---|---|
  | Radar degraded by every real leak | 5.56 | **1.18** |
  | Real drones also jink, to hide among the decoys | 5.56 | 5.50 (falls back safely) |
  | Decoys that truly react to probes (0.6) | 4.86 | 4.54 (not significant) |

  The last case is the remaining weakness, but such decoys need onboard sensing and logic,
  which raises their cost.
- **About an earlier bug:** the first SAP-3 version wrote off jinking *real* drones as decoys
  (38.8 leaked). The differential tactic estimate, the significance margin and the bounded
  evidence fixed this, and a regression test now guards it.

## Realistic environment and SAP-4 (`run_realism_study.py`)

The realistic environment adds altitude bands, terrain masking of low flyers, weaving approach
paths and route turns. It is opt-in (`environment="realistic"`), so earlier results reproduce
exactly. **SAP-4** adds a *kinematic response signature*: besides whether a track responds, it
scores how it responds. Reactive decoys are the hardest case: they sense the probe and respond
inside the real-drone latency window. 200 paired attacks per point
(`results/fig13_realistic_packages.png`, `fig14_signature_separation.png`).

Real drones that got through (Akash + L-70 + D4 package, 160 drones, realistic environment):

| Decoys | Cost-aware | SAP-2 | SAP-3 | **SAP-4** |
|---|---|---|---|---|
| Passive | 15.75 | 3.24 | 3.42 | 3.40 |
| Scripted | 15.75 | 5.22 | 1.06 | **0.90** |
| Reactive | 15.75 | 7.90 | 8.04 | **7.05** |

- **Reactive decoys:** SAP-4 saves about 1 real drone per attack over SAP-3 (0.99 at 160
  drones, 1.06 at 220, p < 0.0001) and 0.85–1.18 over SAP-2. This is a modest but significant
  gain on the hardest decoy.
- **It depends on how different the responses really are** (`fig14_signature_separation.png`,
  defender assuming d' = 1):

  | True d' | 0 | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 |
  |---|---|---|---|---|---|---|
  | SAP-3 minus SAP-4 (drones saved) | −0.61 | +0.23 | +0.99 | +1.34 | +2.22 | +2.94 |
  | p-value | 0.009 | 0.28 | < 0.0001 | < 0.0001 | < 0.0001 | < 0.0001 |

  If decoys are kinematically **identical** to real drones (d' = 0) SAP-4 is slightly *worse*,
  because it acts on a difference that isn't there. It breaks even near d' = 0.5.
- **Passive and scripted decoys:** no significant change from SAP-3 (one marginal case at 220
  drones, p = 0.03).
- **Terrain masking had almost no effect on outcomes.** Raising the masking height from 1 to
  150 m moved mean detection time only from 79.3 s to 80.9 s, and leaks did not change
  meaningfully. At these ranges the radar's repeated detection chances overcome intermittent
  hiding. So the realistic environment is a robustness check, not a source of large changes.
  Stronger masking (a ridge line that blocks whole approach sectors) is not modelled.
- **Limitation:** SAP-4's gain rests on an assumed kinematic separation. No public data exists for
  it, so the d' sweep above is the honest way to present it.

## Strong baselines (`run_baseline_study.py`)

A reviewer would ask whether the probing layer still helps on a standard engagement rule, and
whether a decision-theoretic prober would do as well. Two baselines were added:

- **Greedy WTA:** greedy maximum marginal return weapon-target assignment (den Broeder et al.
  1959), with `gain = P(real) × Pk × leak cost − shot cost`. It is much stronger than the
  cost-aware baseline (9.54 vs 17.86 leaked at 140 drones).
- **Myopic value of information (VoI):** probe when the expected saving in money and leaks beats
  the probe's cost. A **shadow-priced** version also charges channel time at the LP price
  from the SI (zero below SI = 1, see `docs/THEORY.md`).

200 paired attacks per cell (`results/fig15_strong_baselines.png`):

- **The SAP-3 probing layer on top of greedy WTA beats greedy WTA in all 7 cases**
  (+0.68 to +3.61 real drones saved per attack, all p ≤ 0.0013).
- **SAP-2 probing on WTA loses against scripted decoys** (−0.68 to −0.98). That shows again why the
  behavioural baseline is needed.
- **Myopic VoI almost never probes.** A gun burst on a decoy costs ₹0.5 lakh, so in money terms
  discrimination looks worthless. Its real value is capacity (magazine and channel time for
  the rest of the raid), which a one-window price cannot see.
- **The hard SI gate beats the shadow-priced VoI rule** in 6 of 7 cases.
- **Neither engagement rule dominates:** WTA wins under heavy saturation, cost-based engagement
  wins when there is spare capacity. That led to SI-adaptive engagement in SAP-K.

## SAP-K, the final method (`run_sapk_study.py`)

SAP-K adds four parts to SAP-3:

1. **Keyed challenge.** Each probe also carries a random direction (for example the bearing of
   a spoofed navigation offset). Only a response that starts inside the 1.2 s latency window
   *and* goes the right way counts. A decoy that only senses "I am being probed" matches by
   chance (1 in 4), so to pass it needs real-drone-grade navigation, which raises its cost.
2. **Self-check.** During the raid, the defence compares how often probed tracks respond with
   how often its model predicts. If decoys answer more than predicted (they can read the key),
   probing stops for the rest of the raid. No ground truth is needed.
3. **SI-governed engagement.** While SI < 1 the defence uses cost-based engagement (save
   missiles, defer to cheap layers). Once SI ≥ 1 it switches to greedy WTA (maximise real kills now).
4. **Self-correcting SI.** The SI's capacity uses kill rates learned from this raid's kill
   assessments, so a defence whose weapons do worse than planned notices that it is saturated.

**Real drones leaked**, 200 paired attacks per cell (`results/fig16_sapk.png`); C = conservative,
A = Akash + L-70 + D4, H = heavy package:

| Case | Cost-aware | Greedy WTA | SAP-3 | **SAP-K** | Saved vs WTA (p) |
|---|---|---|---|---|---|
| C-100 passive | 5.89 | 3.93 | 1.90 | 2.24 | +1.69 (<0.0001) |
| C-140 passive | 17.86 | 9.54 | 11.20 | **8.24** | +1.30 (<0.0001) |
| C-140 scripted | 17.86 | 9.54 | 7.02 | **4.97** | +4.57 (<0.0001) |
| A-160 passive | 16.29 | 4.45 | 3.12 | **2.70** | +1.75 (<0.0001) |
| A-160 scripted | 16.29 | 4.45 | 1.18 | **0.86** | +3.60 (<0.0001) |
| A-160 reactive | 16.29 | 4.45 | 7.90 | **3.60** | +0.85 (<0.0001) |
| A-220 reactive | 27.74 | 12.66 | 22.86 | **11.34** | +1.33 (<0.0001) |
| H-300 scripted | 32.38 | 8.80 | 1.86 | **1.72** | +7.08 (<0.0001) |

- **One case where an earlier version is better:** at C-100 passive, SAP-3 leaks slightly less
  (1.90 vs 2.24, p = 0.017), because the keyed challenge is a little less sensitive to real
  drones. SAP-K beats SAP-3 in 6 of the other 7 cases (and ties at H-300).
- **Reactive decoys, the old weakness, are fixed:** at A-220, SAP-3 leaks 22.86 and SAP-K 11.34.
  SAP-K now beats no-probing WTA against reactive decoys.
- **Ablations** (remove one part, paired):

  | Part removed | Where it matters | Drones saved by keeping it |
  |---|---|---|
  | Keyed challenge | reactive decoys | +0.65 (A-160, p = 0.0002); small cost vs passive at C-140 (−0.43, p = 0.02) |
  | Behavioural baseline | scripted decoys | +2.54 to +7.28 (p < 0.0001) |
  | Self-check | decoys that read the key | +0.41 at match 0.7, +0.86 at 0.9 (p ≤ 0.0002); no cost otherwise |
  | Probe gating | heavy saturation | +0.98 (A-220, p < 0.0001), +0.40 (C-140, p = 0.04); not significant elsewhere |
  | SI-adaptive engagement | saturated raids | +4.28 to +6.50 (p < 0.0001) |
  | Learned kill rates | uncertain weapon performance | +0.46 ± 0.19 over 500 random worlds (z = 4.8); not significant in the fixed cases |

- **Decoys that read the key** (`fig16_sapk.png`, right): without the self-check SAP-K loses its
  advantage over greedy WTA once decoys match the key about 55% of the time (4.42 against 4.45
  leaked) and is worse than it at 70% and above. With it, SAP-K is never significantly worse
  than greedy WTA at any match rate, and better at 0.25–0.4.
- **Parameter uncertainty** (`fig17_parameter_uncertainty.png`): 500 random worlds, each
  redrawing package, swarm size (80–360), decoy share (0.2–0.7), decoy behaviour, true reaction
  rates, weather, classifier noise, radar range, kill probabilities, service times and
  magazines (±25–40%). The defender's model stays fixed, so it is misspecified in every world.
  - SAP-K saves **+1.42 ± 0.35** real drones per attack against greedy WTA, and is at least as
    good in **69%** of worlds (scripted 86%, passive 71%, reactive 51%).
  - The gain grows with the true reaction-rate gap (+0.99 at 0.3–0.5, +2.04 at 0.7–0.9).
  - It is smaller with few decoys (+0.78 at 20–30% decoys vs +1.86 at 50–60%).
  - The worst worlds are heavily saturated raids with only 22–34% decoys, where SAP-K loses up
    to 10 drones: with few decoys, discrimination is not worth its capacity.
  - Against reactive decoys SAP-K only breaks even on average (−0.02). This is the remaining limit.

## Deep RL baseline, global sensitivity and tooling

**Deep reinforcement learning (`run_drl.py`, `sds/rl_env.py`).** The simulator is wrapped as a
[Gymnasium](https://gymnasium.farama.org/) environment. At each decision the agent sees the 48 most urgent
reachable tracks and chooses a track and an effector type, or passes. Reward: +1 per real kill,
-1 per real leak, a small shot-cost penalty. A maskable PPO agent (Stable-Baselines3 /
sb3-contrib) is first trained to imitate the learned priority policy, then improved with 3
million PPO decisions. The checkpoint with the fewest leaks on separate validation seeds is kept.

- **The first attempt failed, and why matters.** Without imitation, and with only "cheapest" or
  "strongest" as effector choices, it never learned (`results/drl_attempt1_no_imitation.log`).
  That action space could not even express "use the gun".
- **The final agent is the strongest baseline.** PPO improved on imitation (validation leaks
  7.16 → 5.31), and the agent beats the learned priority policy in 6 of 8 test cases.
- **SAP-K beats it in 6 of 8 cases** (+0.73 to +6.05 real drones per raid, Holm p ≤ 2e-4).
  **The other two are statistical ties** (C-140 passive +0.24, A-160 reactive −0.17). These are
  the cases where discrimination adds least, so engagement quality decides.
- **Negative result:** using the agent as SAP-K's saturated-mode engagement rule did not help. It
  was significantly worse in five of the eight cases (16.75 against 11.34 leaks at A-220 R) and
  level in the other three. The agent was trained without probing and doesn't transfer. Joint
  training is future work (`run_probe_checks.py`, `results/check_contrasts.csv`).

**Global sensitivity (`run_sobol.py`, SALib).** Sobol indices of SAP-K's advantage over greedy
WTA across 1408 parameter points:

- The advantage averages **+3.23 drones per raid** and is non-negative at **88%** of points.
- Total indices: swarm size 0.79, decoy share 0.70, magazine depth 0.45, classifier noise 0.35,
  kill probability 0.32. The true response rates matter little (≤ 0.11).
- First-order indices sum to only 0.57. Most of the effect comes from the **interaction** of load
  and decoy share, the two things the saturation index combines.

**Non-parametric checks.** Wilcoxon signed-rank tests give the same conclusions as the paired
t-tests (largest p = 2.3e-4 against the non-learning baselines and the learned policy).

**Tooling.**
- GitHub Actions CI runs `ruff` and `pytest` on every push (`.github/workflows/ci.yml`).
- `pyproject.toml` holds the lint and test configuration, and `CITATION.cff` makes the
  repository citable.
- `requirements-rl.txt` lists the extra packages for the RL and Sobol studies.
- The simulator now has a step-wise interface (`advance_world`, `finished`, `finish`). All
  earlier results reproduce bit for bit.

## 3D engagement view

The dashboard's **3D engagement** tab, and `python export_3d.py`, show the attack in an interactive
Three.js scene with two visual modes.

**Realistic** (default):

- **True scale** (on by default): life-size drones, missiles and trees at real altitudes.
  Turn it off to enlarge drones with distance and exaggerate altitude ×3.
- **Environment:**
  - A physically based daylight sky with sun, haze, sky lighting and a drifting cumulus layer.
  - Hills and ridgelines generated from noise and coloured by height and slope (grass, dry
    ground, fields, rock), with ground detail at three scales.
  - About 23,000 life-size trees in forest patches, a lake with rippling water, and real-time
    shadows.
- **Base:** laid out like a real military airfield, all life-size:
  - A 2.7 km × 45 m runway with standard markings (threshold piano keys, runway numbers 09/27,
    touchdown-zone bars, aiming points, centreline, chevron blast pads), and a full-length
    parallel taxiway with link taxiways.
  - Two dispersal areas of hardened aircraft shelters, with fighters in the open ones.
  - An operations apron with parked fighters and a transport, a control tower and two
    maintenance hangars.
  - An earth-covered command bunker as the protected asset.
  - Technical and domestic areas (barracks, mess, headquarters, trees), a bunded fuel farm and a
    double-fenced munitions area with earth-covered igloos.
  - A perimeter fence and road, and a main gate.
- **Weapons:** life-size launcher trucks in U-shaped earth berms, twin 40-mm mounts in circular
  revetments, the laser container behind sandbags, the jamming masts, and a rotating radar
  array on an earth mound.
- **Drones:** Shahed-style delta-wing attack drones (decoys use the same airframe, as real
  decoys do) and quadcopters with spinning rotors.
- **Effects:**
  - Missiles with exhaust flames and lingering smoke trails.
  - 40-mm proximity-fused airbursts (flash, then a dark flak puff) with tracers.
  - A near-invisible laser beam with a hot spot on the target.
  - Fireballs that light the terrain, then a burning wreck falling with a smoke trail,
    debris and rising smoke.
  - Drones bank into their turns.
- **Classification:** a small marker above each drone carries the defender's colour code
  (real / uncertain / decoy, or the ground truth).

**Tactical** keeps the original analysis display: dark terrain wireframe, glowing drones
coloured by belief, range shells, radar sweep, probe pulses and probed-track rings.

**Cameras:** Overview, Low, Top, **Base** (an oblique view of the airfield), Follow (the swarm),
and **Chase**, which rides behind the
attack drone nearest the base and moves on when it is destroyed. The HUD shows the saturation
index and mode, the kill-chain counts and a live event log.

Rendering uses 4× multisampling and adapts its resolution to keep the frame rate up on slower
machines (about 90 fps on an Apple M3 Pro with every effect on). Altitude, terrain and
scenery are display-only, because the model is 2D. `export_3d.py` writes a
single HTML file for presentations; it needs internet to load Three.js.
## Project layout

```
sds/
  config.py        notional drone, effector, sensor and scenario parameters
  entities.py      drones, effector channels, Bayesian belief updates
  saturation.py    saturation index and mode switching (novelty 2)
  simulation.py    time-stepped engine and the 6-step kill chain
  policies.py      baselines (naive, threat, cost-aware, greedy WTA, VoI) and SAP to SAP-K (+ ablations)
  metrics.py       per-run metrics, including per-step kill-chain timings
  experiments.py   Monte Carlo runner, sweeps, sensitivity analysis and paired tests
  viewer3d.py      detailed run recorder and 3D view builder
  baselines.py     exact WTA (Hungarian), CRIDAA-style criticality assignment, learned priority policy
  rl_env.py        Gymnasium environment and the trained deep-RL (maskable PPO) policy
  viewer3d.html    Three.js engagement view template
run_experiments.py produces the main tables and figures in results/
run_gating_study.py threshold tuning, paired gating test, probe-reaction study
run_mimic_study.py  time-locked challenge-response vs mimic decoys
run_final_study.py  defence packages, decoy-design dilemma, adaptive attackers (SAP-3)
run_realism_study.py realistic environment, reactive decoys, SAP-4
run_baseline_study.py greedy WTA and value-of-information baselines
run_sapk_study.py  SAP-K: strong baselines, ablations, key-reading test, parameter uncertainty
export_3d.py       writes a standalone 3D engagement HTML file
app.py             interactive Streamlit dashboard (dark theme in .streamlit/)
tests/             unit and behaviour tests
docs/              sourced assumptions and theory (SI = 1)
```

## How to run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -q                      # tests
python run_experiments.py --quick        # fast check (~30 s)
python run_experiments.py                # full experiments (~4 min)
python run_gating_study.py               # gating and probe-reaction studies (~30 min)
python run_mimic_study.py                # mimic-decoy study (~15 min)
python run_final_study.py                # packages, dilemma, adaptive attackers (~25 min)
python run_baseline_study.py             # greedy WTA and VoI baselines (~10 min)
python run_sapk_study.py                 # final SAP-K study (~25 min)
python run_journal_checks.py             # SI validation, setting sensitivity, timing, Holm (~20 min)
python run_probe_checks.py               # probe knock-down effect and RL-in-saturation checks (~5 min)
python paper_figures/make_figures.py     # the paper's figures and tables from results/
python run_access_study.py               # modern baselines: exact WTA, CRIDAA-style, learned (~20 min)
pip install -r requirements-rl.txt       # extras for the next two
python run_drl.py                        # deep RL baseline: imitation + PPO, then paired test (~35 min)
python run_sobol.py                      # Sobol global sensitivity and Wilcoxon checks (~25 min)
python export_3d.py                      # standalone 3D view -> results/engagement_3d.html
streamlit run app.py                     # dashboard
```

## Outputs in `results/`

| File | Contents |
|---|---|
| `fig1_policy_comparison.png` | Leaks, missiles wasted on decoys, cost per real kill |
| `fig2_saturation_sweep.png` | Saturation point, peak SI, cost-exchange ratio vs swarm size |
| `fig3_decoy_sweep.png` | Effect of the decoy share |
| `fig4_sensitivity.png` | Tornado chart: which variable matters most |
| `fig5_si_timeline.png` | Saturation index and mode changes during one attack |
| `fig6_threshold_tuning.png` | Threshold tuning grid (tuning seeds) |
| `fig7_gating_paired.png` | Paired benefit of gating vs probing always on (1000 attacks per size) |
| `fig8_probe_reaction.png` | When probing pays off, by true reaction rates |
| `fig10_packages.png`, `fig11_dilemma.png`, `fig12_adaptive_attackers.png` | Final study: real-unit packages, decoy-design dilemma, adaptive attackers |
| `fig9_mimic_decoys.png` | SAP-2 vs basic probing against passive and scripted (mimic) decoys |
| `fig13_realistic_packages.png`, `fig14_signature_separation.png` | Realistic environment and SAP-4 |
| `fig15_strong_baselines.png` | Probing layers on a greedy WTA engagement layer |
| `fig16_sapk.png` | SAP-K against strong baselines, and decoys that read the key |
| `fig17_parameter_uncertainty.png` | SAP-K vs greedy WTA over 500 random parameter worlds |
| `fig18_si_validation.png` | Share of real drones leaked against the peak SI of the raid |
| `journal_*.csv` | SI validation, SAP-K setting sensitivity, decision time, Holm-corrected contrasts |
| `check_*.csv`, `check_study.log` | Probe knock-down effect switched off, and the deep RL agent as the saturated-mode rule |
| `engagement_3d.html` | Standalone 3D engagement view |
| `policy_comparison.csv`, `kill_chain_steps.csv`, `saturation_sweep.csv`, `decoy_sweep.csv`, `sensitivity.csv` | The underlying numbers (mean and 95% CI) |
