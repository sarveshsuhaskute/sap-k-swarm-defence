# Model Assumptions and Open-Source Justification

Every value in `sds/config.py` is **notional**. This table shows how each key value compares
with publicly reported figures, so the choices can be defended in reviews. Costs are converted
at roughly ₹85 per US dollar (1 lakh ≈ $1,200).

| Parameter | Model value | Open-source reference | Assessment |
|---|---|---|---|
| Kamikaze drone speed | 45 m/s (162 km/h) | Shahed-136 is about 180–185 km/h [1][2] | Slightly slow (conservative for the attacker) |
| Kamikaze drone cost | ₹20 lakh (about $24k) | Shahed-136 is commonly estimated at $20k–50k; leaked contract figures are higher [1][3] | Within range (low end) |
| Quadcopter speed | 15 m/s (54 km/h) | DJI Mavic 3 manages 15 m/s in normal mode and 21 m/s at most; loaded FPV strike drones fly at about 60–80 km/h [4][5] | Consistent |
| Decoy cost | ₹1 lakh (about $1.2k) | No reliable public figure found | Assumption; vary it in the report |
| Radar detection range (small drone) | 5 km × signature | DRDO D4: X-band radar, about 4 km for micro UAVs [6] | Consistent |
| Jammer range | 3 km | DRDO D4: RF detection and jamming up to about 3 km [6] | Consistent |
| Laser range | 1 km (scaled by visibility) | D4 laser: about 150 m–1.25 km [6]; DRDO Mk-II(A) 30 kW: 3.5–5 km [7] | Matches a D4-class laser; conservative against Mk-II(A) |
| Gun range | 1.5 km | Skynex 35 mm (AHEAD): up to about 4 km [8] | Conservative |
| Gun cost per burst | ₹0.5 lakh (about $600) | Roughly $4,600 per Skynex engagement (one unverified secondary report) [9] | Probably low; vary it in the report |
| Interceptor missile cost | ₹100 lakh (about $120k) | Coyote is about $125k (derived from a $75M / 600-unit contract); Tamir is $40k–50k; the Pentagon cites more than $100k per counter-drone shot [10][11] | Within range |
| Interceptor missile range | 0.5–6 km | Short-range interceptor class | Notional |
| Probe-reaction rates | real 0.80, decoy 0.15 | No public data | Key assumption, examined in `fig8_probe_reaction.png` and `fig9_mimic_decoys.png` |
| Probe knock-down | 0.3 x jamming susceptibility (quad 0.18, one-way 0.03, decoy 0.09) | No public data | A short jamming burst can bring a drone down; `run_probe_checks.py` shows SAP-K still beats greedy WTA with it switched off |
| Real-drone reaction latency | 0.3–1.3 s (sets the 1.2 s time-locked window) | Typical autopilot failsafe and operator response times; no single public figure | Assumption; widen the window to test sensitivity |

## Defence packages sized after real units

`sds/config.py` defines three packages (selectable in the dashboard and used in
`run_final_study.py`):

| Package | Missiles (ready / simultaneous) | Guns (number / range) | Jammer and laser | EO/IR | Basis |
|---|---|---|---|---|---|
| Conservative | 12 / 2 | 2 / 1.5 km | 2 jammer channels, 1 laser | none | Original notional set-up |
| Akash + L-70 + D4 | 12 / 4 | 4 / 3 km | 2 jammer channels, 1 laser | 2.5 km | An Akash battery has 4 launchers × 3 missiles, and its Rajendra radar guides up to 8 missiles, at most 2 per target [12]. Gun batteries have up to 4 guns [13]; L-70 range is about 4 km [14]. D4 provides jamming (about 3 km), a laser and EO/IR (2–3 km) [6] |
| Heavy | 24 / 8 | 4 / 3 km (more ammunition) | 4 jammer channels, 2 lasers | 2.5 km | QRSAM-scale launchers (6 missiles each) [15], plus 2 D4-class kits |

Reload stock, gun ammunition per engagement and firing doctrine are not public. They remain
assumptions, so the gun range is set below the reported maximum for small, low targets.

## Attacker behaviours

| Behaviour | Model | Why |
|---|---|---|
| Passive decoys | No manoeuvres; 0.02/s false manoeuvre detections | Cheapest decoy |
| Scripted decoys | Random jinks at a set rate (default 0.35/s) | The obvious counter to probing |
| Decoys that truly react | Probe-reaction rate 0.6, at real-drone latency | Needs onboard sensing, so a costlier decoy |
| Reactive decoys (`decoy_behaviour="reactive"`) | Respond to 70% of probes inside the latency window | The strongest decoy short of a real drone; SAP-4's target |
| Real drones also jink | Real drones' background manoeuvre rate raised to 0.35/s | An attacker hiding real drones among jinking decoys |
| Radar attack | Each real leak cuts radar range by 20% (down to 40% at worst) | Sensors are usually targeted first |

## Realistic environment (`environment="realistic"`)

| Effect | Model | Value | Why |
|---|---|---|---|
| Flight altitude | Uniform within a band per type | Quadcopter 30–120 m; kamikaze and decoy 60–300 m | Low-level approach to stay under radar coverage |
| Terrain masking | Detection rate × (1 − e^(−altitude / h)) | h = 40 m by default; swept from 1 to 150 m | Hills and clutter hide low flyers intermittently |
| Weaving approach | Sinusoidal heading offset that fades over the last 1.5 km | Up to 25°, 40 s period | Route planning around defences; makes time-to-impact estimates optimistic |
| Route turns | Extra manoeuvres of real drones | 0.01/s | Real drones are not perfectly steady, which makes the behavioural baseline harder |

## Kinematic response signature (SAP-4)

| Parameter | Value | Basis |
|---|---|---|
| Response feature | N(0, 1) for real drones, N(d′, 1) for decoys | A warhead-carrying drone is heavier and responds more sluggishly than a light decoy faking the response. The feature stands for, e.g., peak lateral acceleration or the response time constant from radar or EO tracking |
| d′ the defender assumes | 1.0 | Assumption |
| True d′ | 0–2.5, swept in `fig14_signature_separation.png` | No public data; the sweep shows where the method pays off |
| Cap on evidence | 20× odds per response | Keeps one noisy response from deciding a track |

## Keyed challenge, self-check and learned kill rates (SAP-K)

| Parameter | Value | Basis |
|---|---|---|
| Key directions | 4 | For example the bearing quadrant of a spoofed navigation offset. A track that closes a guidance loop corrects against the offset |
| Real drone matches the key, given it responds | 0.9 | Assumption; allows for tracking error in judging direction |
| Decoy matches the key | 0.25 (guessing) by default; 0.25–0.9 in the stress test | A decoy that only senses "a probe" cannot know the direction. Higher values model decoys with real navigation |
| Defender's model of a matched response | 0.72 real / 0.12 decoy | 0.8 × 0.9 for real drones; cautious for decoys (above the 0.02 a passive decoy gives) |
| Self-check | after 20 challenges, stop if observed − predicted response rate > max(0.15, 2σ) | Fixed before the final study |
| Learned kill rates | (kills + 10 × planned Pk) / (shots + 10) per effector | Kill assessments are already part of the kill chain (step 5) |
| Leak cost L (greedy WTA and VoI) | ₹1000 lakh per real drone that gets through | Notional value of the protected asset; only the ratio to shot costs matters |

**Parameter uncertainty.** `run_sapk_study.py` redraws the true values of package, swarm size
(80–360), decoy share (0.2–0.7), decoy behaviour, reaction rates (real 0.6–0.95, decoy
0.05–0.3), weather (0.5–1), classifier noise and radar range (±30%), kill probabilities and
service times (±25%) and magazines (±40%) in each of 500 worlds, while the defender's model
stays fixed. This tests the method under a misspecified model instead of at one notional point.

**How to use this in the report:** present the table, then show that the conclusions hold when
the uncertain values are varied (`fig4_sensitivity.png`, `fig8_probe_reaction.png`,
`fig9_mimic_decoys.png`). The claims are about *relative* performance between policies, not
about any real system's performance.

## Sources

1. [CSIS Missile Threat: Shahed-131 and 136](https://missilethreat.csis.org/missile/shahed-131-and-136/)
2. [MigFlug: HESA Shahed 136 specs](https://migflug.com/afterburner/aircraft/shahed-136/)
3. [The War Zone: What does a Shahed-136 really cost?](https://www.twz.com/news-features/what-does-a-shahed-136-really-cost)
4. [DJI Mavic 3 specifications](https://DJI.com/support/product/mavic-3)
5. [Kyiv Post: Ukrainian FPV drone speeds](https://www.kyivpost.com/amp/post/39057)
6. [Janes: DRDO–Adani partner to manufacture D4 C-UAS](https://www.janes.com/defence-news/news-detail/aero-india-2023-drdo-adani-partner-to-manufacture-d4-c-uas) and [DRDO D4 overview](https://vajiramandravi.com/current-affairs/what-is-d4-drone-system/)
7. [The Defense Post: India's 30 kW laser weapon](https://thedefensepost.com/2025/04/14/india-30kw-laser-weapon-drone/amp/)
8. [Army Recognition: Skynex deliveries](https://armyrecognition.com/archives/archives-land-defense/defense-news-army-2025/germany-completes-skynex-delivery-to-ukraine-to-counter-russian-drones-and-missiles)
9. [Warrior Maven: Skynex against drone swarms](https://warriormaven.com/news/russia-ukraine/ukraine-destroys-russian-drone-swarms-with-german-built-skynex)
10. [Task & Purpose: Counter-drone weapons cost](https://taskandpurpose.com/tech-tactics/counter-drone-weapons-cost/)
11. [Defense News: Drone-killing costs must come down](https://www.defensenews.com/unmanned/uas/2024/04/25/drone-killing-costs-must-come-down-says-pentagons-chief-weapons-buyer/)
12. [Wikipedia: Akash (missile)](https://en.wikipedia.org/wiki/Akash_(missile)) and [Army Technology: Akash](https://www.army-technology.com/projects/akashsurfacetoairmis/)
13. [Wikipedia: Skynex](https://en.wikipedia.org/wiki/Skynex) and [Army Recognition: Skynex configuration](https://www.armyrecognition.com/news/army-news/2026/rheinmetall-to-deliver-4-skynex-air-defense-systems-for-drone-and-rocket-protection)
14. [Swarajya: L-70 guns against drones](https://swarajyamag.com/amp/story/news-brief/l-70-guns-take-frontline-role-as-india-activates-aerial-shield-against-pakistani-drone-attacks) and [The Week: L-70 in May 2025](https://www.theweek.in/news/defence/2025/05/09/how-indias-upgraded-cold-war-era-guns-decimated-over-50-pakistani-drones-in-nights-ops.html)
15. [Janes: Indian Army orders QRSAM](https://janes.com/defence-news/aero-india-2023-indian-army-orders-qrsam-weapon-systems)
