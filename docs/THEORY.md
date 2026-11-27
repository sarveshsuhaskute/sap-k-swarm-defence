# Why the probing switch sits at SI = 1

This note explains why the saturation index threshold of 1 is not just a tuned number. It
follows from a fluid linear-programming model of the defence over the SI look-ahead window. It
also explains what the model does not cover, and why a myopic value-of-information rule probes
too little.

## 1. Fluid model of one look-ahead window

Within a window of length W (60 s in the simulator):

- channels of type k (missile, gun, laser, jammer) offer at most `C_k` channel-seconds. This is
  the channel count times the time a target spends inside that weapon's envelope, capped by
  the remaining ammunition (`C_k = n_k · min(W, T_k^env)` in time, or fewer if the magazine
  binds).
- track j is real with probability `π_j = 1 − P(decoy)_j`.
- one channel-second of type k spent engaging track j yields `π_j · Pk_k / τ_k` expected real
  kills, where `τ_k` is the service time.
- `x_jk ≥ 0` is the channel time of type k spent engaging j, and `y_j ≥ 0` is the channel time
  spent probing j (jammer channels only).

The defender maximises expected real kills, valued at the leak cost L:

```
maximise    Σ_j Σ_k  L · π_j · (Pk_k / τ_k) · x_jk
subject to  Σ_j x_jk + [k = jammer] Σ_j y_j  ≤  C_k        for every k     (dual λ_k ≥ 0)
            Σ_k (Pk_k / τ_k) · x_jk  ≤  1                   for every j     (at most one kill)
            x, y ≥ 0
```

## 2. Proposition 1: the price of channel time switches on at SI = 1

Let `D = Σ_j π_j` be the expected number of real threats in the window. The capacity in kills
is `K = Σ_k (Pk_k / τ_k) · C_k`, which is exactly the denominator of the saturation index, so
`SI = D / K`.

- **If SI < 1**, the defence can (in the fluid limit) cover every real threat and still have
  channel time left over. At the optimum every capacity constraint can be left slack, so by
  complementary slackness `λ_k = 0`. **Channel time has no opportunity cost**: a probe is worth
  doing whenever its information value is positive.
- **If SI ≥ 1**, demand meets or exceeds capacity, so at least one capacity constraint binds and
  its dual `λ_k` is positive. One extra channel-second of type k is worth
  `λ_k = L · π̄ · Pk_k / τ_k`, the real kills it would otherwise deliver. A probe of length `τ_p`
  now has an opportunity cost of `λ · τ_p`.

So SI = 1 is the point at which the shadow price of channel time changes from zero to positive.
The threshold tuning on held-out seeds (`run_gating_study.py`) found the same switch point
independently: stop probing once SI ≥ 1.

## 3. Proposition 2: when a probe still pays under saturation

Under saturation a probe pays only if the engagement time it saves on decoys exceeds the time
it costs. Suppose the probe changes the engage decision for a decoy with probability Δ, and
that engaging a decoy wastes `τ_e / Pk_e` channel-seconds per expected kill. Then a probe on a
track with decoy probability p pays (ignoring money) only when

```
τ_p  <  p · Δ · τ_e / Pk_e
```

With the simulator's values (`τ_p` = 1.5 s, gun `τ_e / Pk` ≈ 6.7 s, p ≈ 0.5) this needs Δ > 0.45,
a probe that is decisive almost half the time. A probe also delays the engagement of the track
being probed and uses up part of its time in the envelope, which the fluid model leaves out.
This is consistent with the tuned STRESS probe cap of zero, but it is a condition on the
parameters, not a theorem: a defence with much faster probes or slower weapons could gain from
probing above SI = 1.

## 4. What the model leaves out, and the negative result it predicts

The LP covers one window. It ignores two inter-temporal effects:

1. **Magazine depth.** A missile spent on a decoy now is missing for later waves, even if the
   window itself is not saturated.
2. **Later waves.** Channel time freed now matters when the next wave arrives.

Below SI = 1 the window LP prices channel time at zero, so a myopic VoI rule only sees the money
saved on the current shot. In money terms, a gun burst on a decoy costs ₹0.5 lakh, which is
almost nothing next to the leak cost. That is why:

- the **myopic VoI baseline** (`voi`) almost never probes, and
- the **shadow-priced VoI rule** (`sap_price`, `wta_price`), which is the literal LP reading,
  probes far less than the hard SI gate and does worse in the baseline study (see the README).

The value of discrimination below saturation is therefore mainly **inter-temporal**. It saves
magazine and channel time for the rest of the raid. The hard SI gate captures this by probing
freely whenever the window is not saturated. A dynamic programme over the whole raid, rather
than one window, would be needed to price it exactly. That is left as future work.

## 5. Value of information is never negative

For a concave loss such as `min(c, (1 − p) L)`, the posterior after a probe is a martingale,
so by Jensen's inequality `E[loss(posterior)] ≤ loss(prior)`. A probe therefore never has
negative information value. Its net value can still be negative once its time is priced.
`tests/test_simulation.py::test_probe_value_is_never_negative` checks this numerically.

## 6. The same price explains SI-adaptive engagement (SAP-K)

The dual price also says *how* to engage, not just whether to probe:

- **SI < 1, λ = 0:** channel time is free, so every real threat can be covered, and the only
  thing left to optimise is money. Cost-based engagement (cheapest effective weapon, defer to
  cheap inner layers, keep missiles back) is the right objective.
- **SI ≥ 1, λ > 0:** channel time is the binding resource. Each channel-second should go where
  it buys the most expected real kills, which is what greedy maximum-marginal-return WTA does.
  Deferring to save money now costs kills.

SAP-K therefore switches its engagement rule at the same SI = 1 point where probing stops. In
the final study, removing this switch costs 4.3–6.5 real drones per attack in saturated raids
(`run_sapk_study.py`, ablation "without adaptive engagement").

The SI is only as good as its capacity estimate. SAP-K replaces the planned kill probabilities
with ones learned from this raid's kill assessments, so if the weapons do worse than planned,
the SI rises and the switch happens on time. Over 500 random parameter worlds this saves
0.46 ± 0.19 real drones per attack.
