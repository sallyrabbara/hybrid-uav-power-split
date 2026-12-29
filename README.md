# Hybrid-electric turbojet UAV: power-split optimisation

[![checks](https://github.com/sallyrabbara/hybrid-uav-power-split/actions/workflows/checks.yml/badge.svg)](https://github.com/sallyrabbara/hybrid-uav-power-split/actions/workflows/checks.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

Mission-level power-split model for a parallel hybrid-electric micro-turbojet
UAV, extending my B.Sc. thesis (*Analytical Optimization of Power Split in a
Hybrid-Electric Turbojet UAV*, Warsaw University of Technology, 2026) with the
one thing that work deliberately scoped out: **the mass of the battery that
buys the fuel saving.**

The thesis reports a 42.4% reduction in mission fuel. That number is correct
for its own assumptions, and this repository reproduces it exactly. The
question it could not answer, by construction, is whether the aircraft got
lighter.

## Result

**It didn't.** At the thesis operating point, the hybrid saves 4.26 kg of fuel
and carries 8.04 kg of battery to do it:

| | |
|---|---|
| Baseline fuel (pure turbojet) | 10.06 kg |
| Hybrid fuel | 5.80 kg |
| Fuel saved | **4.26 kg** (42.4%) |
| Battery energy drawn | 1609 Wh |
| Installed pack (incl. 20% reserve, 250 Wh/kg) | **8.04 kg** |
| **Net change in consumable mass** | **+3.78 kg** |

On the 20–25 kg MTOW platform the thesis assumes (§4.8.3) that is roughly
15–19% of take-off mass, spent to
save 4.26 kg of fuel. The fuel saving is real; the aircraft is heavier.

This is not a refutation of the thesis. The thesis states the exclusion
explicitly in its model scope ("Propulsion Mass Isolation") and lists the
weight closure first among its own limitations. This repository is that
limitation, closed.

> **Read this number with its margin attached.** The +3.78 kg holds at the
> thesis's own TSFC table, which is low in absolute terms. Substituting
> measured part-load values from two real micro-turbojets narrows it to
> between +3.0 and +1.7 kg. The sign does not flip — that needs a loiter
> TSFC of 0.43 kg/(N·h), above anything measured here — so the conclusion
> holds, with less room than the headline suggests. See
> [Validation](#validation-against-hardware-and-the-literature).

## Break-even: how good does the battery have to be?

**It depends on what the motor drives, not on the cell.** That is the answer,
and the rest of this section earns it:

| layout | break-even at loiter |
|---|---|
| **A — motor on the turbojet spool** | **1650–2970 Wh/kg**, beyond any foreseeable cell |
| **B — motor drives its own propeller**, η≈75% | **566 Wh/kg**, within reach of projected solid-state |
| Idealised limiting case, no propulsive loss | 424 Wh/kg |

The idealised figure is derived first below because it is the simplest and
because the other two are corrections to it. It is **not** the result: treat
it as the best case the physics permits, not the expected one.

### The idealised case: no propulsive loss

Setting the derivative of (fuel + battery) mass with respect to electric share
to zero gives a closed-form condition:

```
rho_min,i = V / (eta_motor * usable_fraction * TSFC_i)
```

Below that cell specific energy, every gram of battery saves less than a gram
of fuel, and the optimiser correctly drives the electric share to zero:

| phase | TSFC [kg/(N·h)] | break-even cell energy |
|---|---|---|
| Loiter | 0.18 | **424 Wh/kg** |
| Cruise | 0.14 | 546 Wh/kg |
| Takeoff | 0.13 | 588 Wh/kg |
| Climb | 0.12 | 637 Wh/kg |

At 250 Wh/kg — current high-discharge Li-Po — no phase is worth electrifying
on a mass basis, and minimising total mass returns α = 0 everywhere. Loiter
crosses over near 424 Wh/kg, which is roughly where solid-state chemistries are
projected to land. The thesis conclusion therefore holds, but as a statement
about a *future* battery rather than a present one.

### The correction: what the motor actually turns

The formula above charges the battery only for the **thrust work** it
delivers. That silently assumes electrical energy becomes thrust with no
propulsive loss at all, which no hardware does. How wrong it is depends on
what the motor is actually turning, and the thesis does not say. Two layouts
both go by the name "parallel hybrid":

| | break-even at loiter |
|---|---|
| Idealised, no propulsive loss (the figure above) | 424 Wh/kg |
| **A — motor on the turbojet spool** | **1650–2970 Wh/kg** |
| **B — motor drives its own propeller**, η≈75% | **566 Wh/kg** |

Architecture A has a property worth pausing on: **TSFC and flight speed
cancel out entirely**, leaving one number instead of one per phase.

```
rho_min = eta_thermal · LHV / (eta_motor · usable_fraction · 3600)
```

When the motor assists the same shaft, electricity and fuel are competing to
do the identical job, and the exchange rate between them is just how much
shaft work the engine extracts per kilogram of fuel. The jet is common to
both paths, so its propulsive efficiency divides out. Concretely: Jet-A1
holds 11 889 Wh/kg, a 14% thermal engine turns that into 1 664 Wh/kg of shaft
work, and after motor losses and the 20% reserve the pack must supply
2 312 Wh/kg. That is beyond any cell chemistry currently foreseen.

A consequence that reads backwards until you see why: **a better turbojet
raises the break-even.** A more thermally efficient engine extracts more
shaft work per kilogram of fuel, which makes fuel a harder competitor.

Architecture B is a different proposition. There the electricity is not
merely substituting for fuel, it is driving a propulsor that is genuinely
efficient at 55 m/s where the jet is not, and the break-even lands at
566 Wh/kg — within reach of the solid-state cells the literature projects.

So the result is not really about battery chemistry at all. **It is about
which propulsor the electricity drives.** The thesis conclusion survives
under B and fails under A, and naming the architecture is therefore the
single most load-bearing sentence the work could add.

Only one new number enters any of this: the turbojet's thermal efficiency,
swept over 10–18%. Everything else comes from the TSFC table and the 55 m/s
cruise speed the model already uses. `architecture.py` derives both layouts,
cross-checks the shaft-work accounting against the efficiency split, and
confirms that architecture B reduces exactly to the published formula when
propulsive efficiency is set to 1.

## A second finding: the optimiser was returning its own bounds

The thesis objective is

```
J(α) = Σ TSFC_i · (1 − α_i) · T_i · Δt_i / 3600
```

which is linear in α with `∂J/∂α_i = −TSFC_i·T_i·Δt_i/3600 < 0` for every
phase. With the battery constraint slack (1609 Wh used against a 2000 Wh cap),
the minimum is reached by driving every α to its upper bound — so the reported
optimum of 10 / 15 / 40 / 50 % is exactly the bound vector that was supplied as
an input. The SQP solver converges, but it has no interior trade to resolve.

That is a real weakness in the original formulation, and worth stating plainly
rather than leaving for a reader to find.

**Where the trade actually lives.** The fuel bought per unit of battery energy
spent in phase *i* is

```
d(fuel)/d(energy) = TSFC_i · eta_motor / V
```

Thrust and duration cancel exactly, so the ranking of phases depends on TSFC
alone — 2.95 g/Wh at loiter, 2.29 at cruise, 2.13 at takeoff, 1.96 at climb.
Once the battery is genuinely scarce the optimiser has a real allocation
problem, and it fills phases strictly in that order:

| battery available | Takeoff | Climb | Cruise | Loiter | fuel |
|---|---|---|---|---|---|
| 100 Wh | 0.00 | 0.00 | 0.00 | 0.05 | 9.77 kg |
| 300 Wh | 0.00 | 0.00 | 0.00 | 0.16 | 9.18 kg |
| 700 Wh | 0.00 | 0.00 | 0.00 | 0.38 | 8.00 kg |
| 1200 Wh | 0.00 | 0.00 | 0.19 | 0.50 | 6.71 kg |
| 1609 Wh | 0.10 | 0.15 | 0.40 | 0.50 | 5.80 kg |

This reproduces the thesis's qualitative conclusion — electrify the long,
low-thrust phases — but for a sharper reason than part-load inefficiency in
general terms: it is the TSFC ranking, and nothing else, that sets the order.

### Which bounds, though? They are a motor, not a constraint

The bounds matter more than the optimiser, because the solution sits on them.
And the thesis gives two different sets. §3.7 states
`α_takeoff ≤ 0.30` and `α_cruise, α_loiter ≤ 0.80`; the Appendix A script runs
`alpha_ub = [0.10; 0.15; 0.40; 0.50]`. Those are not the same problem:

| bounds | α at optimum | fuel saving | battery |
|---|---|---|---|
| Appendix A (published) | 0.10 / 0.15 / 0.40 / 0.50 | 42.4% | 1609 Wh, cap slack |
| §3.7 as written | 0 / 0 / 0.35 / 0.80 | **55.1%** | **2000 Wh, cap binds** |

Under the §3.7 bounds the headline number changes by 13 points, the energy cap
becomes active, and cruise lands at an interior 0.349 — so the solver does have
a real trade to resolve there. The bounds, not the method, are what made the
optimum degenerate.

**Neither set is a physical argument.** §3.6.2 defines a motor-power
constraint, `α_i · P_req,i ≤ P_motor,max`, but never assigns `P_motor,max` a
value, and Appendix A never passes such a constraint to `fmincon` — only the
bounds and the battery cap. The bounds are silently doing the motor's job.
Recovering the rating each one implies (`architecture.py`, section 4):

| bound set | peak electric share | implied motor | shaft power on the spool |
|---|---|---|---|
| Appendix A | 1100 W at cruise | **~1.1 kW** | 4.7 kW |
| §3.7 | 2200 W at cruise | **~2.2 kW** | 9.3 kW |

Both sets vary across phases by the same ratio, 1.67. Each is therefore one
fixed motor rather than a physical claim — they are two different machines, not
two different arguments.

That is what settles the choice. Under architecture A the motor adds shaft work
to the compressor, not thrust, so it must supply the propulsive share divided by
the propulsive efficiency. At η_th = 14% the §3.7 bounds demand 9.3 kW of shaft
power on a 20–25 kg airframe, which is not credible; the Appendix A bounds
demand 4.7 kW, which is already aggressive. The published result uses the
Appendix A set, and `architecture.py` asserts that it still does.

**That gap is now closed, and it changes the verdict.** The constraint that
caps electrical assist into a compressor is surge margin, not power.
`surge.py` models it to first order and finds the compressor runs out of
margin long before the motor runs out of power — at cruise and loiter it can
absorb about 2.1 and 1.5 kW against the 4.7 and 4.5 kW the bounds demand. See
[Surge margin](#surge-margin-what-the-bounds-were-really-hiding).

## Model

The aircraft is a parallel hybrid-electric micro-turbojet UAV of roughly
20–25 kg MTOW, flying the four-phase ISR profile of the thesis. That MTOW is
the thesis's own stated figure (§4.8.3) for the platform class; no weight
build-up is performed anywhere in the thesis or here, so treat it as the
assumed scale rather than a sized airframe. Every mass in this repository is
a propulsion consumable, not an aircraft weight.

Four quasi-steady phases: takeoff (120 N, 60 s), climb (90 N, 300 s), cruise
(50 N, 1800 s), loiter (30 N, 3600 s), all at 55 m/s — 96 min in total. Phase TSFC values
encode the micro-turbojet part-load penalty, rising from 0.12 kg/(N·h) at climb
to 0.18 at loiter. Motor and ESC are lumped at 90%. Pack is 250 Wh/kg at cell
level with 20% held in reserve.

Optimisation is SLSQP in `power_split.py` (scipy) and `fmincon`/SQP in
`power_split.m`, matching the thesis.

## Reproducing this

Verified on a clean clone, 14 Dec 2026, with a fresh virtualenv and nothing
installed beyond `requirements.txt`:

```bash
git clone https://github.com/sallyrabbara/hybrid-uav-power-split
cd hybrid-uav-power-split
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
./venv/bin/python power_split.py   # prints the tables, writes results/*.svg
./venv/bin/python verify.py        # checks every number above, exit 0 on pass
./venv/bin/python architecture.py  # the two architectures and their break-evens
```

Resolved environment for the run below: Python 3.13.18, numpy 2.5.5,
scipy 1.18.1, matplotlib 3.11.2. Runtime about 3 s.

`verify.py` is a gate, not a demo. It reproduces every figure quoted here,
checks dimensional consistency by scaling inputs (double the thrust, the fuel
must double; double the speed, battery energy must double and not quadruple —
a Wh/kWh slip anywhere shows up as a factor of 1000), closes the energy
balance below, and re-derives the break-even a second way. It exits non-zero
if any of that stops being true.

### Energy balance

The model never states what the fuel saving is worth in energy terms, so this
closes it. Units are marked because the whole check turns on them.

| phase | battery work [MJ] | fuel chemical energy displaced [MJ] | implied overall efficiency |
|---|---|---|---|
| Takeoff | 0.040 | 1.113 | 3.56% |
| Climb | 0.223 | 5.778 | 3.86% |
| Cruise | 1.980 | 59.920 | 3.30% |
| Loiter | 2.970 | 115.560 | 2.57% |
| **Total** | **5.212** | **182.371** | **2.86%** |

5.2 MJ of propulsive work displaces 182 MJ of fuel. That is not a mistake:
the implied overall efficiency is `V · 3600 / (TSFC · LHV)`, which lands at
2.6–3.9%. For a micro-turbojet that is the expected band — roughly 8–16%
thermal efficiency multiplied by a poor propulsive efficiency at 55 m/s
against a jet velocity of several hundred m/s. If the assumed TSFC table and
the flight speed disagreed with each other, this is where it would show.

### The idealised break-even, derived twice

The 424 Wh/kg figure comes from differentiating total mass. The same number
falls out of pure energy accounting, which is the more intuitive route:

| | |
|---|---|
| Jet-A1 raw heating value | 11 889 Wh/kg |
| actually delivered as thrust work at loiter (× 2.57%) | 305.6 Wh/kg |
| required of the pack, after motor η and 20% reserve | **424.4 Wh/kg** |

So the battery does not have to compete with jet fuel's heating value. It has
to compete with the fraction of that heating value this engine actually turns
into thrust, which at loiter is about one fortieth of it.

Both derivations agree to 1e-6 Wh/kg, and `verify.py` also confirms the
optimiser flips the loiter share from 0 to its bound across that point. It is
worth being precise about what that does and does not establish. The
arithmetic is right. The reason 424 Wh/kg is still the wrong number to quote
is not a slip but a modelling choice — crediting the battery with thrust work
it never had to produce. Two correct derivations of the same mis-specified
quantity agree exactly, which is why the architecture question above decides
the result and neither of these derivations does.

Figures are generated rather than committed, so they cannot drift from the
code that produced them. Run `power_split.py` to write them into `results/`.

## Validation against hardware and the literature

Everything above is internally consistent. None of it was, until now, checked
against anything outside this repository. `validation.py` closes that, and
reports two things — one reassuring, one not.

**The design point holds up.** The JetCat P120 is a real micro-turbojet of
exactly 120 N, the model's takeoff thrust. Its published fuel figure, 11.84 fl
oz/min of Jet A-1, works out to **0.141 kg/(N·h)**. The model assumes 0.130 at
the same thrust — 8% optimistic, which is a fair assumption to have made.

**The part-load assumption holds up too, which I did not expect.** This is
the number that matters, because the optimiser spends its battery on loiter.
Measured regime tables for two AMT micro-turbojets give, at **25% of maximum
thrust** — which is where this model's loiter sits, 30 N of 120:

| engine | TSFC at 25% thrust | rise vs full power |
|---|---|---|
| AMT Pegasus HP (157 N) | 0.322 kg/(N·h) | 1.81x |
| AMT Olympus HP (233 N) | 0.233 kg/(N·h) | **1.38x** |
| this model | 0.180 kg/(N·h) | **1.38x** |

The model's 1.38x is the Olympus figure exactly, and sits at the bottom of
the measured band rather than outside it. The *shape* of the assumption is
sound; it is the absolute level that is low.

> An earlier version of this section got that wrong, and the mistake is worth
> recording. It compared full power against **idle**, which on these engines
> is 4–5% of maximum thrust, found an 8x penalty, and concluded the headline
> result probably flipped. But these TSFC curves are steep only below roughly
> 15% thrust, and loiter is well above that. Extrapolating the idle point
> back overstated the penalty roughly fourfold. `validation.py` now carries
> the measured curves across the whole range.

**What the measured values actually do:**

| case | loiter TSFC | break-even | net mass |
|---|---|---|---|
| model as published | 0.180 | 424 Wh/kg | **+3.78 kg** |
| scaled from AMT Olympus | 0.233 | 328 Wh/kg | +2.99 kg |
| scaled from AMT Pegasus | 0.322 | 237 Wh/kg | +1.66 kg |
| *sign would flip at* | *0.432* | *177 Wh/kg* | *0.00 kg* |

The measured band sits below the crossover, so the hybrid stays heavier on
real engine data. What changes is the margin: the conclusion is thinner than
the published figure suggests, not wrong.

**One correction pushes back the other way.** The model's 0.80 usable fraction
is a depth-of-discharge reserve, not a cell-to-pack mass ratio — real packs
also carry structure, BMS and cooling. NASA assumes pack specific energy is
about 60% of cell. On that basis the pack is 10.72 kg rather than 8.04, the
net becomes **+6.46 kg**, and the crossover moves out to 0.61 kg/(N·h). The two
unmodelled effects oppose each other and together they bracket the published
figure.

**The break-even numbers against the literature.** Published hybrid-electric
aircraft studies put the required battery specific energy at roughly
500–1000 Wh/kg:

| | | |
|---|---|---|
| Idealised, no propulsive loss | 424 Wh/kg | below the band — optimistic |
| **Architecture B, own propeller** | **566 Wh/kg** | **inside the band** |
| Architecture A, on the spool | 2312 Wh/kg | above even 737-class requirements |

Architecture B landing inside the published band is the useful result: the
correction in `architecture.py` moves this model from disagreeing with the
literature to agreeing with it. The comparison is indicative only — those
studies are regional and commuter aircraft, not a 25 kg turbojet UAV, and
architecture A sitting above all of them is exactly what a turbojet's poor
propulsive efficiency at 55 m/s should produce.

Sources, each tagged by how much weight it carries, are printed by
`validation.py` and include NASA NTRS 20180005327 and 20180004252, IMOTHEP
(AIAA Aviation 2023), and Aeronautical Journal 126 (2022).

## Surge margin: what the bounds were really hiding

The α bounds have now failed three separate tests of what they are. They are
not a physical argument. They are an unstated motor rating. And at the phases
where they bind, they ask for roughly **three times what the compressor can
accept**.

Air mass flow is derived rather than assumed — fuel flow from the model's own
TSFC table, divided by fuel-air ratio. The takeoff figure that falls out,
4.33 g/s, sits 8% below the JetCat P120's published 4.69 g/s: the same gap
`validation.py` found in the TSFC itself.

| phase | PR | compressor can absorb | bounds demand | headroom |
|---|---|---|---|---|
| Takeoff | 3.00 | 5,193 W | 2,597 W | +2,596 W |
| Climb | 2.64 | 3,464 W | 2,696 W | +768 W |
| **Cruise** | 2.08 | **2,100 W** | **4,660 W** | **−2,561 W** |
| **Loiter** | 1.76 | **1,543 W** | **4,494 W** | **−2,951 W** |

The two phases the optimiser spends its battery on are the two with no
headroom. Takeoff and climb have margin to spare and are barely electrified;
cruise and loiter are electrified hardest and are short by a factor of three.

**The conclusion does not rest on the assumptions.** Sweeping fuel-air ratio,
design pressure ratio, the part-power pressure-ratio law, compressor
efficiency and the surge margin itself gives 324 combinations — cruise and
loiter are surge-limited in **all 324**. At the most generous corner anywhere
in that box the compressor still absorbs only 97% of what cruise asks and 74%
of what loiter asks.

**So architecture A is not just expensive, it is unreachable.** Putting the
motor on the turbojet spool was already the worse option at 1650–2970 Wh/kg
of required cell energy. On this engine it also cannot be done at the phases
that matter. Architecture B — a separately driven propulsor — touches the
compressor not at all, and is the only one of the two this repository can
still defend.

**Where to distrust this.** It is first order. The headroom is treated as the
compressor work available between the operating pressure ratio and the surge
line at roughly constant corrected flow. This engine has no published
compressor map, so part-power pressure ratio is a power law in thrust rather
than a working line read off a map. It is a steady-state statement and says
nothing about acceleration, where surge usually bites hardest. A compressor
map for a 120 N engine would settle all three; until then the result says
"the margin binds, and not narrowly", not "design to 1,543 W".

## Limitations

1. **Phase-averaged TSFC, not an engine map.** The part-load behaviour that
   drives the entire result is four numbers. A compressor/turbine map would
   move the break-even point, and it is the first thing worth replacing.
2. **No airframe snowball.** Carrying 8 kg of battery needs structure to
   carry it, which needs more lift, which needs more thrust. Closing that loop
   would make the mass penalty worse, not better, so the conclusion is
   conservative in direction.
3. **Propulsive efficiency is taken as unity** — shaft power is equated to
   thrust × velocity. Real shaft demand is higher, which scales battery energy
   up proportionally and again hurts the hybrid.
4. **No thermal model.** Sustaining 50% electric share through an hour of
   loiter needs cooling for the motor and pack; that mass is not counted.
5. **Quasi-steady phases.** Spool-up energy at transitions is ignored.
6. Single mission. The break-even shifts with loiter duration and flight speed,
   and a proper study would map it over both.

## Running it

```bash
pip install -r requirements.txt
python power_split.py
```

Prints every table above and writes the two figures into `results/`.
The MATLAB version is run directly in MATLAB and needs the Optimization Toolbox.
See **Reproducing this** above for the verified clean-environment recipe.

## Files

| file | what it is |
|---|---|
| `power_split.py` | reference implementation — model, optimiser, sweeps, figures |
| `verify.py` | reproducibility and physical-consistency gate; exits non-zero on failure |
| `architecture.py` | shaft-assist vs separate-propulsor break-even, plus the motor implied by the α bounds, with its own checks |
| `power_split.m` | MATLAB version, structured to match the thesis appendix |
| `validation.py` | the model against a real engine and against published studies; its own checks |
| `surge.py` | whether the compressor can absorb the assist at all; its own checks |
| `results/` | figures, written when you run the script |
