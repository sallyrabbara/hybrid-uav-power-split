"""
Checking the model against hardware and against the published literature.

Everything in `power_split.py` and `architecture.py` is internally consistent
and externally unanchored: the TSFC table is assumed, and the break-even
numbers are compared against nothing. This script closes both gaps as far as
public data allows, and is explicit about where it cannot.

What it finds:

  1. The TSFC table is low in absolute terms, but not badly. At full power a
     real 120 N engine burns 0.141 kg/(N h) and two larger AMT engines burn
     0.169-0.178; the model assumes 0.130. So it is 8-27% optimistic
     depending on which engine you anchor to.

  2. The *shape* of the part-load penalty is right. Measured against the
     model's own loiter condition -- 25% of maximum thrust, not idle -- the
     AMT Olympus rises 1.38x above its full-power TSFC and the Pegasus
     1.81x. The model assumes 1.38x. That sits at the bottom of the measured
     band, not outside it.

  3. The headline conclusion survives. Scaling the measured curves to this
     engine puts the loiter TSFC at 0.23-0.32 kg/(N h). The sign of the net
     mass change does not flip until 0.43, so the hybrid stays heavier --
     but the margin narrows from +3.78 kg to between +3.0 and +1.7 kg.

A NOTE ON A MISTAKE THIS FILE USED TO MAKE. An earlier version argued the
part-load cliff was understated by about 8x and that the conclusion probably
flipped. That came from comparing full power against *idle*, which on these
engines is 4-5% of maximum thrust. The model's loiter is 25% of maximum, and
the TSFC curve is only steep below roughly 15%. Extrapolating the idle point
back to loiter overstated the penalty by a factor of four or so. The curves
below are measured across the whole range and supersede it.

Sources are listed in SOURCES, each tagged with how much weight it carries.
Run with:

    python validation.py

Exits non-zero if any check fails.
"""

from __future__ import annotations

import sys

import numpy as np
from scipy.optimize import brentq

from power_split import (
    Mission, Powertrain, battery_mass, fuel_mass, solve_fuel_only,
    breakeven_specific_energy,
)

# US fluid ounce in litres, Jet A-1 density at 15 C, standard gravity.
# Model-turbine fuel figures are quoted volumetrically and AMT quote thrust
# in kgf, so both conversions are needed to reach kg/(N h).
FLOZ_L = 0.0295735
RHO_JETA1_KG_PER_L = 0.804
G = 9.80665

# Cican & Catana, Processes 2025, 13(10), 3200, Table 2: operating regimes
# for two AMT micro-turbojets. (shaft speed krpm, thrust kgf, fuel flow g/s).
# Published as digitised manufacturer charts rather than raw bench logs.
AMT_PEGASUS_HP = [
    (37.0, 0.84, 1.73), (60.0, 2.39, 2.82), (75.0, 4.50, 3.72),
    (85.0, 6.52, 4.39), (90.0, 7.51, 4.69), (95.0, 8.69, 5.05),
    (100.0, 10.00, 5.47), (105.0, 11.66, 6.00), (110.0, 13.40, 6.67),
    (115.0, 15.25, 7.44), (117.0, 16.00, 7.77),
]
AMT_OLYMPUS_HP = [
    (35.0, 0.91, 2.00), (55.0, 2.75, 3.07), (70.0, 6.23, 3.83),
    (80.0, 9.21, 4.60), (85.0, 11.33, 5.12), (95.0, 16.40, 6.90),
    (100.0, 19.00, 8.21), (102.0, 20.11, 8.79), (104.0, 21.22, 9.42),
    (106.0, 22.36, 10.09), (108.5, 23.78, 10.94),
]

SOURCES = [
    ("[spec]  JetCat P120: 120 N at full power, 11.84 fl oz/min, Jet A-1.",
     "        Dealer specification sheet, jetlinemodels.co.uk/Turbines."),
    ("[spec]  JetCat P120-SX: 30 lbf (133 N), 3.1 lb, 125,000 rpm.",
     "        PNNL-21382, Sec. 3.3 -- corroborates the thrust class."),
    ("[paper] AMT Pegasus HP and Olympus HP, eleven operating regimes each,",
     "        thrust and fuel flow. Cican & Catana, Processes 2025, 13(10),"
     " 3200, Table 2. Digitised from manufacturer charts."),
    ("[paper] Micro-turbojet, 4-78 N: SFC 0.2095 to 0.9537 kg/(N h).",
     "        Energy Sources Part A 47(2), 2025, doi 10.1080/15567036.2025.2537741."),
    ("[paper] 20-pax parallel hybrid: 750 Wh/kg to break even on energy.",
     "        NASA NTRS 20180005327."),
    ("[paper] Pack specific energy ~60% of cell; 737-class needs >1000 Wh/kg.",
     "        NASA GRC, NTRS 20180004252."),
    ("[paper] Regional hybrid benefits only above ~750 Wh/kg; most authors",
     "        assume <500 Wh/kg at pack level. IMOTHEP, AIAA Aviation 2023."),
    ("[paper] Commuter hybrid: minimum 500 Wh/kg, >800 Wh/kg to exceed 15%",
     "        hybridisation. Aeronautical Journal 126, 2022, doi 10.1017/aer.2022.32."),
]

# Published required battery specific energies, for comparison only. These are
# all much larger aircraft on different architectures, so they bound the
# plausible range rather than providing a like-for-like target.
PUBLISHED_BAND_WH_PER_KG = (500.0, 1000.0)

# The model's loiter sits here as a fraction of maximum thrust (30 N of 120).
LOITER_THRUST_FRACTION = 0.25


def tsfc_from_volumetric_spec(floz_per_min: float, thrust_n: float) -> float:
    """Convert a model-turbine fuel figure into kg/(N h)."""
    kg_per_h = floz_per_min * FLOZ_L * 60.0 * RHO_JETA1_KG_PER_L
    return kg_per_h / thrust_n


def engine_curve(regimes: list[tuple[float, float, float]]):
    """Return (thrust in N, TSFC in kg/(N h)) for a published regime table."""
    thrust_n = np.array([r[1] for r in regimes]) * G
    fuel_kg_per_h = np.array([r[2] for r in regimes]) * 3.6
    return thrust_n, fuel_kg_per_h / thrust_n


def tsfc_at_thrust_fraction(regimes, fraction: float) -> float:
    """TSFC at a given fraction of the engine's own maximum thrust.

    Interpolates fuel flow against thrust rather than TSFC against thrust:
    both are smooth and monotonic, whereas TSFC is strongly convex and
    interpolating it directly biases the answer high.
    """
    thrust_n = np.array([r[1] for r in regimes]) * G
    fuel_kg_per_h = np.array([r[2] for r in regimes]) * 3.6
    target = fraction * thrust_n[-1]
    return float(np.interp(target, thrust_n, fuel_kg_per_h) / target)


def net_mass_change(loiter_tsfc: float, usable_fraction: float = 0.80) -> float:
    """Net change in consumable mass when the loiter TSFC is varied.

    Positive means the hybrid is heavier than the pure turbojet, which is the
    published conclusion. The baseline moves with the TSFC too, so this is a
    fair comparison at each point and not just a bigger fuel saving.
    """
    mission = Mission()
    mission.tsfc_kg_per_nh = Mission().tsfc_kg_per_nh.copy()
    mission.tsfc_kg_per_nh[3] = loiter_tsfc
    powertrain = Powertrain(Powertrain().eta_motor,
                            Powertrain().cell_specific_energy,
                            usable_fraction)
    alpha, _ = solve_fuel_only(mission, powertrain, 2000.0)
    baseline = fuel_mass(np.zeros(4), mission)
    hybrid = fuel_mass(alpha, mission)
    return battery_mass(alpha, mission, powertrain) - (baseline - hybrid)


def crossover_tsfc(usable_fraction: float = 0.80) -> float:
    """Loiter TSFC at which the hybrid stops being heavier."""
    return float(brentq(lambda t: net_mass_change(t, usable_fraction), 0.18, 3.0))


def main() -> int:
    mission, powertrain = Mission(), Powertrain()
    failures: list[str] = []
    assumed = mission.tsfc_kg_per_nh

    print("=" * 72)
    print("Validation: the model against hardware and against the literature")
    print("=" * 72)

    p120 = tsfc_from_volumetric_spec(11.84, 120.0)
    peg_t, peg_tsfc = engine_curve(AMT_PEGASUS_HP)
    oly_t, oly_tsfc = engine_curve(AMT_OLYMPUS_HP)

    print("\n[1] Full power, against three real engines")
    print(f"    {'engine':26s}{'max thrust':>12}{'TSFC at max':>14}")
    print(f"    {'JetCat P120':26s}{120.0:10.0f} N{p120:12.4f}")
    print(f"    {'AMT Pegasus HP':26s}{peg_t[-1]:10.0f} N{peg_tsfc[-1]:12.4f}")
    print(f"    {'AMT Olympus HP':26s}{oly_t[-1]:10.0f} N{oly_tsfc[-1]:12.4f}")
    print(f"    {'this model, at takeoff':26s}{120.0:10.0f} N{assumed[0]:12.4f}")
    print(f"    The model is {100 * (assumed[0] / p120 - 1):+.0f}% against the P120 and "
          f"{100 * (assumed[0] / peg_tsfc[-1] - 1):+.0f}% against the Pegasus.")
    print("    Low, then, but the right order. Not a modelling error.")

    print("\n[2] Part load, measured at the model's own loiter condition")
    print(f"    Loiter here is {100 * LOITER_THRUST_FRACTION:.0f}% of maximum thrust, not idle.")
    print("    That distinction decides the answer: these curves are steep")
    print("    only below roughly 15% thrust, and loiter is well above that.")
    peg25 = tsfc_at_thrust_fraction(AMT_PEGASUS_HP, LOITER_THRUST_FRACTION)
    oly25 = tsfc_at_thrust_fraction(AMT_OLYMPUS_HP, LOITER_THRUST_FRACTION)
    print(f"\n    {'engine':26s}{'TSFC at 25%':>13}{'rise vs max':>13}")
    print(f"    {'AMT Pegasus HP':26s}{peg25:11.4f}{peg25 / peg_tsfc[-1]:12.2f}x")
    print(f"    {'AMT Olympus HP':26s}{oly25:11.4f}{oly25 / oly_tsfc[-1]:12.2f}x")
    print(f"    {'this model':26s}{assumed[3]:11.4f}"
          f"{assumed[3] / assumed[0]:12.2f}x")
    print("    The model's 1.38x is the Olympus figure exactly and sits at the")
    print("    bottom of the measured band. The shape of the assumption is")
    print("    sound; it is the absolute level that is optimistic.")

    print("\n[3] What the measured values do to the headline result")
    x80 = crossover_tsfc(0.80)
    print(f"    {'case':34s}{'loiter TSFC':>12}{'break-even':>13}{'net mass':>11}")
    for label, t in (("model as published", assumed[3]),
                     ("scaled from AMT Olympus", oly25),
                     ("scaled from AMT Pegasus", peg25),
                     ("sign flips at", x80)):
        alt = Mission()
        alt.tsfc_kg_per_nh = assumed.copy()
        alt.tsfc_kg_per_nh[3] = t
        be = breakeven_specific_energy(alt, powertrain)[3]
        print(f"    {label:34s}{t:12.3f}{be:10.0f} Wh/kg{net_mass_change(t):+10.2f} kg")
    print("\n    The measured band, 0.23 to 0.32, sits below the 0.43 crossover.")
    print("    The conclusion holds against real engine data. What changes is")
    print("    the margin: +3.78 kg becomes +1.7 to +3.0 kg, so the result is")
    print("    thinner than the published figure suggests, not wrong.")

    print("\n[4] Cell versus pack, which pushes the other way")
    print("    The model's 0.80 usable fraction is a depth-of-discharge")
    print("    reserve, not a cell-to-pack mass ratio: real packs also carry")
    print("    structure, BMS and cooling. NASA assumes pack specific energy")
    print("    is about 60% of cell.")
    for frac, label in ((0.80, "model, DoD reserve only"), (0.60, "NASA cell->pack")):
        pt = Powertrain(powertrain.eta_motor, powertrain.cell_specific_energy, frac)
        alpha, _ = solve_fuel_only(mission, pt, 2000.0)
        pack = battery_mass(alpha, mission, pt)
        print(f"      {label:26s} pack {pack:5.2f} kg   net "
              f"{net_mass_change(assumed[3], frac):+.2f} kg")
    print(f"    With a realistic pack the crossover moves out to "
          f"{crossover_tsfc(0.60):.2f} kg/(N h), and the")
    print("    measured band falls further short of flipping the sign.")

    print("\n[5] The break-even numbers against the published literature")
    idealised = breakeven_specific_energy(mission, powertrain)[3]
    lo, hi = PUBLISHED_BAND_WH_PER_KG
    print(f"    published requirement for hybrid-electric aircraft: {lo:.0f}-{hi:.0f} Wh/kg")
    for label, value in (("idealised, no propulsive loss", idealised),
                         ("architecture B, own propeller", 566.0),
                         ("architecture A, on the spool", 2312.0)):
        if value < lo:
            verdict = "below the published band -- optimistic"
        elif value <= hi:
            verdict = "inside the published band"
        else:
            verdict = "above even 737-class requirements"
        print(f"      {label:32s}{value:7.0f} Wh/kg   {verdict}")
    print("    Architecture B landing inside the band is the useful result:")
    print("    the correction in architecture.py moves this model from")
    print("    disagreeing with the literature to agreeing with it. The")
    print("    comparison is indicative only -- those studies are regional")
    print("    and commuter aircraft, not a 25 kg turbojet UAV.")

    print("\n[6] Checks")

    ok = abs(p120 - 0.1408) < 5e-4
    print(f"    [{'ok  ' if ok else 'FAIL'}] JetCat P120 full-power TSFC "
          f"reproduces from the spec ({p120:.4f})")
    if not ok:
        failures.append("P120 TSFC does not reproduce")

    ok = bool(np.all(np.diff(peg_t) > 0) and np.all(np.diff(oly_t) > 0))
    print(f"    [{'ok  ' if ok else 'FAIL'}] both AMT regime tables are "
          f"monotonic in thrust, so interpolation is valid")
    if not ok:
        failures.append("AMT regime tables are not monotonic in thrust")

    ok = peg_tsfc[0] / peg_tsfc[-1] > 4.0 and oly_tsfc[0] / oly_tsfc[-1] > 4.0
    print(f"    [{'ok  ' if ok else 'FAIL'}] idle TSFC is >4x full power on "
          f"both engines ({peg_tsfc[0] / peg_tsfc[-1]:.1f}x, {oly_tsfc[0] / oly_tsfc[-1]:.1f}x)")
    if not ok:
        failures.append("idle penalty no longer exceeds 4x")

    ratio = assumed[3] / assumed[0]
    ok = (oly25 / oly_tsfc[-1]) - 0.02 <= ratio <= (peg25 / peg_tsfc[-1]) + 0.02
    print(f"    [{'ok  ' if ok else 'FAIL'}] the model's part-load rise "
          f"({ratio:.2f}x) lies within the measured band "
          f"({oly25 / oly_tsfc[-1]:.2f}-{peg25 / peg_tsfc[-1]:.2f}x)")
    if not ok:
        failures.append("model part-load rise is outside the measured band")

    ok = net_mass_change(peg25) > 0 and net_mass_change(oly25) > 0
    print(f"    [{'ok  ' if ok else 'FAIL'}] the hybrid is still heavier at "
          f"both measured loiter values ({net_mass_change(oly25):+.2f}, "
          f"{net_mass_change(peg25):+.2f} kg)")
    if not ok:
        failures.append("conclusion no longer survives the measured values")

    ok = max(peg25, oly25) < x80
    print(f"    [{'ok  ' if ok else 'FAIL'}] the measured band stays below the "
          f"{x80:.2f} crossover, with margin to spare")
    if not ok:
        failures.append("measured band now reaches the crossover")

    ok = lo <= 566.0 <= hi and 2312.0 > hi and idealised < lo
    print(f"    [{'ok  ' if ok else 'FAIL'}] architecture B falls inside the "
          f"published band while the idealised figure does not")
    if not ok:
        failures.append("literature comparison no longer holds")

    print("\n[7] Sources")
    for first, second in SOURCES:
        print(f"    {first}")
        print(f"    {second}")

    print("\n" + "=" * 72)
    if failures:
        print(f"FAILED: {len(failures)} check(s)")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
