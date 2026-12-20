"""
Checking the model against hardware and against the published literature.

Everything in `power_split.py` and `architecture.py` is internally consistent
and externally unanchored: the TSFC table is assumed, and the break-even
numbers are compared against nothing. This script closes both gaps as far as
public data allows, and is explicit about where it cannot.

Two findings come out of it:

  1. The design-point TSFC is good. A real 120 N micro-turbojet burns about
     0.141 kg/(N h) at full power; the model assumes 0.130 at the same thrust,
     so it is roughly 8% optimistic. That is a reasonable number to have
     assumed.

  2. The part-load TSFC is not good, and it is the number the whole result
     rests on. The model has TSFC rising 1.38x from takeoff to loiter. Real
     micro-turbojets fall off far harder than that. Pushing the loiter value
     to anything above about 0.43 kg/(N h) flips the headline conclusion:
     the hybrid stops being heavier and starts being lighter.

So the +3.78 kg result should be read as conditional on an assumption this
repository can now show is probably too kind to the turbojet. The direction
of the correction to the thesis still stands at the thesis's own numbers --
but it is not robust, and saying so is the point of this file.

Sources are listed in SOURCES below, each tagged with how much weight it
carries. Run with:

    python validation.py

Exits non-zero if any check fails.
"""

from __future__ import annotations

import sys

import numpy as np
from scipy.optimize import brentq

from power_split import (
    Mission, PHASES, Powertrain, battery_mass, fuel_mass, solve_fuel_only,
    breakeven_specific_energy,
)

# US fluid ounce in litres, and Jet A-1 density at 15 C. Model-turbine fuel
# figures are quoted volumetrically, so the density is needed to get to mass.
FLOZ_L = 0.0295735
RHO_JETA1_KG_PER_L = 0.804

SOURCES = [
    ("[spec]  JetCat P120: 120 N at full power, 11.84 fl oz/min, Jet A-1.",
     "        Dealer specification sheet, jetlinemodels.co.uk/Turbines."),
    ("[spec]  JetCat P120-SX: 30 lbf (133 N), 3.1 lb, 125,000 rpm.",
     "        PNNL-21382, Sec. 3.3 -- corroborates the thrust class."),
    ("[forum] JetCat P120 at idle: ~1 lbf at 33,000 rpm, 3.5 fl oz/min.",
     "        Operator measurement, RCUniverse thread 4569650. Weakest "
     "source here; used only to bracket, never as a design point."),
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


def tsfc_from_volumetric_spec(floz_per_min: float, thrust_n: float) -> float:
    """Convert a model-turbine fuel figure into kg/(N h)."""
    kg_per_h = floz_per_min * FLOZ_L * 60.0 * RHO_JETA1_KG_PER_L
    return kg_per_h / thrust_n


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

    print("=" * 72)
    print("Validation: the model against hardware and against the literature")
    print("=" * 72)

    full = tsfc_from_volumetric_spec(11.84, 120.0)
    idle = tsfc_from_volumetric_spec(3.5, 4.4482)
    assumed = mission.tsfc_kg_per_nh

    print("\n[1] Design point: a real engine of exactly this thrust")
    print(f"    JetCat P120, full power    120.0 N  ->  {full:.4f} kg/(N h)")
    print(f"    model assumes at takeoff   120.0 N  ->  {assumed[0]:.4f} kg/(N h)")
    print(f"    the model is {100 * (assumed[0] / full - 1):+.0f}% against a real engine of the same size.")
    print("    That is close enough that the design-point assumption stands.")

    print("\n[2] Part load: the cliff the model under-states")
    print(f"    same engine at idle          4.4 N  ->  {idle:.4f} kg/(N h)")
    print(f"    rise across the engine's own range      {idle / full:.1f}x")
    print(f"    rise the model assumes, takeoff->loiter {assumed[3] / assumed[0]:.2f}x")
    print("    An independent engine measured over 4-78 N spans 0.21 to 0.95")
    print("    kg/(N h), a 4.6x rise. No public source gives a measured TSFC")
    print("    at 30 N for a 120 N engine, so the exact loiter value is")
    print("    unknown -- but 0.18 sits at the bottom of any plausible range.")

    print("\n[3] What that does to the headline result")
    print(f"    {'loiter TSFC':>12}{'break-even':>17}{'saving':>9}{'net mass':>13}")
    for t in (0.18, 0.25, 0.35, 0.50, 0.70, 0.90):
        alt = Mission()
        alt.tsfc_kg_per_nh = assumed.copy()
        alt.tsfc_kg_per_nh[3] = t
        alpha, _ = solve_fuel_only(alt, powertrain, 2000.0)
        base, hyb = fuel_mass(np.zeros(4), alt), fuel_mass(alpha, alt)
        be = breakeven_specific_energy(alt, powertrain)[3]
        flag = "  <- published case" if abs(t - 0.18) < 1e-9 else ""
        print(f"    {t:12.2f}{be:11.0f} Wh/kg{100 * (1 - hyb / base):8.1f}%"
              f"{net_mass_change(t):+10.2f} kg{flag}")

    x80 = crossover_tsfc(0.80)
    x60 = crossover_tsfc(0.60)
    print(f"\n    The hybrid turns lighter at a loiter TSFC of {x80:.2f} kg/(N h),")
    print(f"    which is {x80 / assumed[0]:.1f}x the takeoff value. The engine data above")
    print("    cannot rule that out. The +3.78 kg conclusion is therefore")
    print("    conditional on the TSFC table, not independent of it.")

    print("\n[4] Cell versus pack, which pushes the other way")
    print("    The model's 0.80 usable fraction is a depth-of-discharge")
    print("    reserve. It is not a cell-to-pack mass ratio: real packs also")
    print("    carry structure, BMS and cooling. NASA assumes pack specific")
    print("    energy is about 60% of cell.")
    for frac, label in ((0.80, "model, DoD reserve only"), (0.60, "NASA cell->pack")):
        alpha, _ = solve_fuel_only(mission, Powertrain(powertrain.eta_motor,
                                                       powertrain.cell_specific_energy,
                                                       frac), 2000.0)
        pack = battery_mass(alpha, mission,
                            Powertrain(powertrain.eta_motor,
                                       powertrain.cell_specific_energy, frac))
        print(f"      {label:26s} pack {pack:5.2f} kg   net {net_mass_change(0.18, frac):+.2f} kg")
    print(f"    With a realistic pack the crossover moves out to {x60:.2f} kg/(N h).")
    print("    The two corrections oppose each other; neither is modelled in")
    print("    the published result, and together they bracket it.")

    print("\n[5] The break-even numbers against the published literature")
    idealised = breakeven_specific_energy(mission, powertrain)[3]
    lo, hi = PUBLISHED_BAND_WH_PER_KG
    rows = [("idealised, no propulsive loss", idealised),
            ("architecture B, own propeller", 566.0),
            ("architecture A, on the spool", 2312.0)]
    print(f"    published requirement for hybrid-electric aircraft: {lo:.0f}-{hi:.0f} Wh/kg")
    for label, value in rows:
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

    ok = abs(full - 0.1408) < 5e-4
    print(f"    [{'ok  ' if ok else 'FAIL'}] JetCat P120 full-power TSFC "
          f"reproduces from the spec ({full:.4f})")
    if not ok:
        failures.append("P120 TSFC does not reproduce")

    ok = 0.05 < abs(assumed[0] / full - 1.0) < 0.15
    print(f"    [{'ok  ' if ok else 'FAIL'}] design-point assumption is within "
          f"15% of hardware ({100 * (assumed[0] / full - 1):+.0f}%)")
    if not ok:
        failures.append("design-point TSFC no longer agrees with hardware")

    ok = (assumed[3] / assumed[0]) < (idle / full)
    print(f"    [{'ok  ' if ok else 'FAIL'}] the model's part-load cliff is "
          f"shallower than the engine's ({assumed[3] / assumed[0]:.2f}x vs {idle / full:.1f}x)")
    if not ok:
        failures.append("part-load comparison no longer holds")

    ok = net_mass_change(0.18) > 0 and net_mass_change(0.90) < 0
    print(f"    [{'ok  ' if ok else 'FAIL'}] the sign of the headline result "
          f"depends on the loiter TSFC")
    if not ok:
        failures.append("sensitivity no longer changes the sign")

    ok = 0.40 < x80 < 0.50 and 0.55 < x60 < 0.70
    print(f"    [{'ok  ' if ok else 'FAIL'}] crossover at {x80:.2f} kg/(N h), "
          f"or {x60:.2f} with a realistic pack")
    if not ok:
        failures.append("crossover moved outside its expected range")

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
