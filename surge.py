"""
The constraint the alpha bounds were really hiding: compressor surge.

`architecture.py` showed the thesis's alpha bounds are a motor rating in
disguise -- roughly 1.1 kW of electrical power, 4.7 kW of shaft power on the
spool. `validation.py` then listed surge margin as a known gap: the published
literature says surge margin, not power, is what caps electrical assist into a
compressor, and nothing here modelled it.

This closes that gap to first order, and the answer is sharper than expected.

At the two phases the optimiser actually electrifies -- cruise and loiter --
the compressor runs out of surge margin well before the motor runs out of
power. It can absorb roughly 1.5 to 2.1 kW where the bounds demand 4.5 to
4.7 kW. So the bounds are not merely an unstated motor choice. At the phases
where they bind they ask for about three times what the compressor can take.

That conclusion survives the whole plausible range of assumptions. Sweeping
fuel-air ratio, design pressure ratio, the part-power pressure-ratio law,
compressor efficiency and the surge margin itself gives 324 combinations, and
cruise and loiter are surge-limited in every one of them. At the most
generous corner of that box the compressor still absorbs only 74% of what
loiter asks for.

HOW THE NUMBERS ARE BUILT, and where to distrust them.

Mass flow is not assumed. It is derived from the model's own TSFC table --
fuel flow divided by fuel-air ratio -- which is why the sweep varies f rather
than mdot. As a check, the fuel flow that falls out at takeoff (4.33 g/s)
sits within 8% of the JetCat P120's published figure (4.69 g/s), the same
8% gap `validation.py` found in the TSFC itself.

The surge calculation is first order and should be read as such. It treats
the headroom as the compressor work available between the operating pressure
ratio and the surge line at roughly constant corrected flow:

    dP = mdot * cp * T1 * [ (PR * (1 + SM))^k - PR^k ] / eta_c

What that leaves out: this engine has no published compressor map, so the
part-power pressure ratio is a power law in thrust rather than a working line
read off a map. It is a steady-state statement and says nothing about
acceleration, which is where surge usually bites hardest. And it assumes the
assist pushes the operating point up toward the surge line, which is the
right direction for a fixed-nozzle single spool but is not proved here.

A compressor map for a 120 N engine would settle all three. Until then, treat
the conclusion as "the margin is the binding constraint and it is not close",
not as a number to design to.

Run with:

    python surge.py

Exits non-zero if any check fails.
"""

from __future__ import annotations

import itertools
import sys

import numpy as np

from architecture import (
    ALPHA_UB_APPENDIX_A, electric_propulsive_power,
    implied_propulsive_efficiency,
)
from power_split import Mission, PHASES

# Air at the compressor face, sea-level static, and the standard exponent.
CP_J_PER_KG_K = 1005.0
GAMMA = 1.4
T1_K = 288.15
K_EXPONENT = (GAMMA - 1.0) / GAMMA

# Nominal values. Each is swept in section [4]; none is load-bearing alone.
FUEL_AIR_RATIO = 0.0175
DESIGN_PRESSURE_RATIO = 3.0
PART_POWER_EXPONENT = 0.7
COMPRESSOR_EFFICIENCY = 0.77
SURGE_MARGIN = 0.15

# The sweep box.
SWEEP = {
    "fuel-air ratio": (0.013, 0.0175, 0.022),
    "design pressure ratio": (2.5, 3.0, 3.5, 4.0),
    "part-power exponent": (0.5, 0.7, 1.0),
    "compressor efficiency": (0.70, 0.77, 0.82),
    "surge margin": (0.10, 0.15, 0.20),
}

# Phases the optimiser actually electrifies under the Appendix A bounds.
ELECTRIFIED = (2, 3)

# JetCat P120 at full power, from the dealer specification: 11.84 fl oz/min
# of Jet A-1. Used only as a cross-check on the derived fuel flow.
P120_FUEL_KG_PER_S = 11.84 * 0.0295735 * 60.0 * 0.804 / 3600.0

SOURCES = [
    "Surge margin, not shaft power, is what limits electrical assist into a",
    "  compressor: 'the surge margins of compressors limit the amount of power",
    "  that could be electrically supplied', with a 15% LPC limit applied.",
    "  Operating Characteristics of an Electrically Assisted Turbofan Engine.",
    "A 15% surge margin is a standard design assumption for centrifugal",
    "  compressors on an operating line. Machines 9(12), 331, 2021.",
    "Manufacturers place a surge control line 10-15% in flow to the right of",
    "  the surge line. Turbomachinery International, compressor map practice.",
    "Micro-turbojets in this class use a single-stage centrifugal compressor;",
    "  a CFD map for the JetCat P200-SX exists but not for the P120.",
    "JetCat P120 fuel flow: 11.84 fl oz/min, dealer specification sheet.",
]


def air_mass_flow(fuel_kg_per_s: float, fuel_air_ratio: float) -> float:
    """Air flow implied by a fuel flow. Not assumed -- derived."""
    return fuel_kg_per_s / fuel_air_ratio


def part_power_pressure_ratio(mission: Mission, phase: int,
                              design_pr: float, exponent: float) -> float:
    """Compressor pressure ratio at part power, as a law in thrust.

    A working line read off a compressor map would be better. This engine
    does not have a published one, hence the exponent in the sweep.
    """
    fraction = mission.thrust_n[phase] / mission.thrust_n[0]
    return 1.0 + (design_pr - 1.0) * fraction ** exponent


def surge_limited_power(mass_flow: float, pressure_ratio: float,
                        surge_margin: float, eta_c: float) -> float:
    """Shaft power the compressor can absorb before the margin is spent."""
    return (mass_flow * CP_J_PER_KG_K * T1_K
            * ((pressure_ratio * (1.0 + surge_margin)) ** K_EXPONENT
               - pressure_ratio ** K_EXPONENT) / eta_c)


def check(failures: list[str], ok: bool, description: str) -> None:
    print(f"    [{'ok  ' if ok else 'FAIL'}] {description}")
    if not ok:
        failures.append(description)


def main() -> int:
    failures: list[str] = []
    mission = Mission()
    fuel = mission.tsfc_kg_per_nh * mission.thrust_n / 3600.0
    demand = (electric_propulsive_power(mission, ALPHA_UB_APPENDIX_A)
              / implied_propulsive_efficiency(mission, 0.14))

    print("=" * 74)
    print("Compressor surge: the constraint the alpha bounds were hiding")
    print("=" * 74)

    print("\n[1] Mass flow, derived rather than assumed")
    print(f"    {'phase':<9}{'thrust':>9}{'fuel flow':>12}{'air flow':>12}")
    for i, name in enumerate(PHASES):
        print(f"    {name:<9}{mission.thrust_n[i]:8.0f} N"
              f"{1000 * fuel[i]:10.2f} g/s"
              f"{air_mass_flow(fuel[i], FUEL_AIR_RATIO):10.3f} kg/s")
    gap = fuel[0] / P120_FUEL_KG_PER_S - 1.0
    print(f"\n    Cross-check: the model burns {1000 * fuel[0]:.2f} g/s at takeoff against")
    print(f"    {1000 * P120_FUEL_KG_PER_S:.2f} g/s for a real JetCat P120 at the same thrust,")
    print(f"    {100 * gap:+.0f}% -- the same gap validation.py found in the TSFC.")

    print("\n[2] What the compressor can absorb, against what is asked of it")
    print(f"    At {100 * SURGE_MARGIN:.0f}% surge margin, PR {DESIGN_PRESSURE_RATIO:.1f} at design.")
    print(f"\n    {'phase':<9}{'PR':>7}{'available':>12}{'demanded':>11}{'headroom':>11}")
    available = {}
    for i, name in enumerate(PHASES):
        pr = part_power_pressure_ratio(mission, i, DESIGN_PRESSURE_RATIO,
                                       PART_POWER_EXPONENT)
        avail = surge_limited_power(air_mass_flow(fuel[i], FUEL_AIR_RATIO), pr,
                                    SURGE_MARGIN, COMPRESSOR_EFFICIENCY)
        available[i] = avail
        flag = "  <- electrified" if i in ELECTRIFIED else ""
        print(f"    {name:<9}{pr:7.2f}{avail:10.0f} W{demand[i]:9.0f} W"
              f"{avail - demand[i]:+9.0f} W{flag}")
    print("\n    The two phases the optimiser spends its battery on are the two")
    print("    with no headroom. Takeoff and climb have margin to spare and are")
    print("    barely electrified; cruise and loiter are electrified hardest and")
    print("    ask for roughly three times what the compressor will take.")

    print("\n[3] Does the conclusion depend on the assumptions?")
    names = list(SWEEP)
    combinations = list(itertools.product(*(SWEEP[n] for n in names)))
    limited = 0
    best = {i: 0.0 for i in ELECTRIFIED}
    for combo in combinations:
        f, design_pr, exponent, eta_c, margin = combo
        all_limited = True
        for i in ELECTRIFIED:
            pr = part_power_pressure_ratio(mission, i, design_pr, exponent)
            avail = surge_limited_power(air_mass_flow(fuel[i], f), pr, margin, eta_c)
            ratio = avail / demand[i]
            best[i] = max(best[i], ratio)
            if ratio >= 1.0:
                all_limited = False
        if all_limited:
            limited += 1
    print(f"    Sweeping {', '.join(names)}:")
    print(f"    {len(combinations)} combinations. Cruise and loiter are surge-limited in")
    print(f"    {limited} of them ({100 * limited / len(combinations):.0f}%).")
    print(f"    Most generous corner anywhere in the box: the compressor absorbs")
    print(f"    {100 * best[2]:.0f}% of what cruise asks and {100 * best[3]:.0f}% of what loiter asks.")

    print("\n[4] What this means for the model")
    print("    The alpha bounds have now failed three separate tests of what")
    print("    they are. They are not a physical argument (architecture.py).")
    print("    They are a motor rating nobody stated (also architecture.py).")
    print("    And at the phases where they bind they exceed what the")
    print("    compressor can accept, by roughly a factor of three.")
    print("\n    The honest reading: architecture A -- motor on the turbojet")
    print("    spool -- is not merely expensive in battery terms at 1650-2970")
    print("    Wh/kg. It is not reachable on this engine at the phases that")
    print("    matter. Architecture B, a separately driven propulsor, avoids")
    print("    the compressor entirely and is the only one of the two this")
    print("    repository can still defend.")

    print("\n[5] Checks")

    ok = abs(gap) < 0.15
    check(failures, ok,
          f"derived takeoff fuel flow is within 15% of the P120 spec ({100 * gap:+.0f}%)")

    ok = all(available[i] < demand[i] for i in ELECTRIFIED)
    check(failures, ok,
          "cruise and loiter are surge-limited at the nominal assumptions")

    ok = all(available[i] > demand[i] for i in (0, 1))
    check(failures, ok,
          "takeoff and climb are not -- the limit tracks part power, as surge does")

    ok = limited == len(combinations)
    check(failures, ok,
          f"and they stay surge-limited across all {len(combinations)} combinations swept")

    ok = max(best.values()) < 1.0
    check(failures, ok,
          f"no corner of the assumption box relieves the limit "
          f"(best {100 * max(best.values()):.0f}% of demand)")

    ok = demand[3] / available[3] > 2.0
    check(failures, ok,
          f"loiter asks for {demand[3] / available[3]:.1f}x what the compressor can absorb")

    print("\n[6] Sources")
    for line in SOURCES:
        print(f"    {line}")

    print("\n" + "=" * 74)
    if failures:
        print(f"FAILED: {len(failures)} check(s)")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
