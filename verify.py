"""
Reproducibility and physical-consistency checks for the power-split model
of a parallel hybrid-electric micro-turbojet UAV (see README).

Run this before trusting anything in the README:

    python verify.py

It does four things, and fails loudly rather than printing a warning:

  1. Reproduces every number quoted in the README from a clean run.
  2. Checks dimensional consistency by scaling the inputs and confirming the
     outputs scale the way the units say they must.
  3. Closes an energy balance the model never states explicitly: how much
     propulsive work the battery actually delivers against how much fuel
     chemical energy it displaces. That ratio is the engine's implied overall
     efficiency, and if the assumed TSFC values were physically silly this is
     where it would show.
  4. Derives the break-even battery specific energy a second, independent way
     and checks it against the closed form used in the README.

Exit code is 0 if everything passes, 1 otherwise, so it works as a CI gate.
"""

from __future__ import annotations

import sys

import numpy as np

from power_split import (
    Mission, Powertrain, PHASES,
    battery_energy_wh, battery_mass, breakeven_specific_energy,
    fuel_mass, marginal_exchange_rate, solve_fuel_only, solve_min_mass,
    total_propulsion_mass,
)

# Lower heating value of Jet-A1, the value used in the thesis.
LHV_J_PER_KG = 42.8e6
LHV_WH_PER_KG = LHV_J_PER_KG / 3600.0   # 11 889 Wh/kg

failures: list[str] = []


def check(label: str, got, want, tol, unit: str = ""):
    ok = abs(got - want) <= tol
    mark = "ok  " if ok else "FAIL"
    suffix = f" {unit}" if unit else ""
    print(f"  [{mark}] {label:<46} {got:>10.4f}{suffix}"
          f"   (expected {want:g} +/- {tol:g})")
    if not ok:
        failures.append(label)
    return ok


def main() -> int:
    m, p = Mission(), Powertrain()

    # ----------------------------------------------------------------
    print("\n1. README numbers, reproduced from a clean run")
    print("   " + "-" * 66)

    baseline = fuel_mass(np.zeros(4), m)
    alpha, _ = solve_fuel_only(m, p, e_max_wh=2000.0)
    hybrid = fuel_mass(alpha, m)
    energy = battery_energy_wh(alpha, m, p)
    pack = battery_mass(alpha, m, p)

    check("baseline fuel", baseline, 10.06, 0.005, "kg")
    check("hybrid fuel", hybrid, 5.80, 0.005, "kg")
    check("fuel saved", baseline - hybrid, 4.26, 0.005, "kg")
    check("saving", 100 * (1 - hybrid / baseline), 42.4, 0.05, "%")
    check("battery energy drawn", energy, 1609.0, 1.0, "Wh")
    check("installed pack mass", pack, 8.04, 0.01, "kg")
    check("net consumable mass change", pack - (baseline - hybrid),
          3.78, 0.01, "kg")

    if not np.allclose(alpha, m.alpha_max, atol=1e-6):
        failures.append("solution no longer sits on the upper bounds")
        print("  [FAIL] solution sits on the upper bounds")
    else:
        print("  [ok  ] solution sits on the upper bounds"
              "                     True")

    a_mass, _ = solve_min_mass(m, p)
    if not np.allclose(a_mass, 0.0, atol=1e-6):
        failures.append("mass-optimal alpha is no longer zero at 250 Wh/kg")
        print("  [FAIL] mass-optimal alpha is zero at 250 Wh/kg")
    else:
        print("  [ok  ] mass-optimal alpha is zero at 250 Wh/kg"
              "             True")

    be = breakeven_specific_energy(m, p)
    for i, want in zip(range(4), (588.0, 637.0, 546.0, 424.0)):
        check(f"break-even, {PHASES[i]}", be[i], want, 1.0, "Wh/kg")

    # ----------------------------------------------------------------
    print("\n2. Dimensional consistency (scale an input, check the response)")
    print("   " + "-" * 66)

    # Fuel is TSFC[kg/(N h)] * T[N] * dt[s] / 3600[s/h]: linear in T and dt.
    m2 = Mission(thrust_n=m.thrust_n * 2.0)
    check("double thrust -> double fuel",
          fuel_mass(np.zeros(4), m2) / baseline, 2.0, 1e-9, "x")
    m3 = Mission(duration_s=m.duration_s * 3.0)
    check("triple duration -> triple fuel",
          fuel_mass(np.zeros(4), m3) / baseline, 3.0, 1e-9, "x")

    # Battery energy is alpha*T[N]*V[m/s]*dt[s]/(eta*3600): J -> Wh is /3600,
    # so doubling speed must double the energy, not quadruple it.
    m4 = Mission(speed_ms=m.speed_ms * 2.0)
    check("double speed -> double battery energy",
          battery_energy_wh(m.alpha_max, m4, p) / energy, 2.0, 1e-9, "x")

    # Pack mass is Wh / (Wh/kg): halving cell energy must double pack mass.
    p2 = Powertrain(p.eta_motor, p.cell_specific_energy / 2.0,
                    p.usable_fraction)
    check("halve cell energy -> double pack mass",
          battery_mass(m.alpha_max, m, p2) / pack, 2.0, 1e-9, "x")

    # A Wh/kWh slip anywhere would show up as a factor of 1000 here.
    joules = float(np.sum(m.alpha_max * m.thrust_n * m.speed_ms
                          * m.duration_s)) / p.eta_motor
    check("battery energy, J/3600 vs Wh", joules / 3600.0, energy, 1e-6, "Wh")

    # ----------------------------------------------------------------
    print("\n3. Energy balance: what the fuel saving is actually worth")
    print("   " + "-" * 66)

    # Propulsive work the battery delivers, phase by phase [J].
    work_j = m.alpha_max * m.thrust_n * m.speed_ms * m.duration_s
    # Fuel chemical energy displaced by that same electric share [J].
    fuel_saved_kg = (m.tsfc_kg_per_nh * m.alpha_max
                     * m.thrust_n * m.duration_s / 3600.0)
    chem_j = fuel_saved_kg * LHV_J_PER_KG

    print(f"   {'phase':<10}{'battery work':>14}{'fuel displaced':>16}"
          f"{'implied eta':>13}")
    print(f"   {'':<10}{'[MJ]':>14}{'[MJ chem]':>16}{'[%]':>13}")
    eta_implied = work_j / chem_j
    for i, name in enumerate(PHASES):
        print(f"   {name:<10}{work_j[i]/1e6:14.3f}{chem_j[i]/1e6:16.3f}"
              f"{100*eta_implied[i]:13.2f}")

    total_eta = work_j.sum() / chem_j.sum()
    print(f"   {'TOTAL':<10}{work_j.sum()/1e6:14.3f}{chem_j.sum()/1e6:16.3f}"
          f"{100*total_eta:13.2f}")

    # The implied figure is overall efficiency: thermal x propulsive. A
    # micro-turbojet runs about 8-16% thermal, and at 55 m/s against a jet
    # velocity of several hundred m/s its propulsive efficiency is poor, so
    # single-digit overall is expected. Anything outside 1-10% would mean the
    # TSFC table and the flight speed disagree with each other.
    ok = 0.01 <= total_eta <= 0.10
    print(f"\n  [{'ok  ' if ok else 'FAIL'}] implied overall efficiency "
          f"within 1-10% for a micro-turbojet")
    if not ok:
        failures.append("implied overall efficiency outside plausible band")

    # Closed form: eta_overall = V * 3600 / (TSFC * LHV). Independent of alpha.
    eta_closed = m.speed_ms * 3600.0 / (m.tsfc_kg_per_nh * LHV_J_PER_KG)
    check("implied eta matches closed form (loiter)",
          eta_implied[3], eta_closed[3], 1e-12, "-")

    # ----------------------------------------------------------------
    print("\n4. Break-even, derived a second way")
    print("   " + "-" * 66)

    # Physical reading: the pack has to match the energy the fuel actually
    # DELIVERS through this engine, not the fuel's raw heating value.
    delivered_wh_per_kg = eta_closed * LHV_WH_PER_KG
    be_from_energy = delivered_wh_per_kg / (p.eta_motor * p.usable_fraction)
    for i, name in enumerate(PHASES):
        check(f"break-even via delivered energy, {name}",
              be_from_energy[i], be[i], 1e-6, "Wh/kg")

    print(f"\n   Jet-A1 raw heating value            "
          f"{LHV_WH_PER_KG:9.0f} Wh/kg")
    print(f"   delivered as thrust work at loiter  "
          f"{delivered_wh_per_kg[3]:9.1f} Wh/kg")
    print(f"   required of the pack (motor+reserve)"
          f"{be[3]:9.1f} Wh/kg")

    # Numerical check: at exactly the break-even energy the optimiser should
    # be indifferent, so nudging either side must flip the loiter share.
    just_below = Powertrain(p.eta_motor, be[3] * 0.99, p.usable_fraction)
    just_above = Powertrain(p.eta_motor, be[3] * 1.01, p.usable_fraction)
    a_lo, _ = solve_min_mass(m, just_below)
    a_hi, _ = solve_min_mass(m, just_above)
    flipped = a_lo[3] < 1e-6 and a_hi[3] > m.alpha_max[3] - 1e-6
    print(f"\n  [{'ok  ' if flipped else 'FAIL'}] loiter share flips 0 -> "
          f"{m.alpha_max[3]:.2f} across the break-even point "
          f"({a_lo[3]:.3f} -> {a_hi[3]:.3f})")
    if not flipped:
        failures.append("loiter share does not flip across break-even")

    # ----------------------------------------------------------------
    print("\n" + "=" * 70)
    if failures:
        print(f"FAILED: {len(failures)} check(s)")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
