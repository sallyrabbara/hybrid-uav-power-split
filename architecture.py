"""
Which propulsor the electricity drives, and why it decides everything.

Companion to `power_split.py`, for the same aircraft: a parallel
hybrid-electric micro-turbojet UAV of roughly 20-25 kg MTOW (thesis S4.8.3),
flying a four-phase ISR mission of 96 min at 55 m/s with 120 N peak thrust.

`power_split.py` computes a break-even battery specific energy of 424 Wh/kg
at loiter. That number carries a hidden assumption: it charges the battery
only for the *thrust work* it delivers, as if electrical energy became thrust
with no propulsive loss at all. Real hardware does not do that, and the size
of the error depends on what the motor is actually turning.

Two architectures, both called "parallel hybrid" in the literature:

  A. Shaft assist. The motor sits on the turbojet spool and helps drive the
     compressor. Electrical energy substitutes for fuel-derived shaft work in
     the same engine, and the exhaust is the same jet either way.

  B. Separate propulsor. The motor drives its own propeller or ducted fan
     alongside the turbojet. Electrical energy is converted to thrust by a
     device with its own, much better, propulsive efficiency at low speed.

The thesis does not specify which, and the answer differs by a factor of
four. This module derives both from the model's own assumptions, adding only
one new number: the turbojet's thermal efficiency.

Run:  python architecture.py
"""

from __future__ import annotations

import sys

import numpy as np

from power_split import (
    Mission, PHASES, Powertrain, breakeven_specific_energy,
    fuel_mass, battery_energy_wh, solve_fuel_only,
)

# Lower heating value of Jet-A1, the value used in the thesis.
LHV_J_PER_KG = 42.8e6
LHV_WH_PER_KG = LHV_J_PER_KG / 3600.0

# Small single-shaft turbojets of this class run roughly 8-18% thermal.
# Nothing here depends on picking one value; the range is swept instead.
THERMAL_EFFICIENCY_RANGE = (0.10, 0.14, 0.18)


def implied_overall_efficiency(mission: Mission) -> np.ndarray:
    """Overall efficiency the TSFC table already implies, per phase.

    Thrust work out over fuel chemical energy in:

        eta_overall = V * 3600 / (TSFC * LHV)

    This is not a new assumption. It is forced by the TSFC values and the
    flight speed that `power_split.py` already uses.
    """
    return mission.speed_ms * 3600.0 / (mission.tsfc_kg_per_nh * LHV_J_PER_KG)


def implied_propulsive_efficiency(mission: Mission,
                                  thermal_efficiency: float) -> np.ndarray:
    """Split the overall efficiency into thermal x propulsive.

    Overall efficiency is the product of the two, so fixing one fixes the
    other. At 55 m/s against a jet velocity of several hundred m/s a
    turbojet's propulsive efficiency is poor, and this returns numbers in
    the 14-39% range, which is the expected band.
    """
    return implied_overall_efficiency(mission) / thermal_efficiency


def breakeven_shaft_assist(powertrain: Powertrain,
                           thermal_efficiency: float) -> float:
    """Architecture A: motor on the turbojet spool.

        rho_min = eta_thermal * LHV / (eta_motor * usable_fraction * 3600)

    Both TSFC and flight speed cancel out of this expression, so unlike the
    idealised figure in the README the answer is a single number rather than
    one per phase. The reason is physical: when the motor assists the same
    shaft, electrical energy and fuel energy are competing to do the same
    job, and the exchange rate between them is simply how much shaft work
    the engine extracts per kilogram of fuel. The jet, and therefore the
    propulsive efficiency, is common to both paths and cancels.

    One consequence is worth stating because it is counterintuitive: a
    *better* turbojet raises the break-even. A more thermally efficient
    engine gets more shaft work out of each kilogram of fuel, which makes
    fuel a harder competitor for the battery to beat.
    """
    return (thermal_efficiency * LHV_J_PER_KG
            / (powertrain.eta_motor * powertrain.usable_fraction * 3600.0))


def breakeven_separate_propulsor(mission: Mission, powertrain: Powertrain,
                                 propulsive_efficiency: float) -> np.ndarray:
    """Architecture B: motor drives its own propeller or fan.

        rho_min,i = V / (eta_motor * eta_prop * usable_fraction * TSFC_i)

    Here the electric path has its own propulsive efficiency, and a propeller
    at 55 m/s is far better than a jet at the same speed. This is the README
    formula divided by eta_prop, and it recovers that formula exactly when
    eta_prop is 1.
    """
    return (breakeven_specific_energy(mission, powertrain)
            / propulsive_efficiency)


def shaft_to_thrust_ratio(mission: Mission,
                          thermal_efficiency: float) -> np.ndarray:
    """How much more energy architecture A needs than the idealised model.

    Derived independently of the efficiency split, by asking how much shaft
    work the displaced fuel would have produced:

        ratio = TSFC * LHV * eta_thermal / (3600 * V)

    It must equal 1 / eta_propulsive. The two agreeing is the check that the
    bookkeeping is right.
    """
    return (mission.tsfc_kg_per_nh * LHV_J_PER_KG * thermal_efficiency
            / (3600.0 * mission.speed_ms))


# --------------------------------------------------------------------------

# The thesis text (S3.7) and the Appendix A code state different upper bounds
# on the electric share. Both are listed here because the comparison, not
# either one alone, is what shows what a bound on alpha actually encodes.
ALPHA_UB_APPENDIX_A = np.array([0.10, 0.15, 0.40, 0.50])
ALPHA_UB_THESIS_TEXT = np.array([0.30, 0.30, 0.80, 0.80])


def electric_propulsive_power(mission: Mission,
                              alpha_ub: np.ndarray) -> np.ndarray:
    """Electric share of propulsive power, phase by phase, at the bound.

    The thesis defines a motor-power constraint (S3.6.2, alpha_i * P_req,i <=
    P_motor,max) but never assigns P_motor,max a value, and the Appendix A
    script never passes such a constraint to fmincon -- only the bounds and
    the battery cap. So the bounds are standing in for the motor rating.
    This recovers the rating they imply.
    """
    return alpha_ub * mission.thrust_n * mission.speed_ms


def implied_motor_rating(mission: Mission, alpha_ub: np.ndarray) -> float:
    """The motor must cover the worst phase, so the rating is the maximum."""
    return float(np.max(electric_propulsive_power(mission, alpha_ub)))


def implied_shaft_power(mission: Mission, alpha_ub: np.ndarray,
                        thermal_efficiency: float) -> np.ndarray:
    """What a spool-mounted motor must actually turn to deliver that share.

    Under architecture A the motor adds shaft work to the compressor, not
    thrust, so it must supply the propulsive share divided by the propulsive
    efficiency. This is the number that decides whether a bound is physically
    reachable on a 20-25 kg airframe.
    """
    eta_p = implied_propulsive_efficiency(mission, thermal_efficiency)
    return electric_propulsive_power(mission, alpha_ub) / eta_p


def main() -> int:
    mission, powertrain = Mission(), Powertrain()
    failures: list[str] = []

    print("=" * 72)
    print("What the electricity drives, and what it costs")
    print("=" * 72)

    overall = implied_overall_efficiency(mission)
    print("\n[1] Overall efficiency the TSFC table already implies")
    for i, name in enumerate(PHASES):
        print(f"    {name:<10}{100 * overall[i]:6.2f} %")

    print("\n[2] Propulsive efficiency, once a thermal efficiency is assumed")
    print(f"    {'eta_th':>8}" + "".join(f"{n[:7]:>10}" for n in PHASES))
    for eta_th in THERMAL_EFFICIENCY_RANGE:
        eta_p = implied_propulsive_efficiency(mission, eta_th)
        print(f"    {100 * eta_th:7.0f}%" + "".join(f"{100 * v:9.1f}%"
                                                    for v in eta_p))

    print("\n[3] Break-even cell specific energy [Wh/kg]")
    idealised = breakeven_specific_energy(mission, powertrain)
    print(f"    {'':>16}" + "".join(f"{n[:7]:>10}" for n in PHASES))
    print(f"    {'idealised':>16}" + "".join(f"{v:10.0f}" for v in idealised)
          + "   <- README, assumes no propulsive loss")
    for eta_th in THERMAL_EFFICIENCY_RANGE:
        rho = breakeven_shaft_assist(powertrain, eta_th)
        label = f"A, eta_th={100 * eta_th:.0f}%"
        print(f"    {label:>16}" + "".join(f"{rho:10.0f}" for _ in PHASES))
    for eta_prop in (0.70, 0.75, 0.80):
        rho = breakeven_separate_propulsor(mission, powertrain, eta_prop)
        label = f"B, eta_p={100 * eta_prop:.0f}%"
        print(f"    {label:>16}" + "".join(f"{v:10.0f}" for v in rho))

    print("\n[4] What the alpha bounds imply about the motor")
    print("    A bound on alpha is a motor rating in disguise. Recovering it:")
    print(f"    {'bound set':<18}{'phase':>9}{'P_elec':>10}{'P_shaft':>10}")
    for label, ub in (("Appendix A code", ALPHA_UB_APPENDIX_A),
                      ("thesis text S3.7", ALPHA_UB_THESIS_TEXT)):
        p_e = electric_propulsive_power(mission, ub)
        p_s = implied_shaft_power(mission, ub, 0.14)
        for i, name in enumerate(PHASES):
            lead = label if i == 0 else ""
            print(f"    {lead:<18}{name:>9}{p_e[i]:9.0f} W{p_s[i]:9.0f} W")
        print(f"    {'':<18}{'-> motor':>9}{implied_motor_rating(mission, ub):9.0f} W"
              f"{p_s.max():9.0f} W  on the spool")
    print("    Shaft column is at eta_th = 14%. Both sets vary across phases")
    print("    by the same ratio, so each is one fixed motor, not a physical")
    print("    argument: Appendix A is a ~1.1 kW machine, S3.7 a ~2.2 kW one.")
    print("    NOT modelled: compressor surge margin, which is the constraint")
    print("    that actually caps electrical assist into a spool.")

    print("\n[5] Checks")

    # The shaft-assist break-even must not depend on phase.
    rho_a = breakeven_shaft_assist(powertrain, 0.14)
    spread = 0.0  # single scalar by construction; assert the derivation holds
    for i, name in enumerate(PHASES):
        eta_p = implied_propulsive_efficiency(mission, 0.14)[i]
        from_division = idealised[i] / eta_p
        spread = max(spread, abs(from_division - rho_a))
    ok = spread < 1e-6
    print(f"    [{'ok  ' if ok else 'FAIL'}] shaft-assist break-even is "
          f"phase-independent (spread {spread:.2e} Wh/kg)")
    if not ok:
        failures.append("shaft-assist break-even varies by phase")

    # Independent derivation must agree.
    for eta_th in THERMAL_EFFICIENCY_RANGE:
        ratio = shaft_to_thrust_ratio(mission, eta_th)
        inverse = 1.0 / implied_propulsive_efficiency(mission, eta_th)
        ok = np.allclose(ratio, inverse, rtol=1e-12)
        print(f"    [{'ok  ' if ok else 'FAIL'}] shaft-work accounting matches "
              f"1/eta_propulsive at eta_th={100 * eta_th:.0f}%")
        if not ok:
            failures.append(f"shaft-work cross-check failed at {eta_th}")

    # Architecture B must collapse onto the README formula at eta_prop = 1.
    ok = np.allclose(breakeven_separate_propulsor(mission, powertrain, 1.0),
                     idealised, rtol=1e-12)
    print(f"    [{'ok  ' if ok else 'FAIL'}] architecture B reduces to the "
          f"published formula when eta_prop = 1")
    if not ok:
        failures.append("architecture B does not reduce to the published form")

    # Propulsive efficiency must stay physical across the swept range.
    worst = max(implied_propulsive_efficiency(mission, e).max()
                for e in THERMAL_EFFICIENCY_RANGE)
    ok = worst <= 1.0
    print(f"    [{'ok  ' if ok else 'FAIL'}] implied propulsive efficiency "
          f"never exceeds 1 (max {100 * worst:.1f}%)")
    if not ok:
        failures.append("implied propulsive efficiency exceeds unity")

    # Each bound set must be consistent with ONE motor: the phase-to-phase
    # spread of required electric power must be the same for both, or they
    # encode different physics rather than different motor sizes.
    spreads = [electric_propulsive_power(mission, ub).max()
               / electric_propulsive_power(mission, ub).min()
               for ub in (ALPHA_UB_APPENDIX_A, ALPHA_UB_THESIS_TEXT)]
    ok = abs(spreads[0] - spreads[1]) < 1e-9
    print(f"    [{'ok  ' if ok else 'FAIL'}] both bound sets describe one "
          f"fixed motor each (spread {spreads[0]:.2f} either way)")
    if not ok:
        failures.append("bound sets do not scale as a single motor rating")

    # The published result must come from the Appendix A bounds, not S3.7.
    ok = np.allclose(mission.alpha_max, ALPHA_UB_APPENDIX_A, rtol=1e-12)
    print(f"    [{'ok  ' if ok else 'FAIL'}] the model uses the Appendix A "
          f"bounds, which is what the README reports")
    if not ok:
        failures.append("mission bounds no longer match Appendix A")

    # The README reports what the S3.7 bounds would have produced. Solve it
    # here so CI reproduces those numbers instead of taking them on trust.
    alt = Mission()
    alt.alpha_max = ALPHA_UB_THESIS_TEXT.copy()
    a_alt, _ = solve_fuel_only(alt, powertrain, 2000.0)
    saving = 100.0 * (1.0 - fuel_mass(a_alt, alt) / fuel_mass(np.zeros(4), alt))
    e_alt = battery_energy_wh(a_alt, alt, powertrain)
    ok = abs(saving - 55.1) < 0.1
    print(f"    [{'ok  ' if ok else 'FAIL'}] S3.7 bounds give the "
          f"{saving:.1f}% saving the README quotes")
    if not ok:
        failures.append("S3.7 saving does not match the README")

    ok = abs(e_alt - 2000.0) < 1.0
    print(f"    [{'ok  ' if ok else 'FAIL'}] and drive the battery cap to "
          f"its limit ({e_alt:.0f} Wh of 2000)")
    if not ok:
        failures.append("S3.7 case does not bind the battery cap")

    ok = abs(a_alt[2] - 0.349) < 0.002 and a_alt[2] < alt.alpha_max[2] - 1e-6
    print(f"    [{'ok  ' if ok else 'FAIL'}] with cruise interior at "
          f"{a_alt[2]:.3f}, so the solver has a real trade there")
    if not ok:
        failures.append("S3.7 cruise share is not the interior value quoted")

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
