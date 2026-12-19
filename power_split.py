"""
Power-split optimisation for a parallel hybrid-electric turbojet UAV.

Extends the mission-level model from the B.Sc. thesis "Analytical Optimization
of Power Split in a Hybrid-Electric Turbojet UAV" (Warsaw University of
Technology, 2026) with the one thing that work deliberately left out: the mass
of the battery that buys the fuel saving.

The thesis isolates the propulsion energy trade and reports a 42.4% fuel
reduction. That number is correct for its own assumptions. What it cannot
answer, by construction, is whether the aircraft got lighter -- and once the
battery is weighed, the answer at today's cell chemistry is no.

Run:  python power_split.py
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS, exist_ok=True)

PHASES = ("Takeoff", "Climb", "Cruise", "Loiter")

# Stamped on every figure so a plot that gets detached from this repository --
# screenshotted into a slide, forwarded as an SVG -- still says what aircraft
# it describes and at what scale. MTOW is the thesis figure (S4.8.3).
FIGURE_CAPTION = (
    "Parallel hybrid-electric micro-turbojet UAV, approx. 20-25 kg MTOW  |  "
    "four-phase ISR mission: 96 min at 55 m/s, 120 N peak thrust"
)


# --------------------------------------------------------------------------
# Mission and powertrain definition (thesis values)
# --------------------------------------------------------------------------

@dataclass
class Mission:
    """Four quasi-steady phases, as in the thesis."""

    thrust_n: np.ndarray = field(
        default_factory=lambda: np.array([120.0, 90.0, 50.0, 30.0]))
    duration_s: np.ndarray = field(
        default_factory=lambda: np.array([60.0, 300.0, 1800.0, 3600.0]))
    tsfc_kg_per_nh: np.ndarray = field(
        default_factory=lambda: np.array([0.13, 0.12, 0.14, 0.18]))
    speed_ms: float = 55.0

    # Phase-dependent ceilings on electric share. Takeoff and climb are held
    # low because the turbojet is near its design point there and a motor
    # sized for those few seconds would be dead weight for the rest of the
    # flight.
    alpha_max: np.ndarray = field(
        default_factory=lambda: np.array([0.10, 0.15, 0.40, 0.50]))


@dataclass
class Powertrain:
    eta_motor: float = 0.90           # motor + ESC, lumped
    cell_specific_energy: float = 250.0   # Wh/kg
    usable_fraction: float = 0.80     # 20% reserve, as in the thesis


def fuel_mass(alpha: np.ndarray, m: Mission) -> float:
    """Mission fuel burn [kg]. Linear and strictly decreasing in every alpha."""
    return float(np.sum(m.tsfc_kg_per_nh * (1.0 - alpha)
                        * m.thrust_n * m.duration_s / 3600.0))


def battery_energy_wh(alpha: np.ndarray, m: Mission, p: Powertrain) -> float:
    """Electrical energy drawn from the pack [Wh]."""
    return float(np.sum(alpha * m.thrust_n * m.speed_ms * m.duration_s
                        / (p.eta_motor * 3600.0)))


def battery_mass(alpha: np.ndarray, m: Mission, p: Powertrain) -> float:
    """Installed pack mass [kg], including the unusable reserve."""
    usable = battery_energy_wh(alpha, m, p)
    installed = usable / p.usable_fraction
    return installed / p.cell_specific_energy


# --------------------------------------------------------------------------
# 1. The thesis problem, and why SQP has nothing to do
# --------------------------------------------------------------------------

def solve_fuel_only(m: Mission, p: Powertrain, e_max_wh: float):
    """Minimise fuel subject to a battery energy cap -- the thesis problem."""
    cons = [{"type": "ineq",
             "fun": lambda a: e_max_wh - battery_energy_wh(a, m, p)}]
    bounds = [(0.0, ub) for ub in m.alpha_max]
    x0 = 0.5 * m.alpha_max
    res = minimize(lambda a: fuel_mass(a, m), x0, method="SLSQP",
                   bounds=bounds, constraints=cons,
                   options={"ftol": 1e-12, "maxiter": 300})
    return res.x, res


def marginal_exchange_rate(m: Mission, p: Powertrain) -> np.ndarray:
    """Fuel saved per unit of battery energy spent, per phase [kg/Wh].

    d(fuel)/d(alpha_i)  = -TSFC_i * T_i * dt_i / 3600
    d(energy)/d(alpha_i) =  T_i * V * dt_i / (eta * 3600)

    Their ratio is TSFC_i * eta / V -- thrust and duration cancel exactly.
    So the ranking of phases by "fuel bought per Wh" depends on TSFC alone,
    and the optimal policy under a scarce battery is simply: fill the phase
    with the worst TSFC first. For this mission that is loiter, then cruise,
    then takeoff, then climb.
    """
    return m.tsfc_kg_per_nh * p.eta_motor / m.speed_ms


# --------------------------------------------------------------------------
# 2. Closing the mass loop
# --------------------------------------------------------------------------

def total_propulsion_mass(alpha: np.ndarray, m: Mission, p: Powertrain) -> float:
    return fuel_mass(alpha, m) + battery_mass(alpha, m, p)


def solve_min_mass(m: Mission, p: Powertrain):
    """Minimise fuel + battery mass. No energy cap: the mass penalty is the
    constraint, which is the honest way to pose it once you are willing to
    weigh the pack."""
    bounds = [(0.0, ub) for ub in m.alpha_max]
    x0 = 0.5 * m.alpha_max
    res = minimize(lambda a: total_propulsion_mass(a, m, p), x0,
                   method="SLSQP", bounds=bounds,
                   options={"ftol": 1e-12, "maxiter": 300})
    return res.x, res


def breakeven_specific_energy(m: Mission, p: Powertrain) -> np.ndarray:
    """Cell specific energy at which electrifying a phase stops costing mass.

    Setting d(fuel + battery)/d(alpha_i) = 0 gives

        rho_min,i = V / (eta * usable_fraction * TSFC_i)

    Below this, every gram of battery saves less than a gram of fuel and the
    optimiser correctly drives alpha_i to zero.
    """
    return m.speed_ms / (p.eta_motor * p.usable_fraction * m.tsfc_kg_per_nh)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def figure_energy_sweep(m: Mission, p: Powertrain):
    caps = np.linspace(50.0, 2200.0, 60)
    alphas = np.array([solve_fuel_only(m, p, c)[0] for c in caps])
    fuels = np.array([fuel_mass(a, m) for a in alphas])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3))
    colors = ["#1f3b5c", "#c1542d", "#2f7a52", "#7a3f8f"]
    for i, name in enumerate(PHASES):
        ax1.plot(caps, alphas[:, i], lw=1.9, color=colors[i], label=name)
        ax1.axhline(m.alpha_max[i], ls=":", lw=0.8, color=colors[i])
    ax1.set_xlabel("battery energy available [Wh]")
    ax1.set_ylabel(r"optimal electric share $\alpha$")
    ax1.set_title("Where a scarce battery gets spent", loc="left", fontsize=11)
    fig.text(0.006, 0.012, FIGURE_CAPTION, fontsize=7.5, color="#666")
    ax1.legend(frameon=False, fontsize=9)
    ax1.grid(alpha=0.25)

    ax2.plot(caps, fuels, lw=2.0, color="#1f3b5c")
    ax2.axhline(fuel_mass(np.zeros(4), m), ls="--", lw=1.2, color="#b3202a")
    ax2.text(caps[2], fuel_mass(np.zeros(4), m) - 0.25,
             "pure turbojet", color="#b3202a", fontsize=9)
    ax2.set_xlabel("battery energy available [Wh]")
    ax2.set_ylabel("mission fuel [kg]")
    ax2.set_title("Diminishing returns past the bounds", loc="left", fontsize=11)
    ax2.grid(alpha=0.25)

    fig.tight_layout(rect=(0.0, 0.035, 1.0, 1.0))
    path = os.path.join(RESULTS, "energy_sweep.svg")
    fig.savefig(path)
    plt.close(fig)
    return caps, alphas, fuels, path


def figure_mass_closure(m: Mission, p: Powertrain):
    rhos = np.linspace(150.0, 700.0, 60)
    fuel_m, batt_m, total_m = [], [], []
    for rho in rhos:
        pp = Powertrain(p.eta_motor, rho, p.usable_fraction)
        a, _ = solve_min_mass(m, pp)
        fuel_m.append(fuel_mass(a, m))
        batt_m.append(battery_mass(a, m, pp))
        total_m.append(fuel_m[-1] + batt_m[-1])

    baseline = fuel_mass(np.zeros(4), m)

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.plot(rhos, total_m, lw=2.1, color="#1f3b5c",
            label="fuel + battery, optimised")
    ax.plot(rhos, fuel_m, lw=1.5, ls="--", color="#2f7a52", label="fuel only")
    ax.plot(rhos, batt_m, lw=1.5, ls=":", color="#7a3f8f", label="battery only")
    ax.axhline(baseline, color="#b3202a", lw=1.3, ls="--")
    ax.text(rhos[1], baseline + 0.15, "pure turbojet (10.06 kg)",
            color="#b3202a", fontsize=9)

    be = breakeven_specific_energy(m, p)
    ax.axvline(be.min(), color="#555", lw=1.0)
    # Placed to the left of the line, at mid-height: below the baseline and
    # above the battery curve, which is flat at zero until the break-even.
    # Keep it data-driven so it stays clear if the numbers move.
    ax.text(be.min() - 10.0, baseline * 0.5,
            f"loiter breaks even\nat {be.min():.0f} Wh/kg",
            fontsize=9, color="#333", ha="right", va="center",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2.0))

    ax.set_xlabel("cell specific energy [Wh/kg]")
    ax.set_ylabel("propulsion consumable mass [kg]")
    ax.set_title("Hybridisation only pays once the pack is light enough",
                 loc="left", fontsize=11)
    fig.text(0.006, 0.012, FIGURE_CAPTION, fontsize=7.5, color="#666")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout(rect=(0.0, 0.035, 1.0, 1.0))
    path = os.path.join(RESULTS, "mass_closure.svg")
    fig.savefig(path)
    plt.close(fig)
    return rhos, total_m, path


# --------------------------------------------------------------------------

def main():
    m, p = Mission(), Powertrain()
    baseline = fuel_mass(np.zeros(4), m)

    print("=" * 72)
    print("Parallel hybrid-electric turbojet UAV: power-split optimisation")
    print("=" * 72)

    # --- 1. reproduce the thesis ------------------------------------------
    alpha, res = solve_fuel_only(m, p, e_max_wh=2000.0)
    hybrid = fuel_mass(alpha, m)
    energy = battery_energy_wh(alpha, m, p)
    print("\n[1] Thesis problem reproduced (minimise fuel, 2000 Wh cap)")
    print(f"    {'phase':<10}{'alpha':>8}{'bound':>8}")
    for i, name in enumerate(PHASES):
        print(f"    {name:<10}{alpha[i]:8.3f}{m.alpha_max[i]:8.3f}")
    print(f"    baseline fuel      {baseline:7.2f} kg")
    print(f"    hybrid fuel        {hybrid:7.2f} kg")
    print(f"    saving             {100*(1-hybrid/baseline):7.1f} %")
    print(f"    battery energy     {energy:7.1f} Wh")
    print(f"    installed pack     {battery_mass(alpha, m, p):7.2f} kg")
    at_bound = np.allclose(alpha, m.alpha_max, atol=1e-6)
    print(f"    solution sits on the upper bounds: {at_bound}")

    # --- 2. why ------------------------------------------------------------
    rate = marginal_exchange_rate(m, p)
    print("\n[2] Marginal exchange rate (fuel bought per Wh spent)")
    print(f"    {'phase':<10}{'g fuel / Wh':>14}{'rank':>6}")
    order = np.argsort(-rate)
    rank = {idx: r + 1 for r, idx in enumerate(order)}
    for i, name in enumerate(PHASES):
        print(f"    {name:<10}{1000*rate[i]:14.4f}{rank[i]:6d}")
    print("    Thrust and duration cancel: the ranking is TSFC alone.")

    # --- 3. energy sweep ---------------------------------------------------
    caps, alphas, fuels, p1 = figure_energy_sweep(m, p)
    print("\n[3] Battery energy sweep: order in which phases fill up")
    for cap in (100.0, 300.0, 700.0, 1200.0, 1609.0, 2000.0):
        a, _ = solve_fuel_only(m, p, cap)
        shares = "  ".join(f"{n[:3]}={v:4.2f}" for n, v in zip(PHASES, a))
        print(f"    {cap:7.0f} Wh   {shares}   fuel {fuel_mass(a, m):5.2f} kg")
    print(f"    -> {p1}")

    # --- 4. mass closure ---------------------------------------------------
    a_mass, _ = solve_min_mass(m, p)
    print("\n[4] Mass closure: minimise fuel + battery at 250 Wh/kg")
    print(f"    optimal alpha      {np.round(a_mass, 4)}")
    print(f"    fuel               {fuel_mass(a_mass, m):7.2f} kg")
    print(f"    battery            {battery_mass(a_mass, m, p):7.2f} kg")
    print(f"    total              {total_propulsion_mass(a_mass, m, p):7.2f} kg")
    print(f"    pure turbojet      {baseline:7.2f} kg")

    be = breakeven_specific_energy(m, p)
    print("\n    Break-even cell specific energy, per phase:")
    for i, name in enumerate(PHASES):
        print(f"      {name:<10}{be[i]:7.0f} Wh/kg")

    rhos, totals, p2 = figure_mass_closure(m, p)
    print(f"    -> {p2}")

    # sanity: what the thesis-bound solution weighs
    print("\n[5] What the thesis solution actually costs in mass")
    print(f"    fuel saved         {baseline - hybrid:7.2f} kg")
    print(f"    battery added      {battery_mass(alpha, m, p):7.2f} kg")
    net = battery_mass(alpha, m, p) - (baseline - hybrid)
    print(f"    net change         {net:+7.2f} kg")
    print()


if __name__ == "__main__":
    main()
