% ========================================================================
% Power-split optimisation for a parallel hybrid-electric turbojet UAV
%
% READ THIS FIRST. The break-even specific energy computed at the end of
% this file (rho_be, about 424 Wh/kg at loiter) is an IDEALISED limiting
% case. It charges the battery only for the thrust work it delivers, as if
% electrical energy became thrust with no propulsive loss. Real layouts do
% not do that:
%
%   motor on the turbojet spool      ->  1650-2970 Wh/kg
%   motor on its own propeller       ->  about 566 Wh/kg
%   idealised, no propulsive loss    ->  424 Wh/kg   (what this file prints)
%
% The correction and its derivation are in architecture.py and in the
% README. This file is kept as the mirror of the thesis formulation, so it
% is deliberately NOT corrected -- it reproduces what the thesis did.
%
% MATLAB implementation matching the thesis model, extended with the mass
% closure. power_split.py is the reference implementation and is the one
% whose numbers appear in the README; this file is here because the
% original work was written in MATLAB and the structure should stay
% recognisable against the thesis appendix.
% ========================================================================

clc; clear; close all;

%% ---------------- Mission and powertrain (thesis values) ----------------
phases   = {'Takeoff','Climb','Cruise','Loiter'};
T        = [120; 90; 50; 30];        % required thrust [N]
dt       = [60; 300; 1800; 3600];    % phase duration [s]
TSFC     = [0.13; 0.12; 0.14; 0.18]; % thrust specific fuel consumption [kg/(N h)]
V        = 55;                       % flight speed [m/s]
alpha_ub = [0.10; 0.15; 0.40; 0.50]; % phase ceilings on electric share
alpha_lb = zeros(4,1);

eta      = 0.90;    % motor + ESC
rho_bat  = 250;     % cell specific energy [Wh/kg]
usable   = 0.80;    % usable fraction of installed pack (20% reserve)
E_max    = 2000;    % battery energy cap used in the thesis [Wh]

opts = optimoptions('fmincon','Algorithm','sqp','Display','off', ...
                    'OptimalityTolerance',1e-12);

%% ---------------- 1. The thesis problem --------------------------------
% Minimise fuel subject to the energy cap.
fuel = @(a) sum(TSFC .* (1 - a) .* T .* dt / 3600);
Ewh  = @(a) sum(a .* T .* V .* dt / (eta * 3600));

alpha0 = 0.5 * alpha_ub;
alpha  = fmincon(fuel, alpha0, [], [], [], [], alpha_lb, alpha_ub, ...
                 @(a) deal(Ewh(a) - E_max, []), opts);

baseline = fuel(zeros(4,1));
hybrid   = fuel(alpha);
E_used   = Ewh(alpha);
m_bat    = (E_used / usable) / rho_bat;

fprintf('\n[1] Thesis problem (minimise fuel, %.0f Wh cap)\n', E_max);
for i = 1:4
    fprintf('    %-9s alpha = %.3f   (bound %.3f)\n', ...
            phases{i}, alpha(i), alpha_ub(i));
end
fprintf('    baseline fuel   %6.2f kg\n', baseline);
fprintf('    hybrid fuel     %6.2f kg\n', hybrid);
fprintf('    saving          %6.1f %%\n', 100*(1 - hybrid/baseline));
fprintf('    battery energy  %6.1f Wh\n', E_used);
fprintf('    installed pack  %6.2f kg\n', m_bat);
fprintf('    on upper bounds: %d\n', all(abs(alpha - alpha_ub) < 1e-6));

%% ---------------- 2. Why the solver has nothing to do ------------------
% d(fuel)/d(alpha_i) is -TSFC_i*T_i*dt_i/3600 and is negative everywhere,
% so with the energy cap slack the optimum is simply the upper bounds.
% The fuel bought per Wh spent is TSFC_i*eta/V -- thrust and duration
% cancel, so the phase ranking depends on TSFC alone.
rate = TSFC * eta / V;                      % kg fuel per Wh
fprintf('\n[2] Fuel bought per Wh spent\n');
for i = 1:4
    fprintf('    %-9s %7.4f g/Wh\n', phases{i}, 1000*rate(i));
end

%% ---------------- 3. Mass closure --------------------------------------
% Weigh the battery that buys the saving.
m_tot = @(a) fuel(a) + (Ewh(a)/usable)/rho_bat;
alpha_m = fmincon(m_tot, alpha0, [], [], [], [], alpha_lb, alpha_ub, [], opts);

fprintf('\n[3] Minimise fuel + battery mass at %.0f Wh/kg\n', rho_bat);
fprintf('    optimal alpha   [%s]\n', num2str(alpha_m', '%6.3f'));
fprintf('    fuel            %6.2f kg\n', fuel(alpha_m));
fprintf('    battery         %6.2f kg\n', (Ewh(alpha_m)/usable)/rho_bat);
fprintf('    total           %6.2f kg\n', m_tot(alpha_m));
fprintf('    pure turbojet   %6.2f kg\n', baseline);

% Break-even: d(fuel + battery)/d(alpha_i) = 0  =>  rho = V/(eta*usable*TSFC_i)
rho_be = V ./ (eta * usable * TSFC);
fprintf('\n    Break-even cell specific energy:\n');
for i = 1:4
    fprintf('      %-9s %5.0f Wh/kg\n', phases{i}, rho_be(i));
end

fprintf('\n[4] What the thesis solution costs in mass\n');
fprintf('    fuel saved      %6.2f kg\n', baseline - hybrid);
fprintf('    battery added   %6.2f kg\n', m_bat);
fprintf('    net change      %+6.2f kg\n', m_bat - (baseline - hybrid));
fprintf('\n');
