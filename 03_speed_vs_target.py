"""
Does the kicker's forward speed depend on where they aim?

The physical cost term in the model assumes the kicker selects forward speed
for a given target: eq. (5) is minimised over v_y, and eqs (2) and (3) then
determine v_x and v_z from v_y and the target. So v_y is the only free
variable, and it is v_y that must be tested. Reference [28] reports
experimentally that target position has no significant effect on ball
velocity; with `duration` retained by 01_fetch_penalties.py, that can be
checked directly on match data.

WHY NOT TOTAL SPEED

Total speed |v| is the obvious thing to compute and it is misleading here.
Reaching a higher target requires a larger vertical component whatever the
kicker intends, so |v| correlates with target height for kinematic reasons
alone. This script reports that correlation too, alongside the correlation
between the vertical component and height, so the artefact is visible rather
than hidden. Conclusions should be drawn from v_y.

Velocity is recovered exactly as in 02_build_data_xz.py: the penalty spot,
the endpoint and the flight time determine it in closed form under the
drag-free kinematics of eqs (1) and (3). Only attempts that reached the goal
plane as recorded are used, so every endpoint is a measured crossing and no
propagated coordinates enter the regression.

Input:  penalties_raw.json  (from the revised 01_fetch_penalties.py)
Output: printed correlations; nothing written to disk.
"""

import json
import numpy as np

YARD_TO_M = 0.9144
G = 9.81
GOAL_LINE_X = 120.0
GOAL_CENTRE_Y = 40.0
GOAL_Y_MIN, GOAL_Y_MAX = 36.0, 44.0
GOAL_Z_MIN, GOAL_Z_MAX = 0.0, 2.67
MIN_VY, MAX_VY = 12.0, 40.0


def velocity(location, end, duration):
    """(v_y, v_x, v_z) in m/s: forward, lateral, vertical. None if unusable.

    v_y is the forward speed, the decision variable in eq. (5).
    """
    if not duration or duration <= 0:
        return None
    t = float(duration)
    v_y = (end[0] - location[0]) * YARD_TO_M / t
    v_x = (end[1] - location[1]) * YARD_TO_M / t
    v_z = (end[2] * YARD_TO_M + 0.5 * G * t * t) / t
    return (v_y, v_x, v_z) if MIN_VY <= v_y <= MAX_VY else None


def pearson(u, v):
    """Correlation with a 95% confidence interval."""
    r = float(np.corrcoef(u, v)[0, 1])
    se = np.sqrt((1 - r * r) / (len(u) - 2))
    return r, r - 1.96 * se, r + 1.96 * se


def main(path='penalties_raw.json'):
    fwd, tot, vert, ax, z = [], [], [], [], []
    for p in json.load(open(path)):
        end = p.get('end_location')
        if not end or len(end) < 3 or not p.get('location'):
            continue
        if end[0] != GOAL_LINE_X:                      # measured crossing only
            continue
        if not (GOAL_Y_MIN <= end[1] <= GOAL_Y_MAX):
            continue
        if not (GOAL_Z_MIN <= end[2] <= GOAL_Z_MAX):
            continue
        v = velocity(p['location'], end, p.get('duration'))
        if v is None:
            continue
        v_y, v_x, v_z = v
        fwd.append(v_y)
        vert.append(v_z)
        tot.append(np.sqrt(v_y ** 2 + v_x ** 2 + v_z ** 2))
        ax.append(abs(end[1] - GOAL_CENTRE_Y) * YARD_TO_M)
        z.append(end[2] * YARD_TO_M)

    fwd, tot, vert = np.array(fwd), np.array(tot), np.array(vert)
    ax, z = np.array(ax), np.array(z)
    radial = np.hypot(ax, z)          # distance from the goal centre
    n = len(fwd)

    print(f"on-target attempts, measured crossings, usable flight time: {n}")
    print(f"  forward speed v_y   mean {fwd.mean():.2f}  sd {fwd.std():.2f} m/s")
    print(f"  total speed |v|     mean {tot.mean():.2f}  sd {tot.std():.2f} m/s")

    print("\nSINGLE CORRELATION — forward speed against distance from the centre")
    r, lo, hi = pearson(radial, fwd)
    print(f"  corr(v_y, sqrt(x^2 + z^2)) = {r:+.3f}   "
          f"95% CI [{lo:+.3f}, {hi:+.3f}]")
    print("  One number, but it weights lateral and vertical distance equally,")
    print("  which the split below shows the data do not support. Prefer the")
    print("  two separate correlations unless a single figure is needed.")

    print("\nTHE TEST — forward speed v_y, the decision variable in eq. (5)")
    for label, t in (("lateral offset |x|", ax), ("height z", z)):
        r, lo, hi = pearson(t, fwd)
        print(f"  corr(v_y, {label:18s}) = {r:+.3f}   "
              f"95% CI [{lo:+.3f}, {hi:+.3f}]")

    print("\nFOR COMPARISON — total speed |v|, which is NOT the decision variable")
    for label, t in (("lateral offset |x|", ax), ("height z", z)):
        r, lo, hi = pearson(t, tot)
        print(f"  corr(|v|, {label:18s}) = {r:+.3f}   "
              f"95% CI [{lo:+.3f}, {hi:+.3f}]")

    r, lo, hi = pearson(z, vert)
    print(f"\n  corr(v_z, height z) = {r:+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]")
    print("  A higher target requires a larger vertical component whatever the")
    print("  kicker intends, so |v| inherits part of this. It is why |v|")
    print("  correlates with height more strongly than v_y does, and why the")
    print("  test must be run on v_y.")


if __name__ == '__main__':
    main()
