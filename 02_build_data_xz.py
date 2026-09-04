"""
Stage 2 of 2: convert the raw penalty records from Stage 1 into the
(N,2) array of on-target (x,z) locations, in metres, that the
fitting/plotting code expects.

Input:  penalties_raw.json  (produced by 01_fetch_penalties.py)
Output: data_xz.npy         (N,2) float array, columns = (x, z) in metres

Coordinate conversion, and why:
  StatsBomb's pitch coordinate system is 120 (length) x 80 (width) units,
  which corresponds to a real pitch in yards (i.e. 1 unit = 1 yard); the
  goal line is at x=120, goal centre at y=40, goal width 8 yards (so the
  frame spans y in [36,44]), and shot end_location gives [x, y, z] with
  z as height in the same yard-based units. We convert to:
    x_metres = (y - 40) * 0.9144      # lateral offset from goal centre
    z_metres = z * 0.9144             # height above the ground
  (0.9144 m/yard is the exact yard-to-metre conversion.)

"On-target" filtering: a shot is kept only if it stayed within the goal
frame (36 <= y <= 44 and 0 <= z <= 2.67 yards, i.e. within the posts and
below the crossbar with a little slack for StatsBomb's own rounding).
Shots that missed the frame entirely are execution errors, not a chosen
target, and are excluded.

------------------------------------------------------------------------
ENDPOINT CORRECTION (new)

end_location[0] is the position along the pitch axis at which the record
was taken. It equals the goal line (120) only when the ball reached the
goal plane. For saved attempts it is instead the point at which the
goalkeeper contacted the ball: 267 of 282 saves stop a mean 0.80 m short.
Earlier versions of this script read only end_location[1] and [2], so
these entered the fit as though they were goal-plane crossings -- 21% of
the on-target sample measuring a different physical quantity.

We reconstruct the trajectory and propagate it to the goal plane. The
penalty spot, the endpoint and the recorded flight time determine the
initial velocity in closed form under the drag-free kinematics of eqs (1)
and (3):

    vx = (x1 - x0)/t,   vy = (y1 - y0)/t,   vz = (z1 + g t^2 / 2)/t

and the ball reaches the plane at t_g = (120 - x0)/vx. Equivalently,
eq. (3) gives v_z = v_y z/d + g d/2 v_y, which on substituting
T = d/v_y from eq. (1) is v_z = z/T + g T/2 -- the same expression. This
therefore uses the manuscript's own kinematics rather than a new model.

Note the lateral result needs no flight time at all: horizontal motion is
uniform, so it follows from geometry. Time enters only through the height,
and the lateral correction is the larger one (mean 0.174 m against roughly
0.03 m), so most of the correction carries no timing assumption.

The alternative of simply dropping intercepted records was considered and
rejected: it discards 21% of the sample and conditions it on the
goalkeeper having failed to intercept, since keepers reach central
attempts more often (dropped records average 2.22 m lateral displacement
against 2.49 m for those retained). For the record, fitted coefficients
move by under 4% between the two treatments, so this choice does not
change the conclusions -- it avoids having to defend a selection effect.
Setting MODE = 'exclude' below reproduces that comparison.

Attempts recorded as striking the frame ('Post') are held out under both
modes: the endpoint is the point of contact with the post or crossbar
rather than a free-flight endpoint, and under the raw filter they split
23 inside the frame and 26 outside on rounding alone.

Records whose flight time is missing, zero, or implies a speed outside
MIN_VX to MAX_VX are dropped rather than patched with an assumed speed.
The bounds are a judgement, not a derivation: they exist to catch
durations that plainly do not describe ball flight. They affect ~0.7% of
records; the count is reported so it can be stated in Methods.

This requires the `duration` field, which the revised
01_fetch_penalties.py retains. If it is absent the script says so and
tells you to refetch.

Reported sample: 1,481 raw records give 1,353 on-target endpoints, of
which 1,082 reached the goal plane as recorded and 271 were propagated
from an interception.

------------------------------------------------------------------------
IS `duration` REALLY BALL FLIGHT TIME?

StatsBomb does not document `duration` as ball flight specifically, so the
script also reports the recovered speeds and launch angles. If the field
measured the interval between logged events rather than ball flight, these
would be incoherent; they are not. Quote these figures in the Methods
paragraph that justifies the correction. For reference, measured penalty
velocities of 16.5-19.1 m/s are reported by Timmis, Turner & van Paridon
(2014), PLoS ONE 9(12):e115179.
"""

import json
import numpy as np

MODE = 'extrapolate'          # the treatment used in the paper.
                              # 'exclude' drops intercepted records instead,
                              # retained only to reproduce the robustness check.

YARD_TO_M = 0.9144
G = 9.81
GOAL_LINE_X = 120.0
GOAL_CENTRE_Y = 40.0
GOAL_Y_MIN, GOAL_Y_MAX = 36.0, 44.0
GOAL_Z_MIN, GOAL_Z_MAX = 0.0, 2.67
LAUNCH_HEIGHT = 0.0           # m; the ball leaves the ground, as in eq. (3)
MIN_VX, MAX_VX = 12.0, 40.0   # m/s, plausibility filter on recovered speed


def initial_velocity(location, end, duration):
    """Initial velocity (m/s) in closed form, or None if unusable."""
    if not duration or duration <= 0:
        return None
    sx, sy = location[0], location[1]
    t = float(duration)
    vx = (end[0] - sx) * YARD_TO_M / t
    vy = (end[1] - sy) * YARD_TO_M / t
    vz = (end[2] * YARD_TO_M - LAUNCH_HEIGHT + 0.5 * G * t * t) / t
    return (vx, vy, vz) if MIN_VX <= vx <= MAX_VX else None


def propagate_to_plane(location, velocity):
    """Crossing point at the goal plane, in yards, as (y, z_yards)."""
    sx, sy = location[0], location[1]
    vx, vy, vz = velocity
    t_g = (GOAL_LINE_X - sx) * YARD_TO_M / vx
    y_g = sy + vy * t_g / YARD_TO_M
    z_g = LAUNCH_HEIGHT + vz * t_g - 0.5 * G * t_g * t_g
    return y_g, z_g / YARD_TO_M


def penalty_to_xz(p):
    """Return (x_metres, z_metres, on_target, status) for one raw record.

    status is one of: 'goal_plane', 'extrapolated', 'no_height',
    'frame_contact', 'intercepted', 'no_flight_time'.
    """
    end = p.get('end_location')
    if not end:
        return None, None, False, 'no_height'
    if len(end) < 3:
        return None, None, False, 'no_height'
    if p.get('outcome') == 'Post':
        return None, None, False, 'frame_contact'

    if end[0] == GOAL_LINE_X:
        y, z, status = end[1], end[2], 'goal_plane'
    elif MODE == 'exclude':
        return None, None, False, 'intercepted'
    else:
        v = initial_velocity(p['location'], end, p.get('duration'))
        if v is None:
            return None, None, False, 'no_flight_time'
        y, z = propagate_to_plane(p['location'], v)
        status = 'extrapolated'

    on_target = (GOAL_Y_MIN <= y <= GOAL_Y_MAX) and (GOAL_Z_MIN <= z <= GOAL_Z_MAX)
    return (y - GOAL_CENTRE_Y) * YARD_TO_M, z * YARD_TO_M, on_target, status


def build_data_xz(penalties):
    rows, players, matches, sources = [], [], [], []
    n = {k: 0 for k in ('no_height', 'frame_contact', 'intercepted',
                        'no_flight_time', 'off_target',
                        'goal_plane', 'extrapolated')}

    for p in penalties:
        x_m, z_m, on_target, status = penalty_to_xz(p)
        if x_m is None:
            n[status] += 1
            continue
        if on_target:
            rows.append((x_m, z_m))
            players.append(p.get('player'))
            matches.append(p.get('match_id'))
            sources.append(status)
            n[status] += 1
        else:
            n['off_target'] += 1

    data = np.array(rows, dtype=float)
    print(f"total penalty records: {len(penalties)}")
    print(f"  no height component (dropped): {n['no_height']}")
    print(f"  frame contact 'Post' (held out): {n['frame_contact']}")
    if MODE == 'exclude':
        print(f"  intercepted before goal plane (dropped): {n['intercepted']}")
    else:
        print(f"  intercepted, recovered by extrapolation: {n['extrapolated']}")
        print(f"  intercepted, no usable flight time (dropped): {n['no_flight_time']}")
    print(f"  off-target (excluded, execution error): {n['off_target']}")
    print(f"  on-target (kept): {len(data)}")
    if MODE != 'exclude':
        print(f"    of which reached the goal plane as recorded: {n['goal_plane']}")
        print(f"    of which propagated from an interception:    {n['extrapolated']}")
    return data, players, matches, sources


def report_speeds(penalties):
    """Diagnostic: recovered launch velocities, to check `duration`."""
    plane, inter, speed, elev, times = [], [], [], [], []
    unusable = 0
    for p in penalties:
        end = p.get('end_location')
        if not end or len(end) < 3 or not p.get('location'):
            continue
        v = initial_velocity(p['location'], end, p.get('duration'))
        if v is None:
            unusable += 1
            continue
        vx, vy, vz = v
        vh = np.hypot(vx, vy)
        (plane if end[0] == GOAL_LINE_X else inter).append(vh)
        speed.append(np.hypot(vh, vz))
        elev.append(np.degrees(np.arctan2(vz, vh)))
        times.append(float(p['duration']))

    speed, elev, times = map(np.array, (speed, elev, times))
    print("\n--- recovered launch velocity (checks `duration`) ---")
    print("  Diagnostic only. Counts every record with a height component,")
    print("  on target or not, so it does not match the kept sample above.")
    print("  A goal-plane record needs no flight time, so an unusable")
    print("  duration only removes a record if it was intercepted.")
    print(f"  velocity recovered      {len(speed)}")
    print(f"  no usable flight time   {unusable}  "
          f"(missing, or outside {MIN_VX:.0f}-{MAX_VX:.0f} m/s)")
    print(f"  launch speed          mean {speed.mean():.2f}  "
          f"median {np.median(speed):.2f}  sd {speed.std():.2f} m/s")
    print(f"  launch elevation      mean {elev.mean():.1f}  "
          f"median {np.median(elev):.1f}  range {elev.min():.1f}-{elev.max():.1f} deg")
    print(f"  flight time           mean {times.mean():.3f}  "
          f"median {np.median(times):.3f} s")
    print(f"  reached goal plane    n={len(plane):4d}  "
          f"median {np.median(plane):.1f} m/s")
    print(f"  intercepted           n={len(inter):4d}  "
          f"median {np.median(inter):.1f} m/s")
    if abs(np.median(plane) - np.median(inter)) > 2.0:
        print("  note: the two medians differ by more than 2 m/s, consistent with")
        print("        `duration` ending at contact for saves but running past the")
        print("        crossing for goals. Only intercepted records are propagated,")
        print("        so this does not affect the correction.")
    print("  literature comparison: 16.5-19.1 m/s (Timmis et al. 2014)")


if __name__ == '__main__':
    with open('penalties_raw.json') as f:
        penalties = json.load(f)

    if MODE != 'exclude' and not any(p.get('duration') for p in penalties):
        raise SystemExit(
            "penalties_raw.json has no `duration` field, which "
            "MODE='extrapolate' requires.\nRe-run the revised "
            "01_fetch_penalties.py, or set MODE = 'exclude'.")

    data_xz, players, matches, sources = build_data_xz(penalties)
    np.save('data_xz.npy', data_xz)
    with open('data_xz_meta.json', 'w') as f:
        json.dump({'player': players, 'match_id': matches, 'source': sources}, f)

    print(f"\nsaved data_xz.npy with shape {data_xz.shape}")
    print(f"mean x = {data_xz[:,0].mean():.3f} m, mean z = {data_xz[:,1].mean():.3f} m")
    print(f"saved data_xz_meta.json (player/match ids for clustered resampling)")
    print(f"  unique kickers: {len(set(players))}")

    report_speeds(penalties)
