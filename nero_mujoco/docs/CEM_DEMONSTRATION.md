# Demonstration-centred CEM optimization

This offline search retains the accepted motion in
`build/clearance_first/selected_downward/reference.npz`. It never edits that
recording, the demonstration CSV, source model, or physical parameters.

## Parameterization

`cem_demonstration.py` searches eight bounded parameters: local TCP lift and
horizontal motion (`--horizontal-axis x|y`), transient J1 adjustment and a preparatory tool-roll correction, positive
J4 extension amplitude/onset/duration, and a smooth J2-only phase advance/delay.
By default the accepted trajectory is identical through source time 6.2 s;
an earlier preparation start preserves the prefix through that chosen time. Residuals use
quintic envelopes; J4 starts within source time 6.4–8.4 s and ends 0–20 degrees above its accepted terminal angle.
The remaining joints return to their accepted terminal angles. The terminal
upper arm, shoulder-to-TCP direction, and tool axis must remain downward.

The original timestamps are divided by 1.5. Simulation timestep, playback
speed, actuator limits, collisions, rope properties and grasp remain fixed.
References outside joint limits, speed limits, or a 25 cm TCP corridor around
the accepted motion are rejected before simulation. No extra clipping hides
an infeasible candidate.

## Search and evaluation

Run a bounded pilot from the repository root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python cem_demonstration.py \
  --output-dir build/cem_demonstration/my_pilot \
  --population 12 --rounds 4 --workers 6 --seed 20261103
```

Every output directory must be new. Each generation includes the current
mean and an evaluated incumbent, then updates diagonal Gaussian statistics
from the best 20% of valid candidates, with smoothing and variance floors.
Invalid generations expand variance rather than converging on failures.
Initial rope shape is fixed within a run; use separate runs for shape families.

Ranking is lexicographic: invalidity, collision/terminal feasibility, actual
knock-off, native outgoing distal hit, then outgoing distance and motion change.
Among infeasible candidates, robot-contact-free trials precede trials with
robot contact, then absence of table-edge contact precedes numerical merit.
Feasible elites take priority; otherwise valid robot-contact-free elites guide
updates when available. Infeasible candidates cannot be promoted. Distance
sampling excludes returning segments; the existing native-step forward-strike
monitor remains the authority for impact classification.

The common forward window includes the planned J4 continuation, source
7–10.2 s, and each trial observes two seconds after the reference ends.
Collision records include late robot, table-edge and environment contacts.
Ordinary tabletop support is permitted before forward action and during post-action settling; tabletop contact during the forward window remains forbidden.

`summary.json` preserves generation distributions and every result, including
rejected candidates. Candidate directories contain scene, reference, native
metrics, and recorded states. A nominal success still requires separate
perturbed validation; repeating an identical deterministic rollout is not a
robustness test. These are uncalibrated offline simulation results.

Local lift uses a smooth blend toward the J2-retimed world-Z height so aiming
does not silently cancel its intended lift. Reports expose the realized height
change and smoothed IK height error; requested lift is not proof of clearance.

## Controlled diagnostics

`--screen-shapes` compares six discrete initial shapes with two common
trajectories. `--screen-timing` compares J2 delays of 0.05/0.10/0.15 source
seconds, each with zero or ten degrees of late J4 extension. Both require a
new output directory. Shape families stay separate; matching frozen trials
may be reused without resimulation.

The J2-only clock uses 1.2 s quintic rise/fall envelopes. Across the declared
advance/delay bounds its derivative remains positive, preventing a time-warp
artifact that reverses the recorded joint motion. Large proposals can still
fail the TCP-corridor check; search bounds do not imply physical feasibility.

`--screen-forward-clearance` isolates +X corrections of 5/10/15 cm, with
zero or 6 cm lift and the same late J4 extension. This replaces the earlier
+Y proposal direction in the current generator; saved experiment source
snapshots retain their original parameter meanings.


## Preparation-phase family

After the local family failed, the user authorized changing the end of the
lift and the backswing while retaining the phase sequence and downward finish.
Use `--preparation-start 4.5 --preparation-rise 1.5` to bring the X/Z correction
in before the rope exits the rear boundary. Use `--horizontal-axis y` for
inward lateral corrections instead of forward X corrections. The corridor returns over source
8.8–9.8 s. The tool-roll target uses the same rise and returns over 7.8–9.0 s;
the smoothed reference is restored by source 9.8 s. Position/axis IK first
finds a reachable raised pose, then full-orientation IK applies local tool-Z
roll relative to that achieved pose at its achieved TCP. Only stage-one
memory carries between samples, preventing cumulative roll. Original timestamps and physical
limits still apply. Lift proposals may reach 24 cm, but the measured 25 cm
TCP-corridor gate is unchanged and can reject proposals within those bounds.

A staged search can hold follow-through/aiming fixed while finding clearance:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python cem_demonstration.py \
  --output-dir build/cem_demonstration/preparation_repeat \
  --population 12 --rounds 4 --workers 12 --seed 20261106 \
  --preparation-start 4.5 --preparation-rise 1.5 \
  --mean .16 0 .1 -.2 10 8.4 1.2 0 \
  --active edge_lift_m aim_yaw_rad preparation_tool_roll_rad joint2_advance_source_s --stop-on-feasible
```

Inactive coordinates stay fixed across random samples, anchors, elite updates,
and variance expansion. Current guidance clips all rope capsule centerlines,
including middle segments, against all four finite table faces. It records
minimum radius-adjusted outside/crossing height and fraction-of-material
time below a 15 mm margin through the forward window. A separate rear-face
preparation diagnostic records first outward exit height. Native edge
contacts additionally record face, first contact position, time and impulse.
Corner-related face totals can count a material segment twice. These are geometric
proxies; only native collision events establish clearance. Failed numerical
runs are never preferred over valid runs by an early-truncated proxy.

Scores include an evaluator version. Shape-screen caches from an older score
version are not reused. Historical experiments retain source snapshots and
must be interpreted using their own parameter names and envelopes.

Tool-roll IK is soft and reference smoothing changes achieved poses. Candidate
audits expose both maximum and preparation-core orientation errors; requested
roll alone does not establish actual pose fidelity or collision clearance.

`--screen-prepared-routing` compares the prepared, robot-contact-free base
with four inward Y corrections and four initial rope shapes. J1 adjustment
is not a world-Z yaw: its effect on position and height must be measured by
forward kinematics and then validated dynamically.

## Independent forward phase

`two_stage_whip.py` keeps the preparation lift/tool-roll family and adds an
independent quintic joint-space pulse on right J1/J2/J3. Its onset, plateau
duration and amplitudes are separate from preparation. The pulse rises over
0.7 source seconds, falls over 0.8 source seconds and ends before source
9.8 seconds. It therefore preserves the preparation prefix and downward
terminal pose. Joint-space correction permits shoulder/elbow changes without
forcing translation at the original tool orientation. Actual joint, speed
and TCP-corridor gates still apply; offsets are never clipped into validity.

First run the 16 controlled sensitivity trials:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python two_stage_whip.py \
  --output-dir build/two_stage_whip/my_screen --rounds 0 --workers 12
```

Then reuse those completed trials for a bounded CEM:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python two_stage_whip.py \
  --output-dir build/two_stage_whip/my_search \
  --screen-source build/two_stage_whip/my_screen \
  --rounds 2 --population 12 --workers 12
```

Two proposal distributions retain clearance-focused and outgoing-target-focused
hypotheses separately. Both filter numerical/hard failures and prefer robot
clearance. Target distance guides exploration only: a colliding candidate
cannot be promoted by either beam. Distances measured after interference
do not demonstrate an achievable clean hit. Final success still requires all
native clearance, first-forward distal-hit and persistent-knock-off gates.

Warm starts verify protected inputs, completion, rope family, evaluator version,
all saved physics/generation helper sources, and the driver's trajectory
parameter definitions. Reused controls keep their original paths and are
explicitly identified by `screen_source`; do not count them as new simulations.

## Reviewed-motion continuation

`continue_whip.py` uses the reviewed `two_stage_whip/cem_01/g00_00` motion and
the zero-edge-contact `g01_03` diagnostic as separate starting profiles. Its
18 controlled trials lower the latter's preparation lift or vary tool roll,
and add J2/J3 backswing pulses to the reviewed motion. Backswing correction
starts no earlier than source 4.5 seconds and ends by 8.4 seconds; the original
prefix and terminal constraints remain in force. Native physics and the
25 cm TCP corridor are unchanged.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python continue_whip.py \
  --output-dir build/continue_whip/my_screen --rounds 0 --workers 12
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python continue_whip.py \
  --output-dir build/continue_whip/my_search \
  --screen-source build/continue_whip/my_screen \
  --rounds 2 --population 12 --workers 12
```

Clearance, targeting and repair distributions keep distinct fixed profiles.
Only eight coordinates are active within each profile; anchors and elites
must match its inactive coordinates. The repair branch retains mild robot
contact hypotheses when useful for eliminating edge contact. Its 0.01 N s
proposal filter is not an acceptance threshold: final promotion still demands
zero forbidden native contacts, outgoing distal hit and persistent knock-off.

Both previously reviewed recordings and their results are hash-protected.
Warm starts check trajectory semantics and saved generation/physics sources;
changes to proposal policy alone do not invalidate identical recorded trials.

## World-plane direction diagnostics

`world_plane_whip.py` requests world-Z rotation of the repaired profile's TCP
path and tool axis around the existing right-arm base position. The physical
base and target remain fixed. Soft IK and a twice-applied 41-sample filter
produce a reference with its source prefix through 4.5 s and tail from 9.8 s
unchanged. Reference and actual speed, joint, posture and collision gates are
the same as for other families.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python world_plane_whip.py \
  --output-dir build/continue_whip/my_world_plane \
  --angles 10 20 30 --workers 3
```

This diagnostic explicitly allows up to 35 cm TCP change relative to the
repaired profile, rather than the earlier 25 cm gate relative to the original
accepted trajectory. This is a different experimental style bound, not a
change to physical limits. Requested angle is not realized angle: inspect
the recorded target-position errors and actual FK. A passing reference does
not establish native tracking feasibility. The generic evaluator accepts an
optional candidate generator while retaining one shared set of native gates.
