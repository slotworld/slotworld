"""The real air hockey table as a MuJoCo scene (MJCF), in the table frame of the world model's probes.

Frame: table-centred metres of the mallet telemetry (airhockey/table_calibration.json), x along the long axis, the left
player (orange) at x < 0, y down the camera crop's rows. Puck and mallet positions read out of SlotWorld by the probes
and states of this scene are the same numbers.

Measured on the recordings (airhockey/sim/fit_table.py, detector puck labels and mallet telemetry, 60 Hz):
  walls       the 128 x 72 crop edges (calibration table_metres): the detector's puck centres stop 27.6-29.0 mm short
              of all four (0.01/99.99th percentiles), so the playing surface fills the crop (0.746 x 0.417 m).
  puck        radius 28 mm (the mean of those four gaps).
  mallets     radius 35 mm (the puck-mallet centre distance falls to half its plateau density at 61-67 mm, minus the
              puck radius). Mallets do not collide with the walls or each other; they are confined to the recorded
              mallet range, as in the world-model environment.
  goal mouths y in [-0.0933, +0.0886] m (crop rows 19.5-50.5), the dark posts at both ends.
  table drag  viscous, 0.119 /s x speed, from 5,596 free slides (no Coulomb term: its fit is ~0).
  restitution 0.69 against the side walls (median of 1,350 bounces with both mallets far), 0.70 of the relative normal
              speed in mallet strikes (median of 890). Reached in MuJoCo with the contact solref below, 1/600 s steps
              (longer steps made restitution speed-dependent): CPU MuJoCo gives wall e 0.70-0.73, strike e 0.67-0.70.
  masses      puck 20 g, mallet 1 kg (only the ratio matters; mallets are velocity-driven every frame).

Puck and mallets are spheres whose centres share one height and slide on x/y joints, so every contact is in the table
plane (exact disc-disc and disc-wall geometry).
"""
from dataclasses import asdict, dataclass

from airhockey.world import calibration

FPS = 60


@dataclass
class TableParams:
    x_low: float = -0.3658083089686301
    x_high: float = 0.3803424631128678
    y_low: float = -0.20768772896929413
    y_high: float = 0.20886709454758187
    mouth_low: float = -0.0933
    mouth_high: float = 0.0886
    puck_radius: float = 0.028
    mallet_radius: float = 0.035
    puck_mass: float = 0.02
    mallet_mass: float = 1.0
    drag_per_s: float = 0.119           # viscous deceleration / speed (1/s), fitted on 5,596 free slides
    wall_solref: tuple = (0.03, 0.12)   # -> wall restitution ~0.70 (measured 0.69 on 1,350 bounces)
    wall_friction: float = 0.12
    mallet_solref: tuple = (0.03, 0.10)  # -> strike restitution ~0.70 (measured 0.70 on 890 strikes)
    mallet_friction: float = 0.12
    solimp: tuple = (0.95, 0.99, 0.001, 0.5, 2.0)
    timestep: float = 1 / 600
    iterations: int = 4
    ls_iterations: int = 8
    wall_thickness: float = 0.05
    height: float = 0.04                # sphere centres above the table plane


def table_params() -> TableParams:
    t = calibration()["table_metres"]
    return TableParams(x_low=t["x_low"], x_high=t["x_high"], y_low=t["y_low"], y_high=t["y_high"])


def mjcf(p: TableParams) -> str:
    th, h = p.wall_thickness, p.height
    zt = 2 * h                                       # wall half-height: covers the sphere centres
    walls = []
    # Side walls (y), long enough to close the corners behind the end walls.
    xl, xh = p.x_low - th, p.x_high + th
    for name, y in (("wall_bottom", p.y_low - th / 2), ("wall_top", p.y_high + th / 2)):
        walls.append((name, ((xl + xh) / 2, y, h), ((xh - xl) / 2, th / 2, zt)))
    # End walls with the goal mouth open between the posts.
    for side, x in (("left", p.x_low - th / 2), ("right", p.x_high + th / 2)):
        for part, (a, b) in (("lo", (p.y_low, p.mouth_low)), ("hi", (p.mouth_high, p.y_high))):
            walls.append((f"end_{side}_{part}", (x, (a + b) / 2, h), (th / 2, (b - a) / 2, zt)))
    wall_xml = "\n".join(
        f'    <geom name="{n}" type="box" pos="{c[0]:.6f} {c[1]:.6f} {c[2]:.6f}" size="{s[0]:.6f} {s[1]:.6f} {s[2]:.6f}" '
        f'contype="0" conaffinity="0" rgba=".3 .3 .35 1"/>' for n, c, s in walls)
    damping = p.drag_per_s * p.puck_mass
    solimp = " ".join(f"{v:g}" for v in p.solimp)

    def pair(geom, solref, mu):
        return (f'    <pair geom1="puck" geom2="{geom}" condim="3" friction="{mu:g} {mu:g} 0.005 0.0001 0.0001" '
                f'solref="{solref[0]:g} {solref[1]:g}" solimp="{solimp}"/>')
    pairs = [pair(n, p.wall_solref, p.wall_friction) for n, _, _ in walls]
    pairs += [pair(m, p.mallet_solref, p.mallet_friction) for m in ("mallet_left", "mallet_right")]
    mallets = []
    for name, rgba in (("mallet_left", "1 .45 .1 1"), ("mallet_right", ".1 .3 1 1")):
        mallets.append(f"""    <body name="{name}" pos="0 0 {h:g}">
      <joint name="{name}_x" type="slide" axis="1 0 0" damping="0" armature="0"/>
      <joint name="{name}_y" type="slide" axis="0 1 0" damping="0" armature="0"/>
      <geom name="{name}" type="sphere" size="{p.mallet_radius:g}" mass="{p.mallet_mass:g}" contype="0" conaffinity="0" rgba="{rgba}"/>
    </body>""")
    return f"""<mujoco model="real_airhockey_table">
  <option timestep="{p.timestep:.8g}" gravity="0 0 0" integrator="Euler" iterations="{p.iterations}" ls_iterations="{p.ls_iterations}" cone="pyramidal">
    <flag warmstart="enable"/>
  </option>
  <worldbody>
    <geom name="table" type="box" pos="{(p.x_low + p.x_high) / 2:.6f} {(p.y_low + p.y_high) / 2:.6f} -0.005" size="{(p.x_high - p.x_low) / 2:.6f} {(p.y_high - p.y_low) / 2:.6f} 0.005" contype="0" conaffinity="0" rgba=".75 .85 .95 1"/>
{wall_xml}
    <body name="puck" pos="0 0 {h:g}">
      <joint name="puck_x" type="slide" axis="1 0 0" damping="{damping:.8g}" armature="0"/>
      <joint name="puck_y" type="slide" axis="0 1 0" damping="{damping:.8g}" armature="0"/>
      <geom name="puck" type="sphere" size="{p.puck_radius:g}" mass="{p.puck_mass:g}" contype="0" conaffinity="0" rgba=".1 .1 .12 1"/>
    </body>
{chr(10).join(mallets)}
  </worldbody>
  <contact>
{chr(10).join(pairs)}
  </contact>
</mujoco>
"""


def params_json(p: TableParams) -> dict:
    return asdict(p)
