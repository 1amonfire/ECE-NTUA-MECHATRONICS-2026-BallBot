"""Generate robots/mjcf/ballbot.xml with 3 dual-row (6-half) passive omniwheels."""
import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT_XML = ROOT / "robots" / "mjcf" / "ballbot.xml"

# --- PHYSICAL & CAD PARAMETERS (ROB 311 dual-row omniwheel ballbot) ---
from src.mass_props import load_chassis_props
_props = load_chassis_props()
M_CHASSIS = _props["M_CHASSIS"]             # Chassis + motors + electronics mass [kg]
L_COM = _props["L_COM"]                     # Chassis CoM height above ball center [m]    
I_CHASSIS = _props["I_CHASSIS"]             # Chassis inertia about CoM [kg*m^2]
R_WHEEL = _props["R_WHEEL"]                 # Dual-row omniwheel outer radius [m] (~96 mm OD)
M_WHEEL_HUB = _props["M_WHEEL_HUB"]         # Mass of one dual-row wheel hub [kg]
M_ROLLER = _props["M_ROLLER"]               # Single roller mass [kg]
R_ROLLER = _props["R_ROLLER"]               # Passive roller capsule radius [m]
N_PER_ROW = _props["N_ROLLERS"] // 2        # Rollers per row (2 rows x 8 = 16 rollers per omniwheel, 48 total)
THETA_WHEEL_HUB = _props["THETA_WHEEL_HUB"]

R_BALL = 0.120           # Basketball radius [m]
M_BALL = 0.600           # Basketball mass [kg]
DZ_ROW = 0.0095          # Half axial spacing between the 2 roller rows [m] (19 mm row-to-row)
L_ROLLER = 0.0065        # Passive roller capsule half-length [m]   
ALPHA_DEG = 45.0         # Motor-shaft zenith angle [deg]
BETAS_DEG = (0.0, 120.0, 240.0)
MESH_YAW_DEG = -60.0     # Rotates CAD wheels (60, 180, 300 deg) onto MuJoCo wheels (0, 120, 240 deg)

MOTOR_ARMATURE = 5e-4    # Reflected rotor inertia on motor hinges [kg*m^2]
ROLLER_ARMATURE = 1e-5   # Solver conditioning for small roller inertias [kg*m^2]

# Optional: set True if you export robots/meshes/wheel_hub.stl (centered at origin, shaft=+Z)
USE_WHEEL_HUB_MESH = False


def build_dual_row_wheel_xml(
    idx: int,
    beta_deg: float,
    alpha_deg: float,
    r_wheel: float,
    dz_row: float,
    n_per_row: int,
    r_roller: float,
    l_roller: float,
    debug_overlay: bool,
) -> str:
    alpha = math.radians(alpha_deg)
    beta = math.radians(beta_deg)

    # Exact sphere-tangency hub distance so BOTH axial roller rows kiss the basketball
    r_ring = r_wheel - r_roller
    r_hub = r_ring + math.sqrt((R_BALL + r_roller) ** 2 - dz_row ** 2)

    px = r_hub * math.sin(alpha) * math.cos(beta)
    py = r_hub * math.sin(alpha) * math.sin(beta)
    pz = r_hub * math.cos(alpha)

    # Motor spin axis strictly orthogonal to radial vector for ALL alpha (wheel local +Z)
    ax = math.cos(alpha) * math.cos(beta)
    ay = math.cos(alpha) * math.sin(beta)
    az = -math.sin(alpha)

    # Visual hub geometry (two discs representing the 2 halves + central shaft coupler)
    if USE_WHEEL_HUB_MESH:
        hub_visual_xml = (
            f'        <geom name="wheel_{idx}_hub" type="mesh" mesh="wheel_hub_mesh" '
            f'rgba="0.65 0.65 0.70 1" contype="0" conaffinity="0"/>'
        )
    else:
        hub_r = max(0.010, r_ring - 0.003)
        hub_alpha = 0.55 if debug_overlay else 0.95
        hub_visual_xml = (
            f'        <geom name="wheel_{idx}_hub_row0" type="cylinder" pos="0 0 {-dz_row:.5f}" '
            f'size="{hub_r:.4f} 0.0040" rgba="0.68 0.68 0.72 {hub_alpha}" contype="0" conaffinity="0"/>\n'
            f'        <geom name="wheel_{idx}_hub_row1" type="cylinder" pos="0 0 {+dz_row:.5f}" '
            f'size="{hub_r:.4f} 0.0040" rgba="0.58 0.58 0.64 {hub_alpha}" contype="0" conaffinity="0"/>\n'
            f'        <geom name="wheel_{idx}_hub_core" type="cylinder" pos="0 0 0" '
            f'size="0.0120 {dz_row:.5f}" rgba="0.45 0.45 0.50 {hub_alpha}" contype="0" conaffinity="0"/>'
        )

    # Two staggered axial rows per omniwheel (6 roller rings total across the robot)
    row_specs = [
        (0, -dz_row, 0.0, "0.10 0.90 0.25 0.55" if debug_overlay else "0.12 0.12 0.14 1"),
        (1, +dz_row, math.pi / n_per_row, "0.10 0.75 0.95 0.55" if debug_overlay else "0.18 0.18 0.20 1"),
    ]

    roller_lines = []
    for row_id, z_off, phase, rgba in row_specs:
        for k in range(n_per_row):
            g = 2.0 * math.pi * k / n_per_row + phase
            rx = r_ring * math.cos(g)
            ry = r_ring * math.sin(g)
            # Tangent unit vector -> passive roller hinge axis
            tx = -math.sin(g)
            ty = math.cos(g)
            x0, y0 = -tx * l_roller, -ty * l_roller
            x1, y1 = +tx * l_roller, +ty * l_roller

            roller_lines.append(
                f'        <body name="w{idx}_row{row_id}_r{k}" pos="{rx:.5f} {ry:.5f} {z_off:.5f}">\n'
                f'          <joint name="w{idx}_row{row_id}_rj{k}" type="hinge" '
                f'axis="{tx:.5f} {ty:.5f} 0" damping="1e-5" armature="{ROLLER_ARMATURE:.1e}"/>\n'
                f'          <inertial pos="0 0 0" mass="{M_ROLLER:.4f}" diaginertia="1e-7 1e-7 1e-7"/>\n'
                f'          <geom name="w{idx}_row{row_id}_g{k}" type="capsule" '
                f'fromto="{x0:.5f} {y0:.5f} 0 {x1:.5f} {y1:.5f} 0" size="{r_roller:.4f}" '
                f'rgba="{rgba}" condim="3" contype="4" conaffinity="0" '
                f'friction="1.2 0.005 0.001" solimp="0.85 0.99 0.003" solref="0.01 1.0"/>\n'
                f'        </body>'
            )

    rollers_block = "\n".join(roller_lines)
    return (
        f'      <body name="wheel_{idx}" pos="{px:.5f} {py:.5f} {pz:.5f}" '
        f'zaxis="{ax:.5f} {ay:.5f} {az:.5f}">\n'
        f'        <joint name="motor_{idx}" type="hinge" axis="0 0 1" '
        f'damping="0.001" armature="{MOTOR_ARMATURE:.1e}"/>\n'
        f'        <inertial pos="0 0 0" mass="{M_WHEEL_HUB:.4f}" diaginertia="8e-5 8e-5 {THETA_WHEEL_HUB:.2e}"/>\n'
        f'{hub_visual_xml}\n'
        f'{rollers_block}\n'
        f'      </body>'
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ROB 311 Ballbot MJCF.")
    parser.add_argument("--alpha", type=float, default=ALPHA_DEG, help="Wheel zenith angle [deg].")
    parser.add_argument("--r-wheel", type=float, default=R_WHEEL, help="Omniwheel outer radius [m].")
    parser.add_argument("--dz-row", type=float, default=DZ_ROW, help="Half spacing between the 2 rows [m].")
    parser.add_argument("--n-per-row", type=int, default=N_PER_ROW, help="Rollers per wheel half.")
    parser.add_argument("--r-roller", type=float, default=R_ROLLER, help="Roller radius [m].")
    parser.add_argument("--l-roller", type=float, default=L_ROLLER, help="Roller half-length [m].")
    parser.add_argument("--mesh-yaw", type=float, default=MESH_YAW_DEG, help="Chassis STL yaw offset [deg].")
    parser.add_argument("--tilt", type=float, default=0.0, help="Initial chassis roll tilt [deg].")
    parser.add_argument("--debug-overlay", action="store_true",
                        help="Color row 0 green and row 1 cyan (translucent) to check CAD overlay.")
    args = parser.parse_args()

    i_ball = (2.0 / 3.0) * M_BALL * (R_BALL ** 2)
    wheels_xml = "\n\n".join(
        build_dual_row_wheel_xml(
            idx=i + 1,
            beta_deg=beta,
            alpha_deg=args.alpha,
            r_wheel=args.r_wheel,
            dz_row=args.dz_row,
            n_per_row=args.n_per_row,
            r_roller=args.r_roller,
            l_roller=args.l_roller,
            debug_overlay=args.debug_overlay,
        )
        for i, beta in enumerate(BETAS_DEG)
    )

    hub_asset = (
        '    <mesh name="wheel_hub_mesh" file="wheel_hub.stl"/>\n'
        if USE_WHEEL_HUB_MESH
        else ""
    )

    xml = f"""<mujoco model="ballbot">
  <compiler angle="degree" meshdir="../meshes"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"
          cone="elliptic" impratio="10" noslip_iterations="1"/>

  <asset>
    <mesh name="chassis_mesh" file="chassis_visual.stl"/>
{hub_asset}  </asset>

  <worldbody>
    <!-- 1. BASKETBALL: collides with floor/chassis (bit 1) AND wheel rollers (bit 4) -->
    <body name="ball" pos="0 0 {R_BALL:.4f}">
      <freejoint name="ball_free"/>
      <inertial pos="0 0 0" mass="{M_BALL:.4f}" diaginertia="{i_ball:.5f} {i_ball:.5f} {i_ball:.5f}"/>
      <geom name="ball_geom" type="sphere" size="{R_BALL:.4f}"
            rgba="0.85 0.35 0.10 1" condim="3" contype="1" conaffinity="5"
            friction="1.2 0.005 0.001"/>
    </body>

    <!-- 2. BALLBOT CHASSIS -->
    <body name="chassis" pos="0 0 {R_BALL:.4f}" euler="{args.tilt:.2f} 0 0">
      <freejoint name="chassis_free"/>
      <inertial pos="0 0 {L_COM:.4f}" mass="{M_CHASSIS:.4f}"
                diaginertia="{I_CHASSIS[0]:.5f} {I_CHASSIS[1]:.5f} {I_CHASSIS[2]:.5f}"/>

      <site name="imu_site" pos="0 0 0" size="0.01" rgba="1 0 0 0.6"/>

      <geom name="chassis_visual" type="mesh" mesh="chassis_mesh"
            pos="0 0 0" euler="0 0 {args.mesh_yaw:.2f}"
            rgba="0.22 0.28 0.38 1" contype="0" conaffinity="0"/>

      <!-- Simplified chassis floor collider (bit 1 -> hits floor, ignores bit-4 rollers) -->
      <geom name="chassis_col" type="cylinder" pos="0 0 0.215" size="0.130 0.075"
            rgba="0.2 0.8 0.2 0.08" contype="1" conaffinity="1"/>

      <!-- 3. THREE DUAL-ROW OMNIWHEELS (6 ROLLER RINGS TOTAL) -->
{wheels_xml}
    </body>
  </worldbody>

  <sensor>
    <gyro name="chassis_gyro" site="imu_site"/>
    <accelerometer name="chassis_accel" site="imu_site"/>
  </sensor>

  <actuator>
    <motor name="motor_1" joint="motor_1" gear="1" ctrlrange="-2.0 2.0"/>
    <motor name="motor_2" joint="motor_2" gear="1" ctrlrange="-2.0 2.0"/>
    <motor name="motor_3" joint="motor_3" gear="1" ctrlrange="-2.0 2.0"/>
  </actuator>
</mujoco>
"""
    OUT_XML.parent.mkdir(parents=True, exist_ok=True)
    OUT_XML.write_text(xml, encoding="utf-8")
    total_rollers = 3 * 2 * args.n_per_row
    print(
        f"Generated {OUT_XML}\n"
        f"  3 dual-row omniwheels (6 rings) x {args.n_per_row} rollers/row = {total_rollers} passive hinges\n"
        f"  R_WHEEL={args.r_wheel:.4f} m | DZ_ROW=+-{args.dz_row:.4f} m | ALPHA={args.alpha:.1f} deg | "
        f"MESH_YAW={args.mesh_yaw:.1f} deg | debug_overlay={args.debug_overlay}"
    )


if __name__ == "__main__":
    main()