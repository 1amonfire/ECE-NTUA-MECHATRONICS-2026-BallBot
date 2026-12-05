"""Generate models/ballbot.xml with smooth 16-roller passive omniwheels and floor yaw grip."""
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_XML = ROOT / "models" / "ballbot.xml"

# --- ROBOT PARAMETERS (ROB 311 defaults; update later when you measure your build) ---
R_BALL = 0.12          # Basketball radius rK [m]
M_BALL = 0.60          # Basketball mass mK [kg]
R_WHEEL = 0.03         # Omniwheel outer radius rW [m]
M_WHEEL = 0.08         # Single omniwheel mass [kg]
M_CHASSIS = 2.50       # Chassis + motors + electronics mass mAW [kg]
L_COM = 0.18           # Chassis CoM height above ball center l [m]
I_CHASSIS = (0.04, 0.04, 0.015)  # Chassis inertia about its CoM [kg*m^2]

ALPHA_DEG = 45.0       # Wheel zenith angle alpha [deg]
BETAS_DEG = (0.0, 120.0, 240.0)
N_ROLLERS = 16         # Overlapping rollers -> drops rim ripple from 1.5 mm to <0.3 mm
R_ROLLER = 0.005       # Roller capsule radius [m]
L_ROLLER = 0.003       # Roller capsule half-length [m]
M_ROLLER = 0.002       # Single roller mass [kg]
INIT_TILT_DEG = 3.0    # Initial roll tilt [deg]


def build_wheel_xml(idx: int, beta_deg: float) -> str:
    alpha = math.radians(ALPHA_DEG)
    beta = math.radians(beta_deg)

    # Wheel hub position: R = rK + rW
    r_hub = R_BALL + R_WHEEL
    px = r_hub * math.sin(alpha) * math.cos(beta)
    py = r_hub * math.sin(alpha) * math.sin(beta)
    pz = r_hub * math.cos(alpha)

    # Motor spin axis A_MWi from ballbot_3d_model_ new.m (becomes wheel's local +Z)
    ax = math.sin(alpha) * math.cos(beta)
    ay = math.sin(alpha) * math.sin(beta)
    az = -math.cos(alpha)

    r_ring = R_WHEEL - R_ROLLER
    roller_lines = []
    for k in range(N_ROLLERS):
        g = 2.0 * math.pi * k / N_ROLLERS
        rx = r_ring * math.cos(g)
        ry = r_ring * math.sin(g)
        # Tangent unit vector (passive roller spin axis)
        tx = -math.sin(g)
        ty = math.cos(g)
        # Capsule endpoints along the tangent axis
        x0, y0 = -tx * L_ROLLER, -ty * L_ROLLER
        x1, y1 = tx * L_ROLLER, ty * L_ROLLER

        roller_lines.append(
            f'        <body name="w{idx}_r{k}" pos="{rx:.5f} {ry:.5f} 0">\n'
            f'          <joint name="w{idx}_rj{k}" type="hinge" axis="{tx:.5f} {ty:.5f} 0" damping="1e-5"/>\n'
            f'          <inertial pos="0 0 0" mass="{M_ROLLER:.4f}" diaginertia="1e-7 1e-7 1e-7"/>\n'
            f'          <geom type="capsule" fromto="{x0:.5f} {y0:.5f} 0 {x1:.5f} {y1:.5f} 0" '
            f'size="{R_ROLLER:.4f}" rgba="0.12 0.12 0.12 1" '
            f'contype="4" conaffinity="0" friction="1.2 0.005 0.001"/>\n'
            f'        </body>'
        )

    rollers_block = "\n".join(roller_lines)
    return (
        f'      <body name="wheel_{idx}" pos="{px:.5f} {py:.5f} {pz:.5f}" zaxis="{ax:.5f} {ay:.5f} {az:.5f}">\n'
        f'        <joint name="motor_{idx}" type="hinge" axis="0 0 1" damping="0.001"/>\n'
        f'        <inertial pos="0 0 0" mass="{M_WHEEL:.4f}" diaginertia="5e-5 5e-5 5e-5"/>\n'
        f'        <geom name="wheel_{idx}_hub" type="cylinder" size="{r_ring - 0.002:.4f} 0.004" '
        f'rgba="0.65 0.65 0.68 1" contype="0" conaffinity="0"/>\n'
        f'{rollers_block}\n'
        f'      </body>'
    )


def main() -> None:
    i_ball = (2.0 / 3.0) * M_BALL * (R_BALL ** 2)
    wheels_xml = "\n\n".join(
        build_wheel_xml(i + 1, beta) for i, beta in enumerate(BETAS_DEG)
    )

    xml = f"""<mujoco model="rob311_ballbot">
  <compiler angle="degree" meshdir="../meshes"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>

  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.8 0.8 0.8" specular="0.2 0.2 0.2"/>
  </visual>

  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.86 0.86 0.86" rgb2="0.72 0.72 0.72"/>
    <material name="grid_mat" texture="grid" texrepeat="12 12" reflectance="0.08"/>
    <mesh name="chassis_mesh" file="chassis.stl"/>
  </asset>

  <worldbody>
    <light pos="0 0 3.5" dir="0 0 -1" castshadow="true"/>
    <!-- Floor: condim=4 enables torsional yaw grip on the ball; bitmask 1 ignores wheel rollers -->
    <geom name="floor" type="plane" size="6 6 0.05" material="grid_mat"
          condim="4" contype="1" conaffinity="1" friction="1.2 0.08 0.001"/>

    <!-- 1. BASKETBALL: contype=1, conaffinity=5 (collides with floor, chassis, AND bit-4 rollers) -->
    <body name="ball" pos="0 0 {R_BALL:.4f}">
      <freejoint name="ball_free"/>
      <inertial pos="0 0 0" mass="{M_BALL:.4f}" diaginertia="{i_ball:.5f} {i_ball:.5f} {i_ball:.5f}"/>
      <geom name="ball_geom" type="sphere" size="{R_BALL:.4f}"
            rgba="0.85 0.35 0.10 1" contype="1" conaffinity="5" friction="1.2 0.005 0.001"/>
    </body>

    <!-- 2. BALLBOT CHASSIS -->
    <body name="chassis" pos="0 0 {R_BALL:.4f}" euler="{INIT_TILT_DEG} 0 0">
      <freejoint name="chassis_free"/>
      <inertial pos="0 0 {L_COM:.4f}" mass="{M_CHASSIS:.4f}"
                diaginertia="{I_CHASSIS[0]:.5f} {I_CHASSIS[1]:.5f} {I_CHASSIS[2]:.5f}"/>

      <site name="imu_site" pos="0 0 0" size="0.01" rgba="1 0 0 0.6"/>

      <geom name="chassis_visual" type="mesh" mesh="chassis_mesh"
            pos="0 0 0" euler="0 0 0"
            rgba="0.22 0.28 0.38 1" contype="0" conaffinity="0"/>

      <!-- Chassis floor collider (bitmask 1 -> hits floor/ball, ignores bit-4 rollers) -->
      <geom name="chassis_col" type="cylinder" pos="0 0 0.215" size="0.13 0.075"
            rgba="0.2 0.8 0.2 0.10" contype="1" conaffinity="1"/>

      <!-- 3. THREE TRUE 16-ROLLER OMNIWHEELS -->
{wheels_xml}
    </body>
  </worldbody>

  <sensor>
    <gyro name="chassis_gyro" site="imu_site"/>
  </sensor>

  <actuator>
    <motor name="T1" joint="motor_1" gear="1" ctrlrange="-2.0 2.0"/>
    <motor name="T2" joint="motor_2" gear="1" ctrlrange="-2.0 2.0"/>
    <motor name="T3" joint="motor_3" gear="1" ctrlrange="-2.0 2.0"/>
  </actuator>
</mujoco>
"""
    OUT_XML.write_text(xml, encoding="utf-8")
    print(f"Generated {OUT_XML} with 3 omniwheels x {N_ROLLERS} passive rollers.")


if __name__ == "__main__":
    main()