import argparse
import time
from pathlib import Path
import numpy as np
import mujoco
import mujoco.viewer

from state_extractor import BallbotStateExtractor
from controllers import ZeroTorqueController, LQRController, PIDController
from lqr_design import compute_lqr_gain

ROOT = Path(__file__).resolve().parent.parent
XML_PATH = ROOT / "robots" / "mjcf" / "scene.xml"
R_BALL = 0.12


def draw_markers(viewer, controller) -> None:
    """Render target waypoint (green) and moving virtual carrot (cyan) on the floor."""
    if not isinstance(controller, LQRController):
        return
    scn = viewer.user_scn
    if scn.maxgeom < 2:
        return

    eye_flat = np.eye(3, dtype=np.float64).flatten()
    n = 0

    # Cyan sphere: moving virtual carrot (active in both position & velocity modes)
    mujoco.mjv_initGeom(
        scn.geoms[n],
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=np.array([0.02, 0.0, 0.0], dtype=np.float64),
        pos=np.array([controller.p_virt[0], controller.p_virt[1], 0.02], dtype=np.float64),
        mat=eye_flat,
        rgba=np.array([0.0, 0.85, 0.95, 0.85], dtype=np.float32),
    )
    n += 1

    # Green sphere: final target waypoint (position mode only)
    if controller.cmd_mode == "position":
        mujoco.mjv_initGeom(
            scn.geoms[n],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([0.032, 0.0, 0.0], dtype=np.float64),
            pos=np.array([controller.goal_xy[0], controller.goal_xy[1], 0.032], dtype=np.float64),
            mat=eye_flat,
            rgba=np.array([0.1, 0.9, 0.25, 0.85], dtype=np.float32),
        )
        n += 1

    scn.ngeom = n


def build_controller(args):
    if args.mode == "fall":
        return ZeroTorqueController(), []
    if args.mode == "pid":
        return PIDController(kp=[25.0, 25.0, 4.0], ki=[0.0, 0.0, 0.0], kd=[3.0, 3.0, 0.5]), []

    K, _, _ = compute_lqr_gain()
    ctrl = LQRController(
        K,
        r_ball=R_BALL,
        torque_limit=0.50,
        max_speed=args.max_speed,
        max_accel=args.max_accel,
    )

    waypoints = []
    if args.vel is not None:
        ctrl.set_target_velocity(args.vel[0], args.vel[1], args.vel[2], frame=args.frame)
    elif args.square is not None:
        s = args.square
        waypoints = [(s, 0.0), (s, s), (0.0, s), (0.0, 0.0)]
        ctrl.set_target_position(*waypoints[0], yaw=np.deg2rad(args.yaw))
    elif args.goal is not None:
        ctrl.set_target_position(args.goal[0], args.goal[1], yaw=np.deg2rad(args.yaw))
    else:
        ctrl.set_target_position(0.0, 0.0, yaw=np.deg2rad(args.yaw))

    return ctrl, waypoints


def main() -> None:
    parser = argparse.ArgumentParser(description="ROB 311 Ballbot MuJoCo Simulator")
    parser.add_argument("--mode", choices=["fall", "lqr", "pid"], default="lqr")
    parser.add_argument("--goal", nargs=2, type=float, metavar=("X", "Y"),
                        help="Target floor waypoint (x, y) in meters.")
    parser.add_argument("--yaw", type=float, default=0.0,
                        help="Target yaw heading in degrees (position mode).")
    parser.add_argument("--square", type=float, metavar="SIZE",
                        help="Patrol a looping SIZE x SIZE meter square.")
    parser.add_argument("--vel", nargs=3, type=float, metavar=("VX", "VY", "WZ"),
                        help="Velocity command: vx [m/s], vy [m/s], wz [rad/s].")
    parser.add_argument("--frame", choices=["body", "world"], default="body",
                        help="Reference frame for --vel (default: body, like ROS /cmd_vel).")
    parser.add_argument("--max-speed", type=float, default=0.45,
                        help="Max planar reference speed [m/s].")
    parser.add_argument("--max-accel", type=float, default=0.35,
                        help="Max planar reference acceleration [m/s^2].")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)
    extractor = BallbotStateExtractor(model, r_ball=R_BALL)
    controller, waypoints = build_controller(args)

    wp_idx = 0
    wp_hold_timer = 0.0
    prev_sim_time = 0.0
    step_count = 0

    print(f"Loaded {XML_PATH.name} | mode={args.mode} | dt={model.opt.timestep}s")
    print("Controls: Space = pause/resume, Backspace = reset, Ctrl + Right-Drag = poke robot")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()

            # Detect viewer Backspace reset so virtual carrot doesn't jump
            if data.time < prev_sim_time:
                controller.reset()
                wp_idx = 0
                wp_hold_timer = 0.0
                if waypoints and isinstance(controller, LQRController):
                    controller.set_target_position(*waypoints[0], yaw=np.deg2rad(args.yaw))
            prev_sim_time = data.time

            x = extractor.extract(data)

            # Advance through square waypoints once settled at current corner
            if waypoints and isinstance(controller, LQRController):
                if controller.reached_goal(x, pos_tol=0.06, vel_tol=0.08):
                    wp_hold_timer += model.opt.timestep
                    if wp_hold_timer >= 0.5:
                        wp_idx = (wp_idx + 1) % len(waypoints)
                        wp_hold_timer = 0.0
                        controller.set_target_position(
                            *waypoints[wp_idx], yaw=np.deg2rad(args.yaw)
                        )
                        print(f"-> Switching to waypoint {wp_idx + 1}: {waypoints[wp_idx]}")
                else:
                    wp_hold_timer = 0.0

            u = controller.compute(x, model.opt.timestep)
            data.ctrl[:] = u

            mujoco.mj_step(model, data)
            with viewer.lock():
                draw_markers(viewer, controller)
            viewer.sync()

            if step_count % 250 == 0:
                deg = np.rad2deg(x[:3])
                pos = data.qpos[extractor.ball_qpos : extractor.ball_qpos + 2]
                vel = data.qvel[extractor.ball_qvel : extractor.ball_qvel + 2]
                target_str = ""
                if isinstance(controller, LQRController):
                    if controller.cmd_mode == "position":
                        g = controller.goal_xy
                        target_str = f" | goal: ({g[0]:+.2f}, {g[1]:+.2f})"
                    else:
                        v = controller.vel_cmd
                        target_str = f" | cmd_v: ({v[0]:+.2f}, {v[1]:+.2f}, wz={controller.wz_cmd:+.2f})"
                print(
                    f"t={data.time:5.2f}s | tilt: r={deg[0]:+5.2f} p={deg[1]:+5.2f} y={deg[2]:+5.2f} | "
                    f"pos: ({pos[0]:+.3f}, {pos[1]:+.3f}) | v: ({vel[0]:+.2f}, {vel[1]:+.2f})"
                    f"{target_str} | u: [{u[0]:+.2f}, {u[1]:+.2f}, {u[2]:+.2f}]"
                )
            step_count += 1

            dt_left = model.opt.timestep - (time.time() - step_start)
            if dt_left > 0:
                time.sleep(dt_left)


if __name__ == "__main__":
    main()