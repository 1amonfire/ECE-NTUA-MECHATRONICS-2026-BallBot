"""Launch MuJoCo viewer for ROB 311 ballbot physics & geometry verification (no controller)."""
import argparse
import time
from pathlib import Path
import numpy as np
import mujoco
import mujoco.viewer

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCENE = ROOT / "robots" / "mjcf" / "scene.xml"


def print_startup_report(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_forward(model, data)
    total_mass = float(model.body_mass.sum())
    print("\n=== MuJoCo Model Summary ===")
    print(f"Bodies: {model.nbody} | Joints: {model.njnt} | DOFs (nv): {model.nv} | Actuators: {model.nu}")
    print(f"Timestep: {model.opt.timestep} s | Gravity: {model.opt.gravity} | Total mass: {total_mass:.3f} kg")
    print(f"Active contacts at t=0: {data.ncon}")
    for i in range(data.ncon):
        c = data.contact[i]
        g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)
        g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)
        print(f"  [{i:2d}] {g1} <-> {g2} | dist={c.dist * 1e3:+.3f} mm")
    print("============================\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="ROB 311 Ballbot Physics Viewer")
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--paused", action="store_true",
                        help="Hold at t=0 without stepping physics (inspect CAD alignment & contacts).")
    parser.add_argument("--no-gravity", action="store_true",
                        help="Disable gravity to test open-loop wheel spin in mid-air.")
    parser.add_argument("--torque", nargs=3, type=float, default=[0.0, 0.0, 0.0],
                        metavar=("T1", "T2", "T3"),
                        help="Constant open-loop motor torques [N*m] applied to motor_1..3.")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.scene))
    if args.no_gravity:
        model.opt.gravity[:] = 0.0

    data = mujoco.MjData(model)
    print_startup_report(model, data)

    render_every = max(1, int(round((1.0 / 60.0) / model.opt.timestep)))
    print("Viewer hotkeys: C = contact points | F = contact forces | J = joint axes | Backspace = reset")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Turn on contact-point visualization automatically when inspecting in --paused mode
        if args.paused:
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            viewer.sync()
            print("Running in --paused mode. Close viewer window to exit.")
            while viewer.is_running():
                viewer.sync()
                time.sleep(1.0 / 30.0)
            return

        step = 0
        while viewer.is_running():
            t0 = time.perf_counter()
            data.ctrl[:] = args.torque
            mujoco.mj_step(model, data)

            if step % render_every == 0:
                viewer.sync()
            step += 1

            dt_left = model.opt.timestep - (time.perf_counter() - t0)
            if dt_left > 0:
                time.sleep(dt_left)


if __name__ == "__main__":
    main()