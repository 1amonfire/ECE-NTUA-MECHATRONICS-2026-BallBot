"""Inspect CAD omniwheel placement, radius, zenith angle, and dual-row width from STL."""
import argparse
from pathlib import Path
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STL = ROOT / "robots" / "meshes" / "chassis_visual.stl"


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure CAD omniwheels in Z-up STL.")
    parser.add_argument("--stl", type=Path, default=DEFAULT_STL)
    parser.add_argument("--z-max", type=float, default=0.125, help="Upper Z cut below lower deck [m].")
    args = parser.parse_args()

    mesh = trimesh.load(str(args.stl), force="mesh")
    v = mesh.vertices

    wheel_verts = v[v[:, 2] < args.z_max]
    if len(wheel_verts) < 30:
        raise RuntimeError(f"Too few vertices below z={args.z_max} m; adjust --z-max.")

    angles_deg = (np.rad2deg(np.arctan2(wheel_verts[:, 1], wheel_verts[:, 0])) + 360.0) % 360.0
    order = np.argsort(angles_deg)
    ang_sorted = angles_deg[order]
    gaps = np.diff(np.r_[ang_sorted, ang_sorted[0] + 360.0])
    split_idx = np.argsort(gaps)[-3:]
    splits = sorted((split_idx + 1) % len(ang_sorted))

    print(f"Inspecting {args.stl} (z < {args.z_max:.3f} m):")
    for i in range(3):
        start, end = splits[i], splits[(i + 1) % 3]
        idx = order[start:end] if start < end else np.r_[order[start:], order[:end]]
        pts = wheel_verts[idx]

        beta_rad = np.arctan2(pts[:, 1].mean(), pts[:, 0].mean())
        beta_deg = np.rad2deg(beta_rad) % 360.0

        radii = np.linalg.norm(pts, axis=1)
        p_contact = pts[np.argmin(radii)]
        r_contact = float(np.linalg.norm(p_contact))
        alpha_contact_deg = float(np.rad2deg(np.arccos(np.clip(p_contact[2] / r_contact, -1.0, 1.0))))

        # Lateral span (gives wheel outer diameter)
        rad_xy = np.array([np.cos(beta_rad), np.sin(beta_rad)])
        tan_xy = np.array([-rad_xy[1], rad_xy[0]])
        lat = pts[:, :2] @ tan_xy
        r_wheel = 0.5 * float(lat.max() - lat.min())

        # Axial span along 45 deg shaft axis (estimates full dual-row wheel width)
        a_axis = np.array([
            np.cos(np.pi / 4) * np.cos(beta_rad),
            np.cos(np.pi / 4) * np.sin(beta_rad),
            -np.sin(np.pi / 4),
        ])
        ax_proj = pts @ a_axis
        total_width = float(ax_proj.max() - ax_proj.min())

        print(
            f"  Wheel {i+1}: beta={beta_deg:6.2f} deg | r_contact={r_contact:.4f} m | "
            f"alpha_low={alpha_contact_deg:5.2f} deg | R_wheel~{r_wheel:.4f} m | "
            f"axial_width~{total_width:.4f} m"
        )


if __name__ == "__main__":
    main()