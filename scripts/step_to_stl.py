"""Fast STL fixer (Y-up -> Z-up + remove CAD basketball) and optional STEP converter."""
import argparse
from pathlib import Path
import fast_simplification
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent.parent
FINAL_STL = ROOT / "meshes" / "chassis.stl"

TARGET_FACES = 80_000
MUJOCO_STL_LIMIT = 200_000
BALL_RADIUS_CUTOFF = 0.1235  # Slightly above rK = 0.120 m to catch basketball + seams


def ensure_z_up(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Rotate Y-up CAD (+Y top at ~0.29 m) into MuJoCo's Z-up frame (+90 deg about X)."""
    bmax = mesh.bounds[1]
    if bmax[1] > 0.20 and bmax[2] < 0.20:
        print("Rotating mesh +90 deg about X (CAD Y-up -> MuJoCo Z-up) ...")
        rot = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0])
        mesh.apply_transform(rot)
    else:
        print("Mesh is already Z-up; skipping rotation.")
    return mesh


def strip_basketball(mesh: trimesh.Trimesh, r_cut: float = BALL_RADIUS_CUTOFF) -> trimesh.Trimesh:
    """Remove the CAD basketball centered at (0,0,0) while keeping omniwheels and chassis."""
    # Pass 1: Drop whole connected components contained inside the basketball sphere
    parts = mesh.split(only_watertight=False)
    kept = []
    dropped_parts = 0
    for part in parts:
        radii = np.linalg.norm(part.vertices, axis=1)
        if radii.max() <= r_cut + 0.003:
            dropped_parts += 1
        else:
            kept.append(part)

    if dropped_parts > 0 and kept:
        print(f"Pass 1: Stripped {dropped_parts} basketball component(s).")
        mesh = trimesh.util.concatenate(kept)

    # Pass 2: Fallback if decimation welded the ball to the wheels -> drop faces inside sphere
    face_verts = mesh.vertices[mesh.faces]               # (N, 3, 3)
    vert_radii = np.linalg.norm(face_verts, axis=2)      # (N, 3)
    is_ball_face = np.all(vert_radii <= r_cut, axis=1)
    n_ball_faces = int(is_ball_face.sum())

    if n_ball_faces > 0:
        print(f"Pass 2: Stripped {n_ball_faces} remaining basketball face(s) inside r <= {r_cut:.4f} m.")
        mesh = mesh.submesh([~is_ball_face], append=True)

    return mesh


def decimate_for_mujoco(mesh: trimesh.Trimesh, target_faces: int = TARGET_FACES) -> trimesh.Trimesh:
    mesh.merge_vertices()
    n_faces = len(mesh.faces)
    if n_faces <= target_faces:
        return mesh

    v, f = mesh.vertices, mesh.faces
    reduction = max(0.01, min(0.99, 1.0 - (target_faces / n_faces)))
    print(f"Decimating ({n_faces} -> target {target_faces}) ...")
    v, f = fast_simplification.simplify(v, f, target_reduction=reduction, agg=7)

    if len(f) >= MUJOCO_STL_LIMIT:
        reduction = max(0.01, min(0.99, 1.0 - (target_faces / len(f))))
        v, f = fast_simplification.simplify(v, f, target_reduction=reduction, agg=10)

    return trimesh.Trimesh(vertices=v, faces=f, process=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stl", type=Path, default=FINAL_STL, help="Path to STL to clean.")
    parser.add_argument("--target-faces", type=int, default=TARGET_FACES)
    args = parser.parse_args()

    if not args.stl.exists():
        raise FileNotFoundError(f"STL not found: {args.stl}")

    print(f"Loading {args.stl} ...")
    mesh = trimesh.load(str(args.stl), force="mesh", process=True)

    # Auto-scale if someone exports a fresh STL in millimeters from SolidWorks/FreeCAD
    if (mesh.bounds[1] - mesh.bounds[0]).max() > 10.0:
        print("Detected millimeters -> scaling by 0.001 to meters.")
        mesh.apply_scale(0.001)

    mesh = ensure_z_up(mesh)
    mesh = strip_basketball(mesh)
    mesh = decimate_for_mujoco(mesh, target_faces=args.target_faces)
    mesh.export(str(FINAL_STL), file_type="stl")

    bmin, bmax = mesh.bounds
    size = bmax - bmin
    center = mesh.centroid
    print("\n--- Export Complete ---")
    print(f"Saved:     {FINAL_STL}")
    print(f"Triangles: {len(mesh.faces)} (MuJoCo limit: {MUJOCO_STL_LIMIT})")
    print(f"Size [m]:  X={size[0]:.4f}, Y={size[1]:.4f}, Z={size[2]:.4f}")
    print(f"Min  [m]:  X={bmin[0]:.4f}, Y={bmin[1]:.4f}, Z={bmin[2]:.4f}")
    print(f"Max  [m]:  X={bmax[0]:.4f}, Y={bmax[1]:.4f}, Z={bmax[2]:.4f}")
    print(f"Centroid:  X={center[0]:.4f}, Y={center[1]:.4f}, Z={center[2]:.4f}")


if __name__ == "__main__":
    main()