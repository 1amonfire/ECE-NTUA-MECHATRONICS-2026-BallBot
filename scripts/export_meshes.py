"""Clean and prepare CAD STL meshes for MuJoCo (mm->m, Y-up->Z-up, strip CAD ball)."""
import argparse
from pathlib import Path
import numpy as np
import trimesh

try:
    import fast_simplification
    HAS_FAST_SIMP = True
except ImportError:
    HAS_FAST_SIMP = False

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "robots" / "meshes" / "chassis_visual.stl"

TARGET_FACES = 40_000
MUJOCO_STL_LIMIT = 200_000
BALL_RADIUS_CUTOFF = 0.1235  # Slightly above R_BALL = 0.120 m to catch seams


def ensure_meters(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    extents = mesh.bounds[1] - mesh.bounds[0]
    if extents.max() > 10.0:
        print("Detected millimeters -> scaling by 0.001 to meters.")
        mesh.apply_scale(0.001)
    return mesh


def ensure_z_up(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Rotate Y-up CAD (+Y top > 0.20 m) into MuJoCo's Z-up frame (+90 deg about X)."""
    bmax = mesh.bounds[1]
    if bmax[1] > 0.20 and bmax[2] < 0.20:
        print("Rotating mesh +90 deg about X (CAD Y-up -> MuJoCo Z-up) ...")
        rot = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0])
        mesh.apply_transform(rot)
    else:
        print("Mesh is already Z-up; skipping rotation.")
    return mesh


def strip_basketball(mesh: trimesh.Trimesh, r_cut: float = BALL_RADIUS_CUTOFF) -> trimesh.Trimesh:
    """Remove any CAD basketball geometry centered at (0, 0, 0)."""
    parts = mesh.split(only_watertight=False)
    kept = []
    dropped = 0
    for part in parts:
        radii = np.linalg.norm(part.vertices, axis=1)
        if radii.max() <= r_cut + 0.003:
            dropped += 1
        else:
            kept.append(part)

    if dropped > 0 and kept:
        print(f"Pass 1: Stripped {dropped} basketball component(s).")
        mesh = trimesh.util.concatenate(kept)

    face_verts = mesh.vertices[mesh.faces]
    vert_radii = np.linalg.norm(face_verts, axis=2)
    is_ball_face = np.all(vert_radii <= r_cut, axis=1)
    n_ball_faces = int(is_ball_face.sum())
    if n_ball_faces > 0:
        print(f"Pass 2: Stripped {n_ball_faces} basketball face(s) inside r <= {r_cut:.4f} m.")
        mesh = mesh.submesh([~is_ball_face], append=True)

    return mesh


def decimate_for_mujoco(
    mesh: trimesh.Trimesh, target_faces: int = TARGET_FACES, agg: int = 4
) -> trimesh.Trimesh:
    mesh.merge_vertices()
    n_faces = len(mesh.faces)
    if n_faces <= target_faces:
        return mesh
    if not HAS_FAST_SIMP:
        print(f"WARNING: fast_simplification not installed; keeping {n_faces} faces.")
        return mesh

    v, f = mesh.vertices, mesh.faces
    reduction = max(0.01, min(0.99, 1.0 - (target_faces / n_faces)))
    print(f"Decimating ({n_faces} -> target {target_faces}, agg={agg}) ...")
    v, f = fast_simplification.simplify(v, f, target_reduction=reduction, agg=agg)

    if len(f) >= MUJOCO_STL_LIMIT:
        reduction = max(0.01, min(0.99, 1.0 - (target_faces / len(f))))
        v, f = fast_simplification.simplify(v, f, target_reduction=reduction, agg=7)

    return trimesh.Trimesh(vertices=v, faces=f, process=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean CAD STL for MuJoCo.")
    parser.add_argument("--input", type=Path, required=True, help="Raw input STL path.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT, help="Output STL path.")
    parser.add_argument("--target-faces", type=int, default=TARGET_FACES)
    parser.add_argument("--agg", type=int, default=4, help="Decimation aggressiveness (lower preserves flat plates).")
    parser.add_argument("--keep-ball", action="store_true", help="Skip stripping sphere at origin.")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input STL not found: {args.input}")

    print(f"Loading {args.input} ...")
    mesh = trimesh.load(str(args.input), force="mesh", process=True)
    mesh = ensure_meters(mesh)
    mesh = ensure_z_up(mesh)
    if not args.keep_ball:
        mesh = strip_basketball(mesh)
    mesh = decimate_for_mujoco(mesh, target_faces=args.target_faces, agg=args.agg)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(args.output), file_type="stl")

    bmin, bmax = mesh.bounds
    size = bmax - bmin
    print("\n--- Mesh Export Complete ---")
    print(f"Saved:     {args.output}")
    print(f"Triangles: {len(mesh.faces)} (MuJoCo limit: {MUJOCO_STL_LIMIT})")
    print(f"Size [m]:  X={size[0]:.4f}, Y={size[1]:.4f}, Z={size[2]:.4f}")
    print(f"Min  [m]:  X={bmin[0]:.4f}, Y={bmin[1]:.4f}, Z={bmin[2]:.4f}")
    print(f"Max  [m]:  X={bmax[0]:.4f}, Y={bmax[1]:.4f}, Z={bmax[2]:.4f}")


if __name__ == "__main__":
    main()