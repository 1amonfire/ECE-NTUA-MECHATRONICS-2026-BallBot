import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = ROOT / "cad" / "mass_props.json"

DEFAULT_OMNIWHEEL = {
    "r_wheel": 0.048,
    "m_wheel_hub": 0.087,
    "n_rollers": 16,
    "m_roller": 0.002,
    "r_roller": 0.0085,
    "theta_hub_spin": 1.2e-4,
}


def load_chassis_props(json_path: Path = DEFAULT_JSON) -> dict:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    m = float(data["mass"])
    com = data["com_m"]
    ixx, iyy, izz = data["inertia_com_diag"]
    ball = data.get("ball_center_m") or [0.0, 0.0, 0.0]
    up = str(data.get("up_axis", "Z")).upper()

    if up == "Y":
        l_com = float(com[1] - ball[1])
        i_chassis = (float(ixx), float(izz), float(iyy))
    else:
        l_com = float(com[2] - ball[2])
        i_chassis = (float(ixx), float(iyy), float(izz))

    wheel = {**DEFAULT_OMNIWHEEL, **data.get("omniwheel", {})}

    return {
        "M_CHASSIS": m,
        "L_COM": l_com,
        "I_CHASSIS": i_chassis,
        "I_TILT": 0.5 * (i_chassis[0] + i_chassis[1]),
        "R_WHEEL": float(wheel["r_wheel"]),
        "M_WHEEL_HUB": float(wheel["m_wheel_hub"]),
        "N_ROLLERS": int(wheel["n_rollers"]),
        "M_ROLLER": float(wheel["m_roller"]),
        "R_ROLLER": float(wheel["r_roller"]),
        "THETA_WHEEL_HUB": float(wheel["theta_hub_spin"]),
    }