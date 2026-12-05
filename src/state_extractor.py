import numpy as np
import mujoco


class BallbotStateExtractor:
    """Converts MuJoCo qpos/qvel into the 10-state vector x from ballbot_3d_model_ new.m."""

    def __init__(self, model: mujoco.MjModel, r_ball: float = 0.12):
        self.r_ball = r_ball
        self.ball_qpos = model.joint("ball_free").qposadr[0]
        self.ball_qvel = model.joint("ball_free").dofadr[0]
        self.chassis_qpos = model.joint("chassis_free").qposadr[0]
        self.chassis_qvel = model.joint("chassis_free").dofadr[0]

    def extract(self, data: mujoco.MjData) -> np.ndarray:
        # 1. Body orientation R_IA = Rz(theta_z) * Ry(theta_y) * Rx(theta_x)
        q_body = data.qpos[self.chassis_qpos + 3 : self.chassis_qpos + 7]
        R_IA = np.zeros(9)
        mujoco.mju_quat2Mat(R_IA, q_body)
        R_IA = R_IA.reshape(3, 3)

        theta_y = np.arcsin(np.clip(-R_IA[2, 0], -1.0, 1.0))
        theta_x = np.arctan2(R_IA[2, 1], R_IA[2, 2])
        theta_z = np.arctan2(R_IA[1, 0], R_IA[0, 0])

        # 2. Body Euler rates from body-frame gyro: A_OmegaA = J * ThetaDot
        A_OmegaA = data.qvel[self.chassis_qvel + 3 : self.chassis_qvel + 6].copy()
        sx, cx = np.sin(theta_x), np.cos(theta_x)
        sy, cy = np.sin(theta_y), np.cos(theta_y)
        J = np.array([
            [1.0,  0.0, -sy],
            [0.0,   cx,  sx * cy],
            [0.0,  -sx,  cx * cy],
        ])
        dtheta = np.linalg.solve(J, A_OmegaA)

        # 3. Ball position & linear velocity in yaw-aligned frame L (R_IL = Rz(theta_z))
        cz, sz = np.cos(theta_z), np.sin(theta_z)
        R_LI = np.array([
            [ cz,  sz, 0.0],
            [-sz,  cz, 0.0],
            [0.0, 0.0, 1.0],
        ])

        # Pure-rolling mapping: x_L = rK * phi_y, y_L = -rK * phi_x
        p_ball = data.qpos[self.ball_qpos : self.ball_qpos + 3]
        p_L = R_LI @ p_ball
        phi_x = -p_L[1] / self.r_ball
        phi_y =  p_L[0] / self.r_ball

        # Freejoint qvel[0:3] is linear velocity in world coordinates
        v_ball = data.qvel[self.ball_qvel : self.ball_qvel + 3]
        v_L = R_LI @ v_ball
        dphi_x = -v_L[1] / self.r_ball
        dphi_y =  v_L[0] / self.r_ball

        return np.array([
            theta_x, theta_y, theta_z, phi_x, phi_y,
            dtheta[0], dtheta[1], dtheta[2], dphi_x, dphi_y,
        ])