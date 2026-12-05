import numpy as np


def wrap_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


class ZeroTorqueController:
    """Stage 1: zero torque on all motors so the ballbot tips and falls."""

    def reset(self) -> None:
        pass

    def compute(self, x: np.ndarray, dt: float) -> np.ndarray:
        return np.zeros(3)


class LQRController:
    """
    Stage 2: u = -K @ (x - x_ref) with a smooth reference governor for safe
    (x, y) waypoint tracking and (vx, vy, wz) velocity tracking.
    """

    def __init__(
        self,
        K: np.ndarray,
        r_ball: float = 0.12,
        torque_limit: float = 0.5,
        max_speed: float = 0.45,
        max_accel: float = 0.35,
        max_pos_err: float = 0.20,
        max_yaw_rate: float = 0.8,
        max_yaw_accel: float = 1.0,
        max_yaw_err_deg: float = 25.0,
        tilt_guard_start_deg: float = 8.0,
        tilt_guard_stop_deg: float = 14.0,
    ):
        self.K = np.asarray(K, dtype=float)
        self.r_ball = float(r_ball)
        self.torque_limit = float(torque_limit)

        # Reference governor limits
        self.max_speed = float(max_speed)
        self.max_accel = float(max_accel)
        self.max_pos_err = float(max_pos_err)
        self.max_yaw_rate = float(max_yaw_rate)
        self.max_yaw_accel = float(max_yaw_accel)
        self.max_yaw_err = float(np.deg2rad(max_yaw_err_deg))
        self.tilt_guard_start = float(np.deg2rad(tilt_guard_start_deg))
        self.tilt_guard_stop = float(np.deg2rad(tilt_guard_stop_deg))

        # Command mode & targets
        self.cmd_mode = "position"       # "position" or "velocity"
        self.goal_xy = np.zeros(2)
        self.goal_yaw = 0.0
        self.vel_cmd = np.zeros(2)       # [vx, vy] in vel_frame
        self.wz_cmd = 0.0                # [rad/s]
        self.vel_frame = "body"          # "body" (heading-aligned) or "world"

        # Internal virtual carrot state (world frame)
        self.p_virt = np.zeros(2)
        self.v_virt = np.zeros(2)
        self.yaw_virt = 0.0
        self.wz_virt = 0.0
        self._initialized = False

    def reset(self) -> None:
        self.p_virt[:] = 0.0
        self.v_virt[:] = 0.0
        self.yaw_virt = 0.0
        self.wz_virt = 0.0
        self._initialized = False

    def set_target_position(self, x: float, y: float, yaw: float | None = None) -> None:
        """Command the ballbot to drive to world floor position (x, y) [m]."""
        self.cmd_mode = "position"
        self.goal_xy = np.array([x, y], dtype=float)
        if yaw is not None:
            self.goal_yaw = wrap_angle(yaw)

    def set_target_velocity(
        self, vx: float, vy: float, wz: float = 0.0, frame: str = "body"
    ) -> None:
        """Command planar velocity (vx, vy) [m/s] and yaw rate wz [rad/s]."""
        if frame not in ("body", "world"):
            raise ValueError("frame must be 'body' or 'world'")
        self.cmd_mode = "velocity"
        self.vel_cmd = np.array([vx, vy], dtype=float)
        self.wz_cmd = float(wz)
        self.vel_frame = frame

    def _ball_world_xy(self, x: np.ndarray) -> np.ndarray:
        """Recover world (x, y) from state x = [..., theta_z, phi_x, phi_y, ...]."""
        theta_z = x[2]
        cz, sz = np.cos(theta_z), np.sin(theta_z)
        # In state_extractor.py: p_L = [rK * phi_y, -rK * phi_x]
        p_L_x = self.r_ball * x[4]
        p_L_y = -self.r_ball * x[3]
        return np.array([
            cz * p_L_x - sz * p_L_y,
            sz * p_L_x + cz * p_L_y,
        ])

    def reached_goal(self, x: np.ndarray, pos_tol: float = 0.06, vel_tol: float = 0.08) -> bool:
        """Return True when the ball is within pos_tol of goal_xy and nearly stopped."""
        if self.cmd_mode != "position":
            return False
        p_ball = self._ball_world_xy(x)
        v_speed = self.r_ball * float(np.hypot(x[8], x[9]))
        return float(np.linalg.norm(p_ball - self.goal_xy)) < pos_tol and v_speed < vel_tol

    def _update_reference(self, p_ball: np.ndarray, theta_z: float, tilt: float, dt: float) -> None:
        if not self._initialized:
            self.p_virt = p_ball.copy()
            self.v_virt[:] = 0.0
            self.yaw_virt = float(theta_z)
            self.wz_virt = 0.0
            self._initialized = True

        # Tilt guard: smoothly reduce commanded speed to 0 if body leans too far
        if tilt <= self.tilt_guard_start:
            guard = 1.0
        elif tilt >= self.tilt_guard_stop:
            guard = 0.0
        else:
            guard = 1.0 - (tilt - self.tilt_guard_start) / (
                self.tilt_guard_stop - self.tilt_guard_start
            )

        # 1. Compute desired carrot velocity (world frame) and desired yaw rate
        if self.cmd_mode == "position":
            to_goal = self.goal_xy - self.p_virt
            dist = float(np.linalg.norm(to_goal))
            if dist < 1e-4:
                v_des = np.zeros(2)
                self.p_virt = self.goal_xy.copy()
            else:
                # Braking curve uses 70% of max_accel so rate-limiter never overshoots
                a_brake = 0.7 * self.max_accel
                speed_des = min(self.max_speed, np.sqrt(2.0 * a_brake * dist)) * guard
                v_des = (to_goal / dist) * speed_des

            yaw_to_goal = wrap_angle(self.goal_yaw - self.yaw_virt)
            wz_des = float(
                np.clip(2.0 * yaw_to_goal, -self.max_yaw_rate, self.max_yaw_rate) * guard
            )
        else:
            if self.vel_frame == "body":
                cz, sz = np.cos(theta_z), np.sin(theta_z)
                R_IL = np.array([[cz, -sz], [sz, cz]])
                v_des = R_IL @ self.vel_cmd
            else:
                v_des = self.vel_cmd.copy()

            speed = float(np.linalg.norm(v_des))
            if speed > self.max_speed:
                v_des = v_des * (self.max_speed / speed)
            v_des = v_des * guard
            wz_des = float(np.clip(self.wz_cmd, -self.max_yaw_rate, self.max_yaw_rate) * guard)

        # 2. Acceleration-limit carrot velocity and integrate
        dv = v_des - self.v_virt
        dv_norm = float(np.linalg.norm(dv))
        max_dv = self.max_accel * dt
        if dv_norm > max_dv:
            dv = dv * (max_dv / dv_norm)
        self.v_virt += dv
        self.p_virt += self.v_virt * dt

        if self.cmd_mode == "position":
            # Prevent stepping past the goal on the final tick
            if float(np.linalg.norm(self.goal_xy - self.p_virt)) < 1e-3 and float(
                np.linalg.norm(self.v_virt)
            ) < 0.02:
                self.p_virt = self.goal_xy.copy()
                self.v_virt[:] = 0.0

        dwz = float(np.clip(wz_des - self.wz_virt, -self.max_yaw_accel * dt, self.max_yaw_accel * dt))
        self.wz_virt += dwz
        self.yaw_virt = wrap_angle(self.yaw_virt + self.wz_virt * dt)

        # 3. Safety leash: prevent virtual carrot from running away during disturbances
        pos_lead = self.p_virt - p_ball
        lead_dist = float(np.linalg.norm(pos_lead))
        if lead_dist > self.max_pos_err:
            self.p_virt = p_ball + pos_lead * (self.max_pos_err / lead_dist)

        yaw_lead = wrap_angle(self.yaw_virt - theta_z)
        if abs(yaw_lead) > self.max_yaw_err:
            self.yaw_virt = wrap_angle(theta_z + np.sign(yaw_lead) * self.max_yaw_err)

    def compute(self, x: np.ndarray, dt: float) -> np.ndarray:
        theta_z = float(x[2])
        tilt = float(np.hypot(x[0], x[1]))
        p_ball = self._ball_world_xy(x)

        self._update_reference(p_ball, theta_z, tilt, dt)

        # Rotate position error & velocity reference into yaw-aligned frame L
        cz, sz = np.cos(theta_z), np.sin(theta_z)
        R_LI = np.array([[cz, sz], [-sz, cz]])

        e_p_L = R_LI @ (p_ball - self.p_virt)
        v_ref_L = R_LI @ self.v_virt

        # Error state e = x - x_ref (body tilt targets remain 0)
        e = x.copy()
        e[2] = wrap_angle(theta_z - self.yaw_virt)
        e[3] = -e_p_L[1] / self.r_ball                  # phi_x error
        e[4] =  e_p_L[0] / self.r_ball                  # phi_y error
        e[7] = x[7] - self.wz_virt                      # dtheta_z error
        e[8] = x[8] - (-v_ref_L[1] / self.r_ball)       # dphi_x error
        e[9] = x[9] - ( v_ref_L[0] / self.r_ball)       # dphi_y error

        u = -self.K @ e

        # Proportional saturation preserves torque direction (no false yaw spin)
        max_u = float(np.max(np.abs(u)))
        if max_u > self.torque_limit:
            u = u * (self.torque_limit / max_u)
        return u


class PIDController:
    """Stage 2 alternative: decoupled roll/pitch/yaw PID projected onto 3 omniwheels."""

    def __init__(self, kp, ki, kd, alpha: float = np.pi / 4, torque_limit: float = 0.5):
        self.kp = np.asarray(kp, dtype=float)
        self.ki = np.asarray(ki, dtype=float)
        self.kd = np.asarray(kd, dtype=float)
        self.integral = np.zeros(3)
        self.torque_limit = torque_limit

        betas = np.array([0.0, 2 * np.pi / 3, 4 * np.pi / 3])
        M = np.array([
            np.sin(alpha) * np.cos(betas),
            np.sin(alpha) * np.sin(betas),
            -np.cos(alpha) * np.ones(3),
        ])
        self.M_inv = np.linalg.inv(M)

    def reset(self) -> None:
        self.integral[:] = 0.0

    def compute(self, x: np.ndarray, dt: float) -> np.ndarray:
        theta = x[0:3]
        theta_dot = x[5:8]
        error = -theta
        self.integral += error * dt
        tau_virtual = self.kp * error + self.ki * self.integral - self.kd * theta_dot
        u = self.M_inv @ tau_virtual
        max_u = float(np.max(np.abs(u)))
        if max_u > self.torque_limit:
            u = u * (self.torque_limit / max_u)
        return u