"""Compute the 3x10 LQR gain matrix K matched exactly to models/ballbot.xml."""
import numpy as np
from scipy.linalg import solve_continuous_are

from mass_props import load_chassis_props
_PROPS = load_chassis_props()

def compute_lqr_gain(
    g: float = 9.81,
    rK: float = 0.12,
    rW: float = _PROPS["R_WHEEL"],
    l: float = _PROPS["L_COM"],
    m_chassis: float = _PROPS["M_CHASSIS"],
    m_wheel: float = _PROPS["M_WHEEL_HUB"],
    n_rollers: int = _PROPS["N_ROLLERS"],
    m_roller: float = _PROPS["M_ROLLER"],
    r_roller: float = _PROPS["R_ROLLER"],
    mK: float = 0.60,
    I_chassis_com: tuple[float, float, float] = _PROPS["I_CHASSIS"],
    ThetaWi_hub: float = _PROPS["THETA_WHEEL_HUB"],
    motor_armature: float = 5e-4,
    alpha: float = np.deg2rad(45.0),
    Q_diag: tuple[float, ...] = (100, 100, 40, 20, 20, 50, 50, 20, 10, 10),
    R_diag: tuple[float, float, float] = (100.0, 100.0, 100.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Linearize the 3D ballbot around q = 0, dq = 0, u = 0 and solve CARE for K.

    State vector:
        x = [thetax, thetay, thetaz, phix, phiy, dthetax, dthetay, dthetaz, dphix, dphiy]
    Control vector:
        u = [T1, T2, T3]  (motor torques in N*m)
    """
    m_wheel_tot = m_wheel + n_rollers * m_roller
    mAW = m_chassis + 3.0 * m_wheel_tot
    ThetaKi = (2.0 / 3.0) * mK * (rK ** 2)

    # Wheel hub ring geometry relative to ball center
    r_hub = rK + rW
    rho = r_hub * np.sin(alpha)
    z_w = r_hub * np.cos(alpha)

    # Effective CoM height and parallel-axis inertia about ball center (exact 3-fold symmetry)
    l_eff = (m_chassis * l + 3.0 * m_wheel_tot * z_w) / mAW
    A_ThetaAWx = I_chassis_com[0] + m_chassis * (l ** 2) + 3.0 * m_wheel_tot * (0.5 * rho**2 + z_w**2)
    A_ThetaAWy = I_chassis_com[1] + m_chassis * (l ** 2) + 3.0 * m_wheel_tot * (0.5 * rho**2 + z_w**2)
    A_ThetaAWz = I_chassis_com[2] + 3.0 * m_wheel_tot * (rho**2)

    # Effective wheel spin inertia (hub + roller ring + reflected motor armature)
    r_ring = rW - r_roller
    ThetaWi = ThetaWi_hub + n_rollers * m_roller * (r_ring ** 2) + motor_armature

    # 1. Mass matrix M0 (5x5) at equilibrium q = 0
    M0 = np.zeros((5, 5))
    M0[0, 0] = A_ThetaAWx
    M0[1, 1] = A_ThetaAWy
    M0[2, 2] = A_ThetaAWz

    m_ball_eff = (mK + mAW) * (rK ** 2) + ThetaKi
    M0[3, 3] = m_ball_eff
    M0[4, 4] = m_ball_eff

    coupling = mAW * rK * l_eff
    M0[0, 3] = M0[3, 0] = coupling
    M0[1, 4] = M0[4, 1] = coupling

    # 2. Omniwheel inertia + torque input matrix dR/du (5x3)
    betas = [0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0]
    dR_du0 = np.zeros((5, 3))

    for i, beta in enumerate(betas):
        # Strictly orthogonal to radial vector r_hat for all alpha
        A_MW = np.array([
            np.cos(alpha) * np.cos(beta),
            np.cos(alpha) * np.sin(beta),
            -np.sin(alpha),
        ])
        v_i = -(rK / rW) * A_MW

        J_Ti = np.zeros(5)
        J_Ti[0:3] = A_MW - v_i
        J_Ti[3:5] = v_i[0:2]

        M0 += ThetaWi * np.outer(J_Ti, J_Ti)

        dR_du0[0:3, i] = -v_i
        dR_du0[3:5, i] = v_i[0:2]

    # 3. Gravity stiffness dR/dq (5x5) at equilibrium
    dR_dq0 = np.zeros((5, 5))
    dR_dq0[0, 0] = mAW * g * l_eff
    dR_dq0[1, 1] = mAW * g * l_eff

    # 4. Continuous-time state-space matrices A0 (10x10), B0 (10x3)
    A0 = np.zeros((10, 10))
    A0[0:5, 5:10] = np.eye(5)
    A0[5:10, 0:5] = np.linalg.solve(M0, dR_dq0)

    B0 = np.zeros((10, 3))
    B0[5:10, :] = np.linalg.solve(M0, dR_du0)

    # 5. Solve Continuous Algebraic Riccati Equation (CARE)
    Q = np.diag(Q_diag)
    R = np.diag(R_diag)
    P = solve_continuous_are(A0, B0, Q, R)
    K = np.linalg.solve(R, B0.T @ P)

    eigvals = np.linalg.eigvals(A0 - B0 @ K)
    if np.any(np.real(eigvals) >= 0):
        raise RuntimeError(f"Unstable closed-loop eigenvalues: {eigvals}")

    return K, A0, B0