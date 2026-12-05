"""Compute the 3x10 LQR gain matrix K matching ballbot_3d_model_ new.m."""
import numpy as np
from scipy.linalg import solve_continuous_are


def compute_lqr_gain(
    g: float = 9.81,
    rK: float = 0.12,
    rW: float = 0.03,
    l: float = 0.18,
    m_chassis: float = 2.50,
    m_wheel: float = 0.08,
    mK: float = 0.60,
    I_chassis_com: tuple[float, float, float] = (0.04, 0.04, 0.015),
    ThetaWi: float = 5e-5,
    alpha: float = np.pi / 4,
    Q_diag: tuple[float, ...] = (80, 80, 25, 4, 4, 18, 18, 6, 4, 4),
    R_diag: tuple[float, float, float] = (2000.0, 2000.0, 2000.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Linearize the 3D ballbot around q = 0, dq = 0, u = 0 and solve CARE for K.

    State vector:
        x = [thetax, thetay, thetaz, phix, phiy, dthetax, dthetay, dthetaz, dphix, dphiy]
    Control vector:
        u = [T1, T2, T3]  (motor torques in N*m)
    """
    mAW = m_chassis + 3.0 * m_wheel
    ThetaKi = (2.0 / 3.0) * mK * (rK ** 2)

    # Transfer chassis CoM inertia to the ball center (Steiner's theorem, as in MATLAB)
    A_ThetaAWx = I_chassis_com[0] + mAW * (l ** 2)
    A_ThetaAWy = I_chassis_com[1] + mAW * (l ** 2)
    A_ThetaAWz = I_chassis_com[2]

    # 1. Mass matrix M0 (5x5) at equilibrium q = 0
    M0 = np.zeros((5, 5))
    M0[0, 0] = A_ThetaAWx
    M0[1, 1] = A_ThetaAWy
    M0[2, 2] = A_ThetaAWz

    m_ball_eff = (mK + mAW) * (rK ** 2) + ThetaKi
    M0[3, 3] = m_ball_eff
    M0[4, 4] = m_ball_eff

    # Coupling between body tilt (thetax, thetay) and ball roll (phix, phiy)
    coupling = mAW * rK * l
    M0[0, 3] = M0[3, 0] = coupling
    M0[1, 4] = M0[4, 1] = coupling

    # 2. Omniwheel inertia + torque input matrix dR/du (5x3)
    betas = [0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0]
    dR_du0 = np.zeros((5, 3))

    for i, beta in enumerate(betas):
        A_MW = np.array([
            np.cos(beta) * np.sin(alpha),
            np.sin(beta) * np.sin(alpha),
            -np.cos(alpha),
        ])
        # (A_rPKi x A_di) / rW from ballbot_3d_model_ new.m
        v_i = (rK / rW) * np.array([
            -np.cos(alpha) * np.cos(beta),
            -np.cos(alpha) * np.sin(beta),
            np.sin(alpha),
        ])

        # Jacobian of wheel angular speed A_OmegaWi w.r.t. dq = [dtheta(3), dphi(2)]
        J_Ti = np.zeros(5)
        J_Ti[0:3] = A_MW - v_i
        J_Ti[3:5] = v_i[0:2]

        M0 += ThetaWi * np.outer(J_Ti, J_Ti)

        # fNP = J_Ti^T * T_i + J_CT^T * (-A_MW * T_i)
        dR_du0[0:3, i] = -v_i
        dR_du0[3:5, i] = v_i[0:2]

    # 3. Gravity stiffness dR/dq (5x5) at equilibrium
    dR_dq0 = np.zeros((5, 5))
    dR_dq0[0, 0] = mAW * g * l
    dR_dq0[1, 1] = mAW * g * l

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


if __name__ == "__main__":
    K, A0, B0 = compute_lqr_gain()
    np.set_printoptions(precision=3, suppress=True, linewidth=120)
    print("LQR Gain Matrix K (3x10):")
    print(K)
    eigs = np.linalg.eigvals(A0 - B0 @ K)
    print("\nMax real(eigenvalue):", np.max(np.real(eigs)))