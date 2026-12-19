import sympy
from sympy.physics.control import StateSpace
sympy.init_printing()

import scipy as sp
import numpy as np
from math import sin, cos
import matplotlib.pyplot as plt

from pathlib import Path

THIS_DIR = Path(__file__).parent

SAVE_DIR = THIS_DIR.parent.parent.parent / "final_project"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# Use sympy to solve for expression of determinat of Wc Matrix
m_1, m_2, M, l_1, l_2, g = sympy.symbols("m_1 m_2 M l_1 l_2 g")

# create A
A = sympy.zeros(6,6)
A[0, 1] = 1
A[2, 3] = 1
A[4, 5] = 1

A[1, 2] = -m_1*g / M
A[1, 4] = -m_2*g / M

A[3, 2] = (-m_1*g - M*g) / (M*l_1)
A[3, 4] = (-m_2*g) / (M*l_1)

A[5, 2] = (-m_1*g) / (M*l_2)
A[5, 4] = (-m_2*g - M*g) / (M*l_2)


# create B
B = sympy.zeros(6,1)
B[1, 0] = 1/M
B[3, 0] = 1/(M*l_1)
B[5, 0] = 1/(M*l_2)

n = 6

vals_dict = {
    "m_1": 100,
    "m_2": 100,
    "l_1": 20,
    "l_2": 10,
    "M": 1000,
    "g": 9.81,
}

def check_answers():
    # use sympy State Space library to check answers
    ss = StateSpace(A, B, sympy.eye(6), sympy.zeros(6, 1))
    W_c = ss.controllability_matrix()
    print(ss.is_controllable())

def check_positive_definite(A: np.ndarray) -> bool:

    # A = A.T
    is_symmetric = np.allclose(A, A.T)
    lambdas  = np.linalg.eigvalsh(A)
    positive_eigenvalues = np.all(lambdas > 0)

    return is_symmetric and positive_eigenvalues


# X dot = F(X, F)
def nonlinear_system_eq(X, F, vals: dict = vals_dict) -> np.ndarray:

    x, xd, theta1, theta1d, theta2, theta2d = X

    m1 = vals["m_1"]
    m2 = vals["m_2"]
    l1 = vals["l_1"]
    l2 = vals["l_2"]
    M_temp = vals["M"]
    g_temp = vals["g"]

    part1 = M_temp + m1*sin(theta1)**2 + m2*sin(theta2)**2
    part2 = F - (m1*l1*sin(theta1)*theta1d**2 + m1*g_temp*sin(theta1)*cos(theta1)) - (m2*l2*sin(theta2)*theta2d**2 + m2*g_temp*sin(theta2)*cos(theta2))
    xdd = (part2) / part1

    f1 = xd
    f2 = xdd
    f3 = theta1d
    f4 = (xdd * cos(theta1) - g_temp*sin(theta1)) / l1
    f5 = theta2d
    f6 = (xdd * cos(theta2) - g_temp*sin(theta2)) / l2

    return np.array([f1, f2, f3, f4, f5, f6])

def part_cd():
    print("\nPart C ---")
    

    print("\nA Matrix:")
    sympy.pprint(A)

    print("\nB Matrix:")
    sympy.pprint(B)

    # create W_c
    W_c = B.copy()
    for i in range(1, n):
        W_c = sympy.Matrix.hstack(W_c, A**i * B)

    # print("\nW_c Matrix:")
    # sympy.pprint(W_c)
    print(f"\nW_c shape: {W_c.shape}")

    det_W_c = W_c.det()
    det_W_c = sympy.simplify(det_W_c)
    det_W_c = sympy.factor(det_W_c)

    print(f"\ndet(W_c)=")
    sympy.pprint(det_W_c)


    print("\nPart D ---")

    vals = {
        m_1: 100,
        m_2: 100,
        l_1: 20,
        l_2: 10,
        M: 1000,
        g: 9.81,
    }

    A_d = A.subs(vals)
    B_d = B.subs(vals)

    det_W_c_d = det_W_c.subs(vals)

    print("\nA Matrix:")
    sympy.pprint(A_d)
    print("\nB Matrix:")
    sympy.pprint(B_d)
    print(f"\ndet(W_c)={det_W_c_d}")

    A_d_np = np.array(A_d).astype(float)
    B_d_np = np.array(B_d).astype(float)
    # print(A_d_np)
    # print(B_d_np)

    # decide R and Q via Bryson's Rule, used in Matlab docs
    # https://www.mathworks.com/help/control/ref/lti.lqr.html

    R = 1e-6
    Q = np.eye(6,6) * 400
    Q[0,0] = 1
    Q[1,1] = 1
    print(f"R = {R}")
    print(f"Q = {Q}")

    # using scipy's Ricatti Solver
    # https://docs.scipy.org/doc/scipy-1.18.0/reference/generated/scipy.linalg.solve_continuous_are.html
    print("\nSolving for P...")
    P_d = sp.linalg.solve_continuous_are(A_d_np, B_d_np, Q, R)
    print("\tDone!")
    print(P_d.shape)
    print(f"Check P is Positive Definite: {check_positive_definite(P_d)}")

    # Solve for K
    K = (-1/R) * B_d_np.T @ P_d
    print(f"\nK = {K}")
    print(K.shape)

    # Get A + BK for closed loop linear system
    A_con = A_d_np + B_d_np @ K
    print(A_con.shape, A_con.dtype)

    # Lyapunov Indirect Method
    # check eigenvalues of A to test for stablility
    # Real > 0
    lambdas = np.linalg.eigvals(A_con)
    print(f"\nClosed loop eigenvalues: {lambdas}")
    is_stable = np.all(lambdas.real < 0)
    print(f"Stable: {is_stable}")

    def lin_con_system(t, X):
        return A_con @ X

    dt = 3000
    t_final = 100
    ts = np.linspace(0, t_final, dt)

    X0 = np.array([1.0, 0.0, np.deg2rad(15), 0.0, np.deg2rad(10), 0.0])

    # linear
    # xdot = (A + BK) X
    linear_sol = sp.integrate.solve_ivp(
        lin_con_system,
        (0, t_final),
        X0,
        t_eval=ts,
    )

    def nonliner_system(t, X):
        U = (K @ X).item()
        return nonlinear_system_eq(X, U, vals=vals_dict)

    # nonlinear
    # xdot = F(X,U)
    nonlinear_sol = sp.integrate.solve_ivp(
        nonliner_system,
        (0, t_final),
        X0,
        t_eval=ts,
    )

    y_linear = linear_sol.y
    force_linear = (K @ y_linear).ravel()

    y_nonlinear = nonlinear_sol.y
    force_nonlinear = (K @ y_nonlinear).ravel()

    
    # plot

    # x
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(ts, y_linear[0], label="linearized")
    ax.plot(ts, y_nonlinear[0], "--", label="nonlinear")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("x [m]")
    ax.set_title("Part D: cart position x")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(SAVE_DIR / "part_d_x.png", dpi=150)

    # theta 1
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(ts, np.rad2deg(y_linear[2]), label="linearized")
    ax.plot(ts, np.rad2deg(y_nonlinear[2]), "--", label="nonlinear")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("θ1 [deg]")
    ax.set_title("Part D: Theta 1")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(SAVE_DIR / "part_d_theta1.png", dpi=150)

    # theta 2
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(ts, np.rad2deg(y_linear[4]), label="linearized")
    ax.plot(ts, np.rad2deg(y_nonlinear[4]), "--", label="nonlinear")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("θ2 [deg]")
    ax.set_title("Part D: Theta 2")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(SAVE_DIR / "part_d_theta2.png", dpi=150)

    # force
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(ts, force_linear, label="linearized")
    ax.plot(ts, force_nonlinear, "--", label="nonlinear")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("F [N]")
    ax.set_title("Part D: F")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(SAVE_DIR / "part_d_force.png", dpi=150)

    # plt.show()

def part_ef():
    print("\nPart E ---")

    C1 = sympy.Matrix([[1, 0, 0, 0, 0, 0]])

    C2 = sympy.Matrix([
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 1, 0]
    ])
    C3 = sympy.Matrix([
        [1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0]
    ])
    C4 = sympy.Matrix([
        [1, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 1, 0]
    ])

    # O = [C, CA^2, CA^2, CA^4, CA^5]
    # create O
    for j,c in enumerate([C1, C2, C3, C4]):
        O = c.copy()
        for i in range(1, n):
            O = sympy.Matrix.vstack(O, c * A**i)
        
        rank_O = O.rank()
        is_observable = rank_O == 6

        print(f"C{j+1} observable: {is_observable}")

    print("\nPart F ---")
    vals = {
        m_1: 100,
        m_2: 100,
        l_1: 20,
        l_2: 10,
        M: 1000,
        g: 9.81,
    }

    A_d = A.subs(vals)
    B_d = B.subs(vals)
    A_d_np = np.array(A_d).astype(float)
    B_d_np = np.array(B_d).astype(float)

    # choose L from poles

    # tune pole placement
    poles = [-0.5, -0.6, -0.7, -0.8, -0.9, -1.0]

    s = sympy.symbols("s")
    L_1, L_2, L_3, L_4, L_5, L_6 = sympy.symbols("L_1 L_2 L_3 L_4 L_5 L_6")

    L_matrix = sympy.Matrix([L_1, L_2, L_3, L_4, L_5, L_6])

    X0 = np.array([0.0, 0.0, np.deg2rad(5), 0.0, np.deg2rad(-5), 0.0])
    X0_hat = np.zeros(6)
    dt = 3000
    t_final = 60
    ts = np.linspace(0, t_final, dt)
    names = ["C1", "C3", "C4"]
    # unit step
    U = 1.0

    for j, c in enumerate([C1, C3, C4]):
        # outputs that observable
        C = np.array(c).astype(float)

        # find L from characteristic polynomial
        if C.shape[0] == 1: # single output
            charactertistic_eq_poles = sympy.prod([s - p for p in poles])
            # berkowitz sped up code a lot
            charactertistic_eq_det = (s * sympy.eye(6) - (A_d - L_matrix * c)).det(method="berkowitz")

            eqns = sympy.Poly(sympy.expand(charactertistic_eq_det - charactertistic_eq_poles), s).all_coeffs()
            L_sol_sympy = sympy.solve(eqns, [L_1, L_2, L_3, L_4, L_5, L_6])

            L_sol = []
            for l in [L_1, L_2, L_3, L_4, L_5, L_6]:
                L_sol.append(float(L_sol_sympy[l]))
            L_sol_np = np.array(L_sol).reshape(6, 1)
        else: # multi output
            L_sol_np = sp.signal.place_poles(A_d_np.T, C.T, poles).gain_matrix.T

        # TODO finish simulating c and plots
        C = np.array(c).astype(float)

        print(f"\nL for {names[j]} = {L_sol_np}")

        # Simulate

        name = names[j]

        # linear
        # xdot = A X + B U,  x_hat_dot = A X_hat + B U + L (y - C X_hat)
        def lin_observer_system(t, Z):
            X = Z[:6]
            X_hat = Z[6:]
            y = C @ X
            X_dot = A_d_np @ X + B_d_np[:, 0] * U
            X_hat_dot = A_d_np @ X_hat + B_d_np[:, 0] * U + L_sol_np @ (y - C @ X_hat)
            return np.concatenate([X_dot, X_hat_dot])

        linear_sol = sp.integrate.solve_ivp(
            lin_observer_system,
            (0, t_final),
            np.concatenate([X0, X0_hat]),
            t_eval=ts,
        )

        # nonlinear
        # xdot = F(X, U),  x_hat_dot = A X_hat + B U + L (y - C X_hat)
        def nonlin_observer_system(t, Z):
            X = Z[:6]
            X_hat = Z[6:]
            y = C @ X
            X_dot = nonlinear_system_eq(X, U, vals=vals_dict)
            X_hat_dot = A_d_np @ X_hat + B_d_np[:, 0] * U + L_sol_np @ (y - C @ X_hat)
            return np.concatenate([X_dot, X_hat_dot])

        nonlinear_sol = sp.integrate.solve_ivp(
            nonlin_observer_system,
            (0, t_final),
            np.concatenate([X0, X0_hat]),
            t_eval=ts,
        )

        y_linear = linear_sol.y[:6]
        y_hat_linear = linear_sol.y[6:]

        y_nonlinear = nonlinear_sol.y[:6]
        y_hat_nonlinear = nonlinear_sol.y[6:]

        # plot

        # x
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(ts, y_linear[0], label="actual, linear")
        ax.plot(ts, y_hat_linear[0], "--", label="estimate, linear")
        ax.plot(ts, y_nonlinear[0], label="actual, nonlinear")
        ax.plot(ts, y_hat_nonlinear[0], "--", label="estimate, nonlinear")
        ax.set_xlabel("t (s)")
        ax.set_ylabel("x (m)")
        ax.set_title(f"Part F: x, output {name}")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(SAVE_DIR / f"part_f_{name}_x.png", dpi=150)

        # theta 1
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(ts, np.rad2deg(y_linear[2]), label="actual, linear")
        ax.plot(ts, np.rad2deg(y_hat_linear[2]), "--", label="estimate, linear")
        ax.plot(ts, np.rad2deg(y_nonlinear[2]), label="actual, nonlinear")
        ax.plot(ts, np.rad2deg(y_hat_nonlinear[2]), "--", label="estimate, nonlinear")
        ax.set_xlabel("t (s)")
        ax.set_ylabel("theta 1 (degrees)")
        ax.set_title(f"Part F: Theta 1, output {name}")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(SAVE_DIR / f"part_f_{name}_theta1.png", dpi=150)

        # theta 2
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(ts, np.rad2deg(y_linear[4]), label="actual, linear")
        ax.plot(ts, np.rad2deg(y_hat_linear[4]), "--", label="estimate, linear")
        ax.plot(ts, np.rad2deg(y_nonlinear[4]), label="actual, nonlinear")
        ax.plot(ts, np.rad2deg(y_hat_nonlinear[4]), "--", label="estimate, nonlinear")
        ax.set_xlabel("t (s)")
        ax.set_ylabel("theta 2 (degrees)")
        ax.set_title(f"Part F: Theta 2, output {name}")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(SAVE_DIR / f"part_f_{name}_theta2.png", dpi=150)

    # plt.show()

def part_g():
    print("\nPart G ---")
    vals = {
        m_1: 100,
        m_2: 100,
        l_1: 20,
        l_2: 10,
        M: 1000,
        g: 9.81,
    }

    A_d = A.subs(vals)
    B_d = B.subs(vals)
    A_d_np = np.array(A_d).astype(float)
    B_d_np = np.array(B_d).astype(float)

    # same as Part D
    R = 1e-6
    Q = np.eye(6, 6) * 400
    Q[0, 0] = 1
    Q[1, 1] = 1
    # solve ricatti equation again for LQR
    P_d = sp.linalg.solve_continuous_are(A_d_np, B_d_np, Q, R)
    K = (-1/R) * B_d_np.T @ P_d
    print(f"K = {K}")

    # C = C1 from Part E
    C = np.array([[1, 0, 0, 0, 0, 0]], dtype=float)

    # process noise
    # noise from force
    # noise from model being wrong
    Qw = 1e3 * B_d_np @ B_d_np.T + 1e-4 * np.eye(6)
    # measurement noise
    Rv = np.array([[1e-5]])
    P_f = sp.linalg.solve_continuous_are(A_d_np.T, C.T, Qw, Rv)
    L = P_f @ C.T @ np.linalg.inv(Rv)
    print(f"Check P_f is Positive Definite: {check_positive_definite(P_f)}")
    print(f"L = {L.ravel()}")

    print(f"\neigenvalues for (A + BK) = {np.linalg.eigvals(A_d_np + B_d_np @ K)}")
    print(f"\neigenvalues for (A - LC) = {np.linalg.eigvals(A_d_np - L @ C)}")

    dt = 3000
    t_final = 150
    ts = np.linspace(0, t_final, dt)

    X0 = np.array([1.0, 0.0, np.deg2rad(15), 0.0, np.deg2rad(10), 0.0])
    X0_hat = np.zeros(6)

    # U = K Xhat
    def lqg_nonlinear_system(t, Z):
        X = Z[:6]
        X_hat = Z[6:]
        y = C @ X
        U = (K @ X_hat).item()
        X_dot = nonlinear_system_eq(X, U, vals=vals_dict)
        X_hat_dot = A_d_np @ X_hat + B_d_np[:, 0] * U + L @ (y - C @ X_hat)
        return np.concatenate([X_dot, X_hat_dot])

    lqg_sol = sp.integrate.solve_ivp(
        lqg_nonlinear_system,
        (0, t_final),
        np.concatenate([X0, X0_hat]),
        t_eval=ts,
    )
    y_lqg = lqg_sol.y[:6]
    y_hat_lqg = lqg_sol.y[6:]
    force_lqg = (K @ y_hat_lqg).ravel()

    # plot
    # x
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(ts, y_lqg[0], label="acutal")
    ax.plot(ts, y_hat_lqg[0], "--", label="estimate")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("x (m)")
    ax.set_title("Part G: x")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(SAVE_DIR / "part_g_x.png", dpi=150)

    # theta 1
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(ts, np.rad2deg(y_lqg[2]), label="acutal")
    ax.plot(ts, np.rad2deg(y_hat_lqg[2]), "--", label="estimate")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("theta 1 (degrees)")
    ax.set_title("Part G: Theta 1")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(SAVE_DIR / "part_g_theta1.png", dpi=150)

    # theta 2
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(ts, np.rad2deg(y_lqg[4]), label="acutal")
    ax.plot(ts, np.rad2deg(y_hat_lqg[4]), "--", label="estimate")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("theta 2 (degrees)")
    ax.set_title("Part G: LQG Theta 2")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(SAVE_DIR / "part_g_theta2.png", dpi=150)

    # force
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(ts, force_lqg)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("F (N)")
    ax.set_title("Part G: F")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(SAVE_DIR / "part_g_force.png", dpi=150)


def main():
    print("ENPM667: Final Project")

    part_cd()
    part_ef()
    part_g()


if __name__ == "__main__":
    main()