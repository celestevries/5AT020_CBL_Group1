import numpy as np
from qpsolvers import solve_qp


class MPCController:
    def __init__(self, env, Q, P, R, N=5):
        self.env = env
        self.N = N  # prediction horizon

        # dynamic sizes from environment matrices
        n_x = env.ad.shape[0]
        n_y = env.cd.shape[0]
        n_u = env.bd.shape[1]

        # Augmented system xn = [delta_x; y]
        # Ae = [[ad, 0],
        #       [cd @ ad, I]]
        self.Ae = np.vstack((
            np.hstack((env.ad, np.zeros((n_x, n_y)))),
            np.hstack((env.cd @ env.ad, np.eye(n_y)))
        ))

        # Be = [[bd],
        #       [cd @ bd]]
        self.Be = np.vstack((env.bd, env.cd @ env.bd))

        # Ce maps augmented state -> output (select appended y)
        self.Ce = np.hstack((np.zeros((n_y, n_x)), np.eye(n_y)))

        # persistent variables
        self.x_old = np.zeros((n_x, 1))
        self.u_old = np.zeros((n_u, 1))
        self.xn_old = np.zeros((n_x + n_y, 1))

        # sizes for stacked horizon
        self.n_xn = self.Ae.shape[0]
        self.n_du = self.Be.shape[1]
        self.n_y = self.Ce.shape[0]

        # Build prediction matrices Phi and Gamma
        self.Phi = np.zeros((self.N * self.n_y, self.n_xn))
        self.Gamma = np.zeros((self.N * self.n_y, self.N * self.n_du))
        for i in range(self.N):
            r0 = i * self.n_y
            r1 = r0 + self.n_y
            self.Phi[r0:r1, :] = self.Ce @ np.linalg.matrix_power(self.Ae, i + 1)
            for j in range(i + 1):
                c0 = j * self.n_du
                c1 = c0 + self.n_du
                self.Gamma[r0:r1, c0:c1] = self.Ce @ np.linalg.matrix_power(self.Ae, i - j) @ self.Be

        # Accept scalar or matrix weights
        Qm = Q * np.eye(self.n_y) if np.isscalar(Q) else np.atleast_2d(Q)
        Pm = P * np.eye(self.n_y) if np.isscalar(P) else np.atleast_2d(P)
        Rm = R * np.eye(self.n_du) if np.isscalar(R) else np.atleast_2d(R)

        # Omega: stacked tracking weight, last block replaced with Pm
        self.Omega = np.kron(np.eye(self.N), Qm)
        self.Omega[-self.n_y:, -self.n_y:] = Pm
        self.Psi = np.kron(np.eye(self.N), Rm)

    def cost_function_matrices(self, yref):
        yref = np.asarray(yref).reshape(-1, 1)
        R_k = np.tile(yref, (self.N, 1))

        G = 2 * (self.Psi + self.Gamma.T @ self.Omega @ self.Gamma)
        F = 2 * (self.Gamma.T @ self.Omega)

        # make symmetric positive definite for solver stability
        H = 0.5 * (G + G.T) + 1e-8 * np.eye(G.shape[0])
        q = F @ (self.Phi @ self.xn_old - R_k)
        return H, q

    def restriction_matrices(self, umin, umax, dumin, dumax, ymin, ymax):
        # ensure column vectors
        umin = np.asarray(umin).reshape(-1, 1)
        umax = np.asarray(umax).reshape(-1, 1)
        dumin = np.asarray(dumin).reshape(-1, 1)
        dumax = np.asarray(dumax).reshape(-1, 1)
        ymin = np.asarray(ymin).reshape(-1, 1)
        ymax = np.asarray(ymax).reshape(-1, 1)

        C1 = np.kron(np.ones((self.N, 1)), np.eye(self.n_du))
        C2 = np.tril(np.kron(np.ones((self.N, self.N)), np.eye(self.n_du)))

        M1 = np.vstack((-C2, C2))
        N1 = np.vstack((np.kron(-umin, np.ones((self.N, 1))) + C1 @ self.u_old,
                        np.kron(umax, np.ones((self.N, 1))) - C1 @ self.u_old))

        M2 = np.vstack((-np.eye(self.N * self.n_du), np.eye(self.N * self.n_du)))
        N2 = np.vstack((np.kron(dumin, np.ones((self.N, 1))),
                        np.kron(dumax, np.ones((self.N, 1)))))

        M3 = np.vstack((-self.Gamma, self.Gamma))
        N3 = np.vstack((np.kron(-ymin, np.ones((self.N, 1))) + self.Phi @ self.xn_old,
                        np.kron(ymax, np.ones((self.N, 1))) - self.Phi @ self.xn_old))

        M = np.vstack((M1, M2, M3))
        N = np.vstack((N1, N2, N3))
        return M, N

    def compute_input(self, x, y, yref, umax=600, dumax=1200, ymax=1.0e20):
        # ensure column vectors
        x = np.asarray(x).reshape(-1, 1)
        y = np.asarray(y).reshape(-1, 1)
        yref = np.asarray(yref).reshape(-1, 1)

        # augmented state = [delta_x; y]
        delta_x = x - self.x_old
        self.xn_old = np.vstack((delta_x, y))
        self.x_old = x.copy()

        # per-channel limits
        umax_v = np.ones((self.n_du, 1)) * umax
        umin_v = -umax_v
        dumax_v = np.ones((self.n_du, 1)) * dumax
        dumin_v = -dumax_v
        ymax_v = np.ones((self.n_y, 1)) * ymax
        ymin_v = -ymax_v

        H, q = self.cost_function_matrices(yref)
        M, N = self.restriction_matrices(umin_v, umax_v, dumin_v, dumax_v, ymin_v, ymax_v)

        q = np.asarray(q).reshape(-1)
        h = np.asarray(N).reshape(-1)

        # try solve with constraints; fallback to unconstrained solve
        try:
            du = solve_qp(H, q, M, h, solver="osqp")
            if du is None:
                du = -np.linalg.solve(H, q)
        except Exception:
            du = -np.linalg.solve(H, q)

        du = np.asarray(du).reshape(-1, 1)
        u = du[0:self.n_du, :].reshape(self.n_du, 1) + self.u_old
        # saturate absolute u
        u = np.clip(u, -umax_v, umax_v)
        self.u_old = u.copy()
        return u.flatten()

    def compute_input(self, x, y, yref, umax=600, dumax=1200, ymax=1.0000e+20):
        # Ensure column vectors with correct shapes
        x = np.asarray(x).reshape(-1, 1)
        y = np.asarray(y).reshape(-1, 1)
        yref = np.asarray(yref).reshape(-1, 1)

        # Define xn_old = [x - x_old; y]
        delta_x = x - self.x_old
        self.xn_old = np.vstack((delta_x, y))
        self.x_old = x.copy()

        # Input constraints (vectorized for n_u)
        umax = np.ones((self.Be.shape[1], 1)) * umax
        umin = -umax
        dumax = np.ones((self.Be.shape[1], 1)) * dumax
        dumin = -dumax
        ymax = np.ones((self.n_y, 1)) * ymax
        ymin = -ymax

        # Weights and constraints
        Q, q = self.cost_function_matrices(yref)
        M, N = self.restriction_matrices(umin, umax, dumin, dumax, ymin, ymax)

        # q shape flatten for solver
        q = np.asarray(q).reshape(-1)

        # solve (currently constraints not passed through in original use - keep same behavior)
        du = solve_qp(Q, q, solver="osqp")
        # build updated input (first n_u entries)
        u = np.asarray(du[0:self.Be.shape[1]]).reshape(-1, 1) + self.u_old
        self.u_old = u.copy()

        return u.flatten()

class PIController:
    def __init__(self, Kp, Ki, Ts, umax):
        self.Kp = Kp
        self.Ki = Ki
        self.Ts = Ts
        self.umax = umax
        # lazy init so accumulator matches reference shape
        self.error_sum = None

    def reset(self):
        self.error_sum = None

    def control(self, reference, measured):
        import numpy as np
        ref = np.asarray(reference).flatten()
        meas = np.asarray(measured).flatten()

        # Align sizes: prefer d/q (2) if one of them is length 2,
        # otherwise use the minimum common length to avoid broadcasting errors.
        if ref.size != meas.size:
            if ref.size == 2 or meas.size == 2:
                size = 2
            else:
                size = min(ref.size, meas.size)
            ref = ref[:size]
            meas = meas[:size]

        error = ref - meas

        # lazy init / resize accumulator to match error shape
        if self.error_sum is None or np.asarray(self.error_sum).shape != error.shape:
            self.error_sum = np.zeros_like(error, dtype=float)

        # integrate
        self.error_sum += error * self.Ts

        # PI output
        u = self.Kp * error + self.Ki * self.error_sum

        # saturate
        u = np.clip(u, -self.umax, self.umax)
        return u