import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class ConjugateHeatTransfer2D:
    """
    2D Coupled Fluid-Solid Conjugate Heat Transfer (CHT) solver for a
    heated nozzle/blade wall cooled by laminar channel flow.

    Geometry (x in [0, Lx], y in [0, Ly]):
      - Coolant fluid channel: 0 <= y <= H_f
      - Solid blade/nozzle wall: H_f < y <= H_f + H_s = Ly
      - Outer wall (y = Ly): constant heat flux q_w'' (hot-gas side)
      - Bottom wall (y = 0): insulated symmetry (dT/dy = 0)
      - Fluid inlet (x = 0): T = T_in, parabolic Poiseuille u(y)
      - Outlet (x = Lx): zero axial gradient (dT/dx = 0)
      - Solid ends (x = 0, x = Lx): insulated (dT/dx = 0)

    Numerics:
      - Cell-centered finite volume grid
      - Harmonic-mean thermal conductivity at cell faces -> strict flux continuity
      - Fully implicit Backward Euler for diffusion + 1st-order upwind advection (unconditionally stable, no CFL limit)
      - Direct sparse steady-state solve via solve_steady_state() (scipy.sparse.linalg)
    """

    def __init__(
        self,
        Nx,
        Ny_f,
        Ny_s,
        Lx,
        H_f,
        H_s,
        k_f,
        k_s,
        rho_cp_f,
        rho_cp_s,
        u_mean,
        q_hot,
        T_in=0.0,
        dt=0.05,
    ):
        self.Nx = Nx
        self.Ny_f = Ny_f
        self.Ny_s = Ny_s
        self.Ny = Ny_f + Ny_s
        self.Lx = Lx
        self.H_f = H_f
        self.H_s = H_s
        self.Ly = H_f + H_s

        self.dx = Lx / Nx
        self.dy_f = H_f / Ny_f
        self.dy_s = H_s / Ny_s

        self.k_f = k_f
        self.k_s = k_s
        self.rho_cp_f = rho_cp_f
        self.rho_cp_s = rho_cp_s
        self.u_mean = u_mean
        self.q_hot = q_hot
        self.T_in = T_in
        self.dt = dt

        # Non-uniform y-spacing array (uniform in fluid, uniform in solid)
        dy_list = np.concatenate([
            np.full(Ny_f, self.dy_f),
            np.full(Ny_s, self.dy_s),
        ])
        self.dy = dy_list
        y_edges = np.concatenate([[0.0], np.cumsum(dy_list)])
        self.y = 0.5 * (y_edges[:-1] + y_edges[1:])
        self.x = (np.arange(Nx) + 0.5) * self.dx
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")

        # Material fields
        self.k = np.where(self.Y < H_f, k_f, k_s)
        self.rho_cp = np.where(self.Y < H_f, rho_cp_f, rho_cp_s)

        # Laminar Poiseuille velocity profile in fluid (0 <= y <= H_f)
        # Symmetry at y=0, no-slip at y=H_f: u(y) = 1.5 * u_mean * (1 - (y/H_f)^2)
        u_prof = np.where(
            self.y < H_f,
            1.5 * u_mean * (1.0 - (self.y / H_f) ** 2),
            0.0,
        )
        self.u = np.tile(u_prof[None, :], (Nx, 1))

        # Temperature field
        self.T = np.full((Nx, self.Ny), T_in, dtype=float)

        # Precompute diffusion matrix A (such that (rho_cp dT/dt) = A T + b_bc)
        self._build_diffusion_operators()

    def _idx(self, i, j):
        return i * self.Ny + j

    def _build_diffusion_operators(self):
        N = self.Nx * self.Ny
        rows, cols, vals = [], [], []
        b_bc = np.zeros(N, dtype=float)

        dx = self.dx
        dy = self.dy

        for i in range(self.Nx):
            for j in range(self.Ny):
                p = self._idx(i, j)
                diag = 0.0
                vol = dx * dy[j]
                is_fluid = j < self.Ny_f

                # --- West face (i - 1/2) ---
                if i > 0:
                    k_w = 2.0 * self.k[i - 1, j] * self.k[i, j] / (self.k[i - 1, j] + self.k[i, j])
                    g_w = k_w * dy[j] / dx
                    rows.append(p)
                    cols.append(self._idx(i - 1, j))
                    vals.append(g_w)
                    diag -= g_w
                elif is_fluid:
                    # Dirichlet T = T_in at fluid inlet (half-cell distance dx/2)
                    g_w = self.k[i, j] * dy[j] / (0.5 * dx)
                    diag -= g_w
                    b_bc[p] += g_w * self.T_in
                # Solid west face: adiabatic (zero flux)

                # --- East face (i + 1/2) ---
                if i < self.Nx - 1:
                    k_e = 2.0 * self.k[i, j] * self.k[i + 1, j] / (self.k[i, j] + self.k[i + 1, j])
                    g_e = k_e * dy[j] / dx
                    rows.append(p)
                    cols.append(self._idx(i + 1, j))
                    vals.append(g_e)
                    diag -= g_e
                # East boundary: zero axial gradient (adiabatic)

                # --- South face (j - 1/2) ---
                if j > 0:
                    dist_s = 0.5 * (dy[j - 1] + dy[j])
                    # Harmonic resistance across interface (handles non-uniform dy)
                    R_s = (0.5 * dy[j - 1]) / self.k[i, j - 1] + (0.5 * dy[j]) / self.k[i, j]
                    g_s = dx / R_s
                    rows.append(p)
                    cols.append(self._idx(i, j - 1))
                    vals.append(g_s)
                    diag -= g_s
                # South boundary (y=0): insulated symmetry

                # --- North face (j + 1/2) ---
                if j < self.Ny - 1:
                    R_n = (0.5 * dy[j]) / self.k[i, j] + (0.5 * dy[j + 1]) / self.k[i, j + 1]
                    g_n = dx / R_n
                    rows.append(p)
                    cols.append(self._idx(i, j + 1))
                    vals.append(g_n)
                    diag -= g_n
                else:
                    # Hot-gas wall (y = Ly): constant heat flux q_hot into solid
                    b_bc[p] += self.q_hot * dx

                rows.append(p)
                cols.append(p)
                vals.append(diag)

        A = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
        cap = np.repeat(self.rho_cp.reshape(-1), 1) * np.tile(dy, self.Nx) * dx
        inv_cap = sp.diags(1.0 / cap)

        # Operator D = (1 / (rho_cp V)) A
        self.D = (inv_cap @ A).tocsr()
        self.b_bc = b_bc / cap

        # Implicit 1st-order upwind advection operator (-u * dT/dx, units K/s)
        adv_rows, adv_cols, adv_vals = [], [], []
        b_adv = np.zeros(N, dtype=float)
        for i in range(self.Nx):
            for j in range(self.Ny_f):
                p = self._idx(i, j)
                c = self.u[i, j] / dx
                adv_rows.append(p)
                adv_cols.append(p)
                adv_vals.append(-c)
                if i > 0:
                    adv_rows.append(p)
                    adv_cols.append(self._idx(i - 1, j))
                    adv_vals.append(c)
                else:
                    b_adv[p] += c * self.T_in

        self.Adv = sp.csr_matrix((adv_vals, (adv_rows, adv_cols)), shape=(N, N))
        self.L_op = (self.D + self.Adv).tocsr()
        self.b_tot = self.b_bc + b_adv

        # Fully implicit Backward Euler LHS matrix: (I - dt * L_op)
        I = sp.eye(N, format="csr")
        self.LHS = (I - self.dt * self.L_op).tocsc()
        self.lu = spla.splu(self.LHS)

    def step(self):
        T_vec = self.T.reshape(-1)
        rhs = T_vec + self.dt * self.b_tot
        self.T = self.lu.solve(rhs).reshape((self.Nx, self.Ny))

    def solve_steady_state(self):
        """Directly solve the steady-state coupled CHT system (dT/dt = 0)."""
        T_ss = spla.spsolve((-self.L_op).tocsc(), self.b_tot)
        self.T = T_ss.reshape((self.Nx, self.Ny))
        return self.T

    def interface_flux_balance(self):
        """
        Compute heat flux from solid side vs. fluid side across y = H_f.
        Uses exact harmonic-mean interface temperature T_int so you can audit
        conservation at every x-station.
        """
        jf = self.Ny_f - 1
        js = self.Ny_f
        dyf = self.dy[jf]
        dys = self.dy[js]

        T_f = self.T[:, jf]
        T_s = self.T[:, js]

        # Interface temperature from flux continuity: k_s*(T_s - T_int)/(dys/2) = k_f*(T_int - T_f)/(dyf/2)
        alpha_s = self.k_s / (0.5 * dys)
        alpha_f = self.k_f / (0.5 * dyf)
        T_int = (alpha_s * T_s + alpha_f * T_f) / (alpha_s + alpha_f)

        q_solid = alpha_s * (T_s - T_int)
        q_fluid = alpha_f * (T_int - T_f)

        Q_solid = np.sum(q_solid) * self.dx
        Q_fluid = np.sum(q_fluid) * self.dx
        imbalance_pct = abs(Q_solid - Q_fluid) / max(abs(Q_solid), 1e-12) * 100.0
        return T_int, q_fluid, q_solid, imbalance_pct

    def nusselt_profile(self, x_start_frac=0.5):
        """
        Compute local Nusselt number Nu_Dh(x) based on hydraulic diameter Dh = 4*H_f
        for a symmetric half-channel with adiabatic centerline at y=0.
        """
        T_int, q_w, _, _ = self.interface_flux_balance()
        u_f = self.u[:, : self.Ny_f]
        T_f = self.T[:, : self.Ny_f]

        # Bulk mean temperature weighted by velocity u(y)
        T_bulk = np.sum(u_f * T_f * self.dy_f, axis=1) / np.sum(u_f * self.dy_f, axis=1)
        h_x = q_w / np.maximum(T_int - T_bulk, 1e-12)
        Dh = 4.0 * self.H_f
        Nu_x = h_x * Dh / self.k_f

        idx0 = int(x_start_frac * self.Nx)
        return float(np.mean(Nu_x[idx0:])), Nu_x, T_int, T_bulk