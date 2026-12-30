import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def run_diffusion_convergence():
    L = 1.0
    alpha = 0.05
    T_final = 0.1
    N_list = [16, 32, 64, 128]
    errors = []

    print(f"{'N':<6} | {'Max Error':<14} | {'Observed Order'}")
    print("-" * 40)

    for N in N_list:
        h = L / N
        dt = 0.002
        n_steps = int(round(T_final / dt))
        x = (np.arange(N) + 0.5) * h
        X, Y = np.meshgrid(x, x, indexing="ij")

        # 1D Neumann 2nd-order Laplacian
        e = np.ones(N)
        D1 = sp.diags([e, -2 * e, e], [-1, 0, 1], shape=(N, N)).tolil()
        D1[0, 0] = -1.0
        D1[-1, -1] = -1.0
        D1 = (D1 / h**2).tocsr()

        I1 = sp.eye(N, format="csr")
        D2 = alpha * (sp.kron(D1, I1) + sp.kron(I1, D1)).tocsr()
        I2 = sp.eye(N * N, format="csr")

        lhs = spla.splu((I2 - 0.5 * dt * D2).tocsc())
        rhs_mat = (I2 + 0.5 * dt * D2).tocsr()

        T = (np.cos(np.pi * X) * np.cos(np.pi * Y)).reshape(-1)
        for _ in range(n_steps):
            T = lhs.solve(rhs_mat @ T)

        T_exact = (np.cos(np.pi * X) * np.cos(np.pi * Y) * np.exp(-2.0 * alpha * np.pi**2 * T_final)).reshape(-1)
        err = float(np.max(np.abs(T - T_exact)))
        errors.append(err)

        if len(errors) == 1:
            print(f"{N:<6} | {err:<14.5e} | -")
        else:
            order = np.log(errors[-2] / errors[-1]) / np.log(2.0)
            print(f"{N:<6} | {err:<14.5e} | {order:.4f}")

    plt.figure(figsize=(6.5, 4.8))
    plt.loglog(N_list, errors, "bo-", lw=2, ms=7, label="CN Diffusion Error")
    ref = [errors[0] * (N_list[0] / n) ** 2 for n in N_list]
    plt.loglog(N_list, ref, "r--", lw=2, label="2nd-Order Slope ($N^{-2}$)")
    plt.xticks(N_list, [str(n) for n in N_list])
    plt.minorticks_off()
    plt.xlabel("Grid Resolution ($N$)")
    plt.ylabel(r"Max Norm Error ($\|T - T_{\mathrm{exact}}\|_\infty$)")
    plt.title("CHT Diffusion Solver Convergence")
    plt.grid(True, which="major", ls="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("cht_convergence.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    run_diffusion_convergence()