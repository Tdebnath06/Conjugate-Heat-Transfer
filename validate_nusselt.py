import numpy as np
import matplotlib.pyplot as plt
from cht_solver import ConjugateHeatTransfer2D


def run_nusselt_validation():
    Lx = 4.0
    H_f = 0.05
    H_s = 0.02
    Nx, Ny_f, Ny_s = 120, 24, 12

    k_f = 0.026
    rho_cp_f = 1005.0
    k_s = 16.0
    rho_cp_s = 3.8e6
    u_mean = 0.04
    q_hot = 200.0
    T_in = 300.0

    sim = ConjugateHeatTransfer2D(
        Nx=Nx,
        Ny_f=Ny_f,
        Ny_s=Ny_s,
        Lx=Lx,
        H_f=H_f,
        H_s=H_s,
        k_f=k_f,
        k_s=k_s,
        rho_cp_f=rho_cp_f,
        rho_cp_s=rho_cp_s,
        u_mean=u_mean,
        q_hot=q_hot,
        T_in=T_in,
    )

    sim.solve_steady_state()
    if not np.isfinite(sim.T).all():
        raise RuntimeError("CHT steady-state solve produced non-finite temperatures")

    _, _, _, imbalance_pct = sim.interface_flux_balance()
    Nu_fd, Nu_x, T_int, T_bulk = sim.nusselt_profile(x_start_frac=0.60)
    Nu_ref = 8.235
    nu_err_pct = abs(Nu_fd - Nu_ref) / Nu_ref * 100.0

    print(f"Interface Heat-Flux Imbalance : {imbalance_pct:.4e}%")
    print(f"Computed Fully-Dev Nu_Dh      : {Nu_fd:.3f}")
    print(f"Analytical Benchmark Nu_Dh    : {Nu_ref:.3f} (Error: {nu_err_pct:.2f}%)")
    print(f"Peak Wall Temperature         : {np.max(sim.T[:, -1]):.2f} K")

    fig, axs = plt.subplots(2, 1, figsize=(8.5, 6.5))

    cf = axs[0].contourf(sim.X, sim.Y, sim.T, levels=30, cmap="inferno")
    axs[0].axhline(H_f, color="cyan", ls="--", lw=1.5, label="Fluid-Solid Interface")
    axs[0].set_title(f"2D CHT Steady Temperature (Flux Imbalance: {imbalance_pct:.2e}%)")
    axs[0].set_ylabel("y (m)")
    axs[0].legend(loc="upper left")
    plt.colorbar(cf, ax=axs[0], label="Temperature (K)")

    axs[1].plot(sim.x, Nu_x, "b-", lw=2, label=r"Computed $Nu_{D_h}(x)$")
    axs[1].axhline(Nu_ref, color="r", ls="--", lw=1.8, label=f"Analytical ({Nu_ref})")
    axs[1].set_ylim(0, 20)
    axs[1].set_xlabel("Channel Axial Position x (m)")
    axs[1].set_ylabel(r"$Nu_{D_h}$")
    axs[1].set_title(f"Nusselt Number Development (FD Avg = {Nu_fd:.2f}, Err = {nu_err_pct:.2f}%)")
    axs[1].grid(True, alpha=0.4)
    axs[1].legend()

    plt.tight_layout()
    plt.savefig("cht_nusselt_validation.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    run_nusselt_validation()