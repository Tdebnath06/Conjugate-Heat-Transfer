import numpy as np
import matplotlib.pyplot as plt
from cht_solver import ConjugateHeatTransfer2D


def run_cooling_sweep():
    u_values = [0.20, 0.30, 0.40, 0.50]
    T_peaks = []
    dT_rises = []

    print(f"{'u_mean (m/s)':<14} | {'Peak T_wall (K)':<16} | {'Max dT Rise (K)'}")
    print("-" * 52)

    for u_m in u_values:
        sim = ConjugateHeatTransfer2D(
            Nx=100,
            Ny_f=20,
            Ny_s=10,
            Lx=4.0,
            H_f=0.05,
            H_s=0.02,
            k_f=0.05,
            k_s=2.0,
            rho_cp_f=1.0,
            rho_cp_s=1.0,
            u_mean=u_m,
            q_hot=500.0,
            T_in=300.0,
            dt=0.2,
        )
        for _ in range(350):
            sim.step()

        T_peak = float(np.max(sim.T[:, -1]))
        dT_rise = T_peak - 300.0
        T_peaks.append(T_peak)
        dT_rises.append(dT_rise)
        print(f"{u_m:<14.2f} | {T_peak:<16.2f} | {dT_rise:.2f}")

    drop_abs_pct = (T_peaks[0] - T_peaks[-1]) / T_peaks[0] * 100.0
    drop_rise_pct = (dT_rises[0] - dT_rises[-1]) / dT_rises[0] * 100.0
    print("-" * 52)
    print(f"Peak Wall Temperature Drop (K): {drop_abs_pct:.1f}%")
    print(f"Peak Temperature-Rise Drop (T - T_in): {drop_rise_pct:.1f}%")

    plt.figure(figsize=(6.5, 4.5))
    plt.plot(u_values, T_peaks, "ro-", lw=2, ms=7)
    plt.xlabel("Mean Coolant Velocity (m/s)")
    plt.ylabel("Peak Hot-Wall Temperature (K)")
    plt.title("Blade/Nozzle Wall Cooling Sensitivity")
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig("cht_cooling_sweep.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    run_cooling_sweep()