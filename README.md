# 2D Coupled Fluid–Solid Conjugate Heat Transfer (CHT) Solver

A monolithic 2D Finite Volume Method (FVM) solver in Python (`numpy` / `scipy`) for coupled fluid–solid conjugate heat transfer in a heated wall cooled by internal laminar channel flow—modeled after internal cooling passages in turbine blades, rocket chambers, and high-heat-flux nozzles.

The solver enforces **exact discrete heat-flux continuity** across the fluid–solid interface via harmonic thermal resistance, supports both **unconditionally stable implicit time marching** and **direct sparse steady-state solves**, and includes automated verification against analytical diffusion and laminar Nusselt benchmarks.

---

## Physical Problem & Domain

The computational domain spans $`x \in [0, L_x]`$ and $`y \in [0, H_f + H_s]`$:

```text
         q''_hot (constant heat flux from hot gas)
    ───────────────────────────────────────────────────  y = H_f + H_s = Ly
    │                   Solid Wall                    │
    │               (k_s, rho_cp_s, u = 0)            │  Adiabatic ends
    ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─  y = H_f (Interface: T & q'' continuous)
  ──▶  T_in, u(y)     Coolant Channel                 ──▶ dT/dx = 0 (Outlet)
  ──▶  (Poiseuille)   (k_f, rho_cp_f)                 ──▶
    ═══════════════════════════════════════════════════  y = 0 (Insulated symmetry centerline)
  x = 0                                               x = Lx
```

### Governing Equations

**Coolant channel** ($`0 \le y \le H_f`$), with laminar Poiseuille velocity profile $`u(y) = \frac{3}{2} u_{\text{mean}} \left(1 - (y / H_f)^2\right)`$:

```math
(\rho c_p)_f \left(\frac{\partial T}{\partial t} + u(y)\frac{\partial T}{\partial x}\right) = \nabla \cdot (k_f \nabla T)
```

**Solid wall** ($`H_f < y \le H_f + H_s`$):

```math
(\rho c_p)_s \frac{\partial T}{\partial t} = \nabla \cdot (k_s \nabla T)
```

**Fluid–solid interface** ($`y = H_f`$):

```math
\left. T \right\vert_{y = H_f^-} = \left. T \right\vert_{y = H_f^+}, \qquad \left. k_f \frac{\partial T}{\partial y} \right\vert_{y = H_f^-} = \left. k_s \frac{\partial T}{\partial y} \right\vert_{y = H_f^+}
```

### Boundary Conditions

| Boundary | Region | Condition |
| :--- | :--- | :--- |
| Top hot-gas wall ($`y = L_y`$) | Solid | Constant heat flux $`q''_{\text{hot}}`$ |
| Bottom centerline ($`y = 0`$) | Fluid | Insulated symmetry ($`\partial T / \partial y = 0`$) |
| Inlet ($`x = 0`$) | Fluid | Fixed Dirichlet temperature $`T = T_{\text{in}}`$ |
| Outlet ($`x = L_x`$) | Fluid | Zero axial gradient ($`\partial T / \partial x = 0`$) |
| Solid axial ends ($`x = 0, L_x`$) | Solid | Insulated ($`\partial T / \partial x = 0`$) |

---

## Numerical Method

Implemented in [`cht_solver.py`](cht_solver.py) (`ConjugateHeatTransfer2D`):

**Composite Cell-Centered FVM Grid:** Uniform spacing $`\Delta x`$ in $`x`$, with independent vertical resolution $`\Delta y_f = H_f / N_{y,f}`$ in the fluid and $`\Delta y_s = H_s / N_{y,s}`$ in the solid.

**Harmonic Thermal Resistance at Cell Faces:** Every vertical face conductance uses exact series thermal resistance across the two adjacent half-cells, handling both non-uniform $`\Delta y`$ and large conductivity jumps ($`k_s / k_f \approx 615`$ for steel/air) while conserving heat flux to machine precision:

```math
R_{j+1/2} = \frac{\Delta y_j}{2 k_j} + \frac{\Delta y_{j+1}}{2 k_{j+1}}, \qquad g_{j+1/2} = \frac{\Delta x}{R_{j+1/2}}
```

**Monolithic Implicit Operator:** Diffusion ($`\mathbf{D}`$) and 1st-order upwind advection ($`\mathbf{A}_{\text{adv}}`$) are assembled into a single sparse linear operator $`\mathbf{L} = \mathbf{D} + \mathbf{A}_{\text{adv}}`$:

- **Transient (`step()`):** Fully implicit Backward Euler $`(\mathbf{I} - \Delta t \mathbf{L})\mathbf{T}^{n+1} = \mathbf{T}^n + \Delta t \mathbf{b}_{\text{tot}}`$, pre-factorized once via `scipy.sparse.linalg.splu`. Because advection is treated implicitly, there is **no explicit CFL restriction** and no Crank–Nicolson high-frequency ringing across the stiff fluid–solid interface.
- **Steady State (`solve_steady_state()`):** Direct sparse solve of $`-\mathbf{L}\mathbf{T} = \mathbf{b}_{\text{tot}}`$ via `scipy.sparse.linalg.spsolve`. For realistic metal/air properties, the solid-to-fluid volumetric heat-capacity ratio $`(\rho c_p)_s / (\rho c_p)_f \approx 3.8 \times 10^3`$ creates a thermal equilibration timescale of $`\mathcal{O}(10^5\ \text{s})`$ (tens of hours). Solving the steady linear system directly yields the exact equilibrium field in milliseconds without transient truncation error.

---

## Verification & Current Results

### 1. Spatial Diffusion Convergence (`validate_cht_convergence.py`)

Verifies 2nd-order spatial accuracy of the 2D Neumann finite-volume Laplacian + Crank–Nicolson time integrator against the analytical eigenmode solution $`T(x,y,t) = \cos(\pi x)\cos(\pi y)e^{-2\alpha\pi^2 t}`$ on $`[0, 1]^2`$ ($`\alpha = 0.05`$, $`t_{\text{final}} = 0.1`$, $`\Delta t = 0.002`$).

| Grid ($`N \times N`$) | Max Norm Error ($`\lVert T - T_{\text{exact}} \rVert_\infty`$) | Observed Order |
| :---: | :---: | :---: |
| 16 | `2.84177e-04` | — |
| 32 | `7.15996e-05` | `1.9888` |
| 64 | `1.79143e-05` | `1.9988` |
| 128 | `4.45907e-06` | `2.0063` |

![CHT Diffusion Solver Convergence](cht_convergence.png)

**Why it looks this way:** The cell-centered finite-volume Laplacian with ghost-cell Neumann boundaries is strictly $`\mathcal{O}(h^2)`$ in space and Crank–Nicolson is $`\mathcal{O}(\Delta t^2)`$ in time, so doubling $`N`$ reduces the infinity-norm error by a factor of $`4`$ (observed slope `1.99–2.01`, sitting directly on the $`N^{-2}`$ reference line).

---

### 2. Coupled CHT & Laminar Nusselt Validation (`validate_nusselt.py`)

Validates the full `ConjugateHeatTransfer2D` solver on an air-cooled metallic wall ($`L_x = 4.0\ \text{m}`$, $`H_f = 0.05\ \text{m}`$, $`H_s = 0.02\ \text{m}`$, $`120 \times (24 + 12)`$ grid, air $`k_f = 0.026\ \text{W}/(\text{m}\cdot\text{K})`$, $`(\rho c_p)_f = 1005\ \text{J}/(\text{m}^3\cdot\text{K})`$, steel/Inconel $`k_s = 16.0\ \text{W}/(\text{m}\cdot\text{K})`$, $`(\rho c_p)_s = 3.8 \times 10^6\ \text{J}/(\text{m}^3\cdot\text{K})`$, $`u_{\text{mean}} = 0.04\ \text{m/s}`$ with $`Re_{D_h} \approx 533`$, $`q''_{\text{hot}} = 200\ \text{W/m}^2`$, $`T_{\text{in}} = 300\ \text{K}`$).

| Metric | Value | Benchmark / Notes |
| :--- | :--- | :--- |
| Interface Heat-Flux Imbalance | **`3.05e-10%`** | Machine-precision discrete conservation |
| Fully-Developed $`Nu_{D_h}`$ ($`x \ge 0.6 L_x`$) | **`8.076`** | Analytical laminar constant heat flux ($`q''`$): **`8.235`** (**`1.93%` error**) |
| Peak Hot-Wall Temperature | **`843.40 K`** | Realistic air-cooled wall equilibrium |

![2D CHT Steady Temperature and Nusselt Validation](cht_nusselt_validation.png)

**Why the results look this way:**

- **Machine-precision flux balance (`3.05e-10%`):** Because fluid and solid cells are solved simultaneously in one monolithic sparse matrix using harmonic face conductances, the heat flux leaving the solid at $`y = H_f^+`$ equals the flux entering the fluid at $`y = H_f^-`$ identically at every axial $`x`$ station.
- **Thermal boundary layer vs. near-vertical solid isotherms:** Air conducts poorly compared to the metallic wall ($`k_s / k_f \approx 615`$), so temperature gradients are concentrated across the fluid thermal boundary layer growing from the $`300\ \text{K}`$ inlet, while the solid wall stays nearly isothermal across its thickness at any given $`x`$.
- **Graetz entrance decay and slight outlet dip:** At the inlet ($`x \to 0`$), the thermal boundary layer thickness approaches zero, producing a high local heat transfer coefficient ($`Nu_{D_h} \gg 8.235`$). Downstream ($`0.8 \le x \le 3.3\ \text{m}`$), the profile collapses directly onto the analytical parallel-plate constant-flux value $`Nu_{D_h} = 8.235`$. Near the adiabatic outlet ($`x \to 4.0\ \text{m}`$), axial conduction in the thick, high-conductivity ($`k_s`$) solid wall redistributes heat upstream and slightly shifts the interface toward a constant-temperature condition (whose analytical limit is $`Nu_{D_h} = 7.541`$), explaining the small downward bend at the far right and the `1.93%` conjugate offset.

---

### 3. Blade/Nozzle Cooling Velocity Sweep (`run_cooling_sweep.py`)

Sweeps mean laminar air velocity across $`u_{\text{mean}} \in \{0.02, 0.04, 0.06, 0.08\}\ \text{m/s}`$ ($`267 \le Re_{D_h} \le 1067`$, strictly laminar) on a $`140 \times (28 + 12)`$ grid with the same air/steel properties and $`q''_{\text{hot}} = 200\ \text{W/m}^2`$.

| $`u_{\text{mean}}`$ (m/s) | Approx. $`Re_{D_h}`$ | Peak $`T_{\text{wall}}`$ (K) | Max $`\Delta T`$ Rise ($`T - T_{\text{in}}`$, K) |
| :---: | :---: | :---: | :---: |
| 0.02 | 267 | `1204.02` | `904.02` |
| 0.04 | 533 | `843.14` | `543.14` |
| 0.06 | 800 | `724.33` | `424.33` |
| 0.08 | 1067 | `664.78` | `364.78` |

- **Peak Wall Temperature Drop** ($`0.02 \to 0.08\ \text{m/s}`$): **`44.8%`**
- **Peak Temperature-Rise Drop** ($`T_{\text{wall}} - T_{\text{in}}`$): **`59.6%`**

![Blade/Nozzle Wall Cooling Sensitivity](cht_cooling_sweep.png)

**Why the curve has diminishing returns (concave-up):** By global energy balance, the peak wall temperature at the outlet decomposes into three thermal resistances in series:

```math
T_{\text{wall,peak}} - T_{\text{in}} \approx \underbrace{\frac{q''_{\text{hot}} L_x}{(\rho c_p)_f u_{\text{mean}} H_f}}_{\Delta T_{\text{bulk}} \propto 1 / u_{\text{mean}}} + \underbrace{\frac{q''_{\text{hot}} D_h}{Nu_{D_h} k_f}}_{\Delta T_{\text{conv}} \approx \text{const.}} + \underbrace{\frac{q''_{\text{hot}} H_s}{k_s}}_{\Delta T_{\text{solid}}}
```

Increasing coolant speed directly reduces the bulk fluid heat-up term ($`\propto 1 / u_{\text{mean}}`$), producing a large drop between $`0.02`$ and $`0.04\ \text{m/s}`$. However, in fully-developed laminar flow $`Nu_{D_h} \approx 8.235`$ is independent of velocity, so the convective film drop $`\Delta T_{\text{conv}}`$ stays nearly constant ($`\approx 187\ \text{K}`$ here) and acts as a physical asymptote at higher laminar speeds.

---

## Repository Structure

| File | Description |
| :--- | :--- |
| [`cht_solver.py`](cht_solver.py) | `ConjugateHeatTransfer2D` FVM solver class (implicit Backward Euler `step()`, direct `solve_steady_state()`, `interface_flux_balance()`, `nusselt_profile()`) |
| [`validate_cht_convergence.py`](validate_cht_convergence.py) | Grid-refinement study verifying 2nd-order spatial diffusion convergence (`cht_convergence.png`) |
| [`validate_nusselt.py`](validate_nusselt.py) | Steady-state 2D CHT benchmark against analytical laminar $`Nu_{D_h} = 8.235`$ and interface flux audit (`cht_nusselt_validation.png`) |
| [`run_cooling_sweep.py`](run_cooling_sweep.py) | Parametric coolant-velocity sweep quantifying peak hot-wall temperature reduction (`cht_cooling_sweep.png`) |

---

## Quick Start

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy matplotlib
```

### 2. Run Verification & Sweep Scripts
Run interactively (opens each plot window):
```bash
python validate_cht_convergence.py
python validate_nusselt.py
python run_cooling_sweep.py
```

Or regenerate all three figures headlessly without blocking on GUI windows:
```bash
MPLBACKEND=Agg python validate_cht_convergence.py && \
MPLBACKEND=Agg python validate_nusselt.py && \
MPLBACKEND=Agg python run_cooling_sweep.py
```

### 3. Using the Solver Directly
```python
from cht_solver import ConjugateHeatTransfer2D

sim = ConjugateHeatTransfer2D(
    Nx=120, Ny_f=24, Ny_s=12,
    Lx=4.0, H_f=0.05, H_s=0.02,
    k_f=0.026, k_s=16.0,
    rho_cp_f=1005.0, rho_cp_s=3.8e6,
    u_mean=0.04, q_hot=200.0, T_in=300.0,
    dt=0.5,
)

# Direct steady-state equilibrium solve:
sim.solve_steady_state()

# Or unconditionally stable implicit transient marching:
# for _ in range(100):
#     sim.step()

T_int, q_fluid, q_solid, imbalance_pct = sim.interface_flux_balance()
Nu_fd, Nu_x, _, T_bulk = sim.nusselt_profile(x_start_frac=0.60)
```

---

## Modeling Assumptions & Possible Extensions

- **Current Scope:** Hydrodynamically fully-developed laminar Poiseuille flow ($`Re_{D_h} < 2300`$), constant thermophysical properties, uniform outer heat flux, and 1st-order upwind advection.
- **Potential Extensions:**
  - Higher-order advection schemes (2nd-order upwind / QUICK / TVD) to reduce axial numerical diffusion at high Peclet numbers.
  - Spatially varying hot-gas heat flux $`q''_{\text{hot}}(x)`$ or convective Robin boundary condition $`h_{\text{hot}}(T_{\infty} - T_w)`$ on the outer wall.
  - Temperature-dependent fluid/solid properties via Picard/Newton outer iterations.
  - Turbulent eddy diffusivity modeling for high-Reynolds-number ($`Re`$) internal cooling channels.
