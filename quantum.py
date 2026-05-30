import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import FancyArrowPatch
from scipy import constants

''' we choose to work in nuclear units where hbar_c = hbar*c 
, and energies are in MeV, lengths in fm, and time in fm/c 
to overcome the underflow issues associated with the small values.
This allows us to focus on the physics without numerical instability. '''
# =============================================================================
# 1. CONSTANTS (NUCLEAR UNITS: MeV, fm, fm/c)
# =============================================================================
hbar_c = 197.3             # hbar * c in MeV.fm
mu = 938.27 / 2.0          # Reduced mass of proton-proton system in MeV/c^2
k_e2 = 1.44                # Coulomb constant (e^2 / 4*pi*eps0) in MeV.fm
k_B = 8.617e-11            # Boltzmann constant in MeV/K

# =============================================================================
# 2. PHYSICAL PARAMETERS (SOLAR CORE)
# =============================================================================
T_solar = 15000000.0       # Solar core temperature in Kelvin
E0 = k_B * T_solar         # Average kinetic energy (~0.0013 MeV)

# Wave packet parameters
k0 = np.sqrt(2.0 * mu * E0) / hbar_c  # Initial central wave number (fm^-1)
sigma = 1000.0                         # Spatial width of the wave packet (fm)
x0 = -4000.0                           # Initial position (fm)

# =============================================================================
# 3. NUMERICAL GRID & TIME PARAMETERS
# =============================================================================
N = 2048                   # Number of spatial grid points (Power of 2 for FFT)
L = 20000.0                # Total length of the spatial domain (fm)
x = np.linspace(-L/2, L/2, N)
dx = x[1] - x[0]

# Momentum grid (frequencies for FFT)
k = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)

# Time parameters
dt = 1000.0                # Time step in fm/c
t_max = 2500000.0          # Total simulation time in fm/c
n_steps = int(t_max / dt)  # Total number of iterations
save_every = 20            # Save frame every 20 steps

# =============================================================================
# 4. INITIALISATION
# =============================================================================
def V(x):
    """Softened Coulomb potential for two protons (avoids singularity at x=0)."""
    a = 1.0
    return k_e2 / np.sqrt(x**2 + a**2)

V_x = V(x)

# Initial Gaussian wave packet
psi_x = np.exp(-0.5 * ((x - x0) / sigma)**2) * np.exp(1j * k0 * x)
psi_x /= np.sqrt(np.sum(np.abs(psi_x)**2) * dx)

# =============================================================================
# 5. SPLIT-STEP FOURIER OPERATORS
# =============================================================================
T_k = (hbar_c**2 * k**2) / (2.0 * mu)

half_V_phase = np.exp(-1j * V_x * dt / (2.0 * hbar_c))
T_phase      = np.exp(-1j * T_k * dt / hbar_c)

frames      = []
times       = []
norm_record = []

# =============================================================================
# 6. SPLIT-STEP FOURIER METHOD (MAIN TIME LOOP)
# =============================================================================
print("Starting quantum tunneling simulation...")
for step in range(n_steps):
    psi_x *= half_V_phase
    psi_k  = np.fft.fft(psi_x)
    psi_k *= T_phase
    psi_x  = np.fft.ifft(psi_k)
    psi_x *= half_V_phase

    if step % save_every == 0:
        prob = np.abs(psi_x)**2
        frames.append(prob.copy())
        times.append(step * dt)
        norm_record.append(np.sum(prob) * dx)

print("Simulation complete. Calculating tunneling probabilities...")

# --- Reflection & Transmission ---
R = np.sum(np.abs(psi_x[x < 0])**2) * dx
T = np.sum(np.abs(psi_x[x > 0])**2) * dx

print("==========================================")
print(f"Transmission Coefficient (T) : {T:.4e}")
print(f"Reflection Coefficient (R)   : {R:.4f}")
print(f"Total Probability (R + T)    : {R + T:.6f}")
print("==========================================")

# =============================================================================
# 7. ANIMATION (MATPLOTLIB)
# =============================================================================

# ---------- Derived display quantities ----------
V_plot    = V_x / V_x.max()          # Normalise potential for overlay (0–1)
prob_max  = max(f.max() for f in frames) * 1.15   # y-axis ceiling

# Barrier region mask (where V > E0, i.e., classically forbidden)
barrier_mask = V_x > E0

# Coulomb barrier height in MeV (at x ~ nuclear radius)
V_barrier_MeV = V_x.max()

# ---------- Figure layout ----------
fig = plt.figure(figsize=(13, 8), facecolor="#0d0d1a")
fig.patch.set_facecolor("#0d0d1a")

# Main axes: probability density
ax_main = fig.add_axes([0.07, 0.30, 0.88, 0.62])
ax_main.set_facecolor("#0d0d1a")

# Bottom axes: norm conservation diagnostic
ax_norm = fig.add_axes([0.07, 0.07, 0.88, 0.16])
ax_norm.set_facecolor("#0d0d1a")

# ---------- Colour palette ----------
C_psi   = "#00cfff"   # wave packet
C_pot   = "#ff6b35"   # Coulomb potential
C_ref   = "#ff4466"   # reflected component tint
C_trans = "#44ff88"   # transmitted component tint
C_norm  = "#ffe066"   # norm line
C_text  = "#e8e8f0"   # general text
C_grid  = "#2a2a44"   # grid lines

# ---- Static background elements ----
# Shaded classically-forbidden region
ax_main.fill_between(x, 0, prob_max,
                     where=barrier_mask,
                     color="#ff6b35", alpha=0.08,
                     label="Classically forbidden region")

# Coulomb potential profile (scaled to plot range)
ax_main.plot(x, V_plot * prob_max * 0.85,
             color=C_pot, lw=1.4, alpha=0.55,
             label=r"Coulomb potential $V(x)$ (scaled)")

# Vertical marker at x = 0 (barrier centre)
ax_main.axvline(0, color=C_pot, lw=0.8, ls="--", alpha=0.40)

# Energy level line
E_scaled = (E0 / V_x.max()) * prob_max * 0.85
ax_main.axhline(E_scaled, color="#aaaacc", lw=0.8, ls=":",
                alpha=0.55, label=rf"Kinetic energy $E_0 = k_BT_\odot$")

# ---- Axes styling ----
for ax in (ax_main, ax_norm):
    ax.tick_params(colors=C_text, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(C_grid)
    ax.yaxis.label.set_color(C_text)
    ax.xaxis.label.set_color(C_text)

ax_main.set_xlim(x[0], x[-1])
ax_main.set_ylim(0, prob_max)
ax_main.set_xlabel("Position  $x$  (fm)", color=C_text, fontsize=11)
ax_main.set_ylabel(r"Probability density  $|\Psi(x,t)|^2$  (fm$^{-1}$)",
                   color=C_text, fontsize=11)
ax_main.set_title(
    "Quantum Tunneling of a Proton through the Coulomb Barrier  —  Solar pp Fusion\n"
    r"Split-Step Fourier Method  |  Nuclear units: $\hbar c = 197.3\ \mathrm{MeV\cdot fm}$",
    color=C_text, fontsize=12, pad=10)
ax_main.grid(True, color=C_grid, lw=0.5, alpha=0.5)
ax_main.legend(loc="upper right", fontsize=8,
               framealpha=0.25, labelcolor=C_text,
               facecolor="#1a1a2e", edgecolor=C_grid)

# ---- Dynamic artists ----
# Main probability-density line
line_psi, = ax_main.plot([], [], color=C_psi, lw=2.0,
                          label=r"$|\Psi(x,t)|^2$", zorder=5)

# Filled area under reflected part (x < 0)
fill_ref  = ax_main.fill_between([], [], color=C_ref,   alpha=0.25)
fill_tran = ax_main.fill_between([], [], color=C_trans, alpha=0.25)

# Annotations
txt_time = ax_main.text(0.02, 0.95, "", transform=ax_main.transAxes,
                         color=C_text, fontsize=10, va="top",
                         bbox=dict(boxstyle="round,pad=0.3",
                                   facecolor="#1a1a2e", alpha=0.6,
                                   edgecolor=C_grid))
txt_T    = ax_main.text(0.50, 0.95, "", transform=ax_main.transAxes,
                         color=C_trans, fontsize=10, va="top", ha="center",
                         bbox=dict(boxstyle="round,pad=0.3",
                                   facecolor="#1a1a2e", alpha=0.6,
                                   edgecolor=C_grid))
txt_R    = ax_main.text(0.78, 0.95, "", transform=ax_main.transAxes,
                         color=C_ref, fontsize=10, va="top", ha="center",
                         bbox=dict(boxstyle="round,pad=0.3",
                                   facecolor="#1a1a2e", alpha=0.6,
                                   edgecolor=C_grid))

# Barrier label arrow
ax_main.annotate("Coulomb\nbarrier",
                 xy=(0, prob_max * 0.45),
                 xytext=(1500, prob_max * 0.62),
                 color=C_pot, fontsize=8, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_pot, lw=1.0),
                 bbox=dict(boxstyle="round,pad=0.2",
                           facecolor="#1a1a2e", alpha=0.5,
                           edgecolor=C_pot))

# ---- Norm diagnostic axes ----
n_saved = len(norm_record)
norm_times_arr = np.array(times[:n_saved]) * 1e-6   # convert fm/c → 10⁶ fm/c

ax_norm.set_xlim(norm_times_arr[0], norm_times_arr[-1])
ax_norm.set_ylim(0.990, 1.005)
ax_norm.set_xlabel(r"Time  ($\times 10^6\ \mathrm{fm}/c$)", color=C_text, fontsize=9)
ax_norm.set_ylabel(r"$\|\Psi\|^2$", color=C_text, fontsize=9)
ax_norm.set_title("Norm Conservation  (unitarity diagnostic)",
                  color=C_text, fontsize=9, pad=4)
ax_norm.axhline(1.0, color="#666688", lw=0.8, ls="--")
ax_norm.grid(True, color=C_grid, lw=0.4, alpha=0.5)

line_norm, = ax_norm.plot([], [], color=C_norm, lw=1.5)
norm_xdata, norm_ydata = [], []

# ---- Physical parameter info box ----
param_text = (
    rf"$T_\odot = {T_solar/1e6:.1f}\times10^6\ \mathrm{{K}}$" + "\n"
    rf"$E_0 = k_B T_\odot = {E0*1000:.3f}\ \mathrm{{keV}}$" + "\n"
    rf"$\mu = m_p/2 = {mu:.1f}\ \mathrm{{MeV}}/c^2$" + "\n"
    rf"$\sigma_x = {sigma:.0f}\ \mathrm{{fm}},\quad x_0 = {x0:.0f}\ \mathrm{{fm}}$" + "\n"
    rf"$V_\mathrm{{max}} = {V_barrier_MeV:.3f}\ \mathrm{{MeV}}\ (\approx 1100\,E_0)$"
)
ax_main.text(0.02, 0.72, param_text,
             transform=ax_main.transAxes,
             color="#aaaacc", fontsize=7.5, va="top", family="monospace",
             bbox=dict(boxstyle="round,pad=0.4",
                       facecolor="#0d0d1a", alpha=0.75,
                       edgecolor=C_grid))

# =============================================================================
# 8. ANIMATION FUNCTIONS
# =============================================================================

def _remove_fill(coll_list):
    """Helper – remove old PolyCollections from axes."""
    for c in coll_list:
        try:
            c.remove()
        except ValueError:
            pass

# Keep a mutable container so the closure can update it
state = {"fill_ref": [], "fill_tran": []}

def init():
    line_psi.set_data([], [])
    line_norm.set_data([], [])
    txt_time.set_text("")
    txt_T.set_text("")
    txt_R.set_text("")
    return (line_psi, line_norm, txt_time, txt_T, txt_R)


def update(i):
    prob = frames[i]
    t_now = times[i]

    # ---- Main probability density ----
    line_psi.set_data(x, prob)

    # ---- Coloured fills: reflected (x<0) vs transmitted (x>0) ----
    _remove_fill(state["fill_ref"])
    _remove_fill(state["fill_tran"])

    state["fill_ref"]  = [ax_main.fill_between(
        x[x < 0], prob[x < 0], color=C_ref,   alpha=0.30, zorder=3)]
    state["fill_tran"] = [ax_main.fill_between(
        x[x > 0], prob[x > 0], color=C_trans, alpha=0.30, zorder=3)]

    # ---- Instantaneous R and T ----
    T_inst = np.sum(prob[x > 0]) * dx
    R_inst = np.sum(prob[x < 0]) * dx

    # ---- Text annotations ----
    txt_time.set_text(rf"$t = {t_now*1e-6:.2f}\times10^6\ \mathrm{{fm}}/c$"
                      + f"\n(step {i * save_every} / {n_steps})")
    txt_T.set_text(rf"$T(t) = {T_inst:.4e}$")
    txt_R.set_text(rf"$R(t) = {R_inst:.4f}$")

    # ---- Norm diagnostic ----
    norm_xdata.append(t_now * 1e-6)
    norm_ydata.append(norm_record[i])
    line_norm.set_data(norm_xdata, norm_ydata)

    return (line_psi, line_norm, txt_time, txt_T, txt_R,
            *state["fill_ref"], *state["fill_tran"])


# =============================================================================
# 9. BUILD & SAVE ANIMATION
# =============================================================================
print(f"Building animation from {len(frames)} frames …")

ani = animation.FuncAnimation(
    fig,
    update,
    frames=len(frames),
    init_func=init,
    interval=40,          # 40 ms ≈ 25 fps
    blit=False            # blit=False needed because fill_between re-draws
)

# ---- Save as MP4 (requires ffmpeg) ----
writer_mp4 = animation.FFMpegWriter(fps=25, bitrate=1800,
                                     metadata={"title": "Quantum Tunneling — Solar pp Fusion"})
try:
    ani.save("quantum_tunneling.mp4", writer=writer_mp4, dpi=150)
    print("Animation saved → quantum_tunneling.mp4")
except Exception as e:
    print(f"MP4 save failed ({e}). Trying GIF fallback …")
    writer_gif = animation.PillowWriter(fps=20)
    ani.save("quantum_tunneling.gif", writer=writer_gif, dpi=100)
    print("Animation saved → quantum_tunneling.gif")

# =============================================================================
# 10. STATIC SUMMARY FIGURE (4 diagnostic panels)
# =============================================================================
fig2, axes = plt.subplots(2, 2, figsize=(14, 9), facecolor="#0d0d1a")
fig2.suptitle("Quantum Tunneling — Solar Proton–Proton Fusion\nSummary Diagnostics",
              color=C_text, fontsize=13, y=0.98)

for ax in axes.flat:
    ax.set_facecolor("#0d0d1a")
    ax.tick_params(colors=C_text)
    for sp in ax.spines.values():
        sp.set_edgecolor(C_grid)
    ax.grid(True, color=C_grid, lw=0.5, alpha=0.5)

# Panel A – Initial wave packet
ax_A = axes[0, 0]
ax_A.plot(x, frames[0], color=C_psi, lw=1.8)
ax_A.set_title("Initial wave packet  $|\Psi(x,0)|^2$",
               color=C_text, fontsize=10)
ax_A.set_xlabel("$x$ (fm)", color=C_text)
ax_A.set_ylabel(r"$|\Psi|^2$ (fm$^{-1}$)", color=C_text)
ax_A.set_xlim(-L/2, L/2)

# Panel B – Final wave packet (reflected + transmitted)
ax_B = axes[0, 1]
prob_final = frames[-1]
ax_B.fill_between(x[x < 0], prob_final[x < 0],
                  color=C_ref,   alpha=0.55, label=f"Reflected  R={R:.4f}")
ax_B.fill_between(x[x > 0], prob_final[x > 0],
                  color=C_trans, alpha=0.55, label=f"Transmitted  T={T:.4e}")
ax_B.plot(x, prob_final, color=C_psi, lw=1.2)
ax_B.set_title(r"Final state  $|\Psi(x,T_{\max})|^2$",
               color=C_text, fontsize=10)
ax_B.set_xlabel("$x$ (fm)", color=C_text)
ax_B.set_ylabel(r"$|\Psi|^2$ (fm$^{-1}$)", color=C_text)
ax_B.set_xlim(-L/2, L/2)
ax_B.legend(fontsize=8, framealpha=0.3, labelcolor=C_text,
            facecolor="#1a1a2e", edgecolor=C_grid)

# Panel C – Coulomb potential profile
ax_C = axes[1, 0]
ax_C.plot(x, V_x, color=C_pot, lw=1.8)
ax_C.axhline(E0, color="#aaaacc", lw=1.0, ls="--",
             label=rf"$E_0 = k_BT_\odot = {E0*1000:.3f}\ \mathrm{{keV}}$")
ax_C.fill_between(x, E0, V_x, where=(V_x > E0),
                  color=C_pot, alpha=0.15, label="Classically forbidden")
ax_C.set_yscale("log")
ax_C.set_xlim(-3000, 3000)
ax_C.set_ylim(1e-5, V_x.max() * 3)
ax_C.set_title("Coulomb potential profile  $V(x)$",
               color=C_text, fontsize=10)
ax_C.set_xlabel("$x$ (fm)", color=C_text)
ax_C.set_ylabel("$V(x)$  (MeV)", color=C_text)
ax_C.legend(fontsize=8, framealpha=0.3, labelcolor=C_text,
            facecolor="#1a1a2e", edgecolor=C_grid)

# Panel D – Norm conservation
ax_D = axes[1, 1]
ax_D.plot(norm_times_arr, norm_record, color=C_norm, lw=1.6)
ax_D.axhline(1.0, color="#666688", lw=0.8, ls="--", alpha=0.8)
ax_D.set_ylim(0.990, 1.005)
ax_D.set_xlabel(r"Time  ($\times10^6\ \mathrm{fm}/c$)", color=C_text)
ax_D.set_ylabel(r"$\|\Psi(t)\|^2$", color=C_text)
ax_D.set_title("Norm conservation  (SSFM unitarity check)",
               color=C_text, fontsize=10)
deviation = np.max(np.abs(np.array(norm_record) - 1.0))
ax_D.text(0.05, 0.12,
          rf"Max deviation: $\Delta\|\Psi\|^2 = {deviation:.2e}$",
          transform=ax_D.transAxes,
          color=C_norm, fontsize=9,
          bbox=dict(boxstyle="round,pad=0.3",
                    facecolor="#1a1a2e", alpha=0.6, edgecolor=C_grid))

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("quantum_tunneling_summary.png", dpi=150,
            facecolor=fig2.get_facecolor())
print("Summary figure saved → quantum_tunneling_summary.png")

plt.show()