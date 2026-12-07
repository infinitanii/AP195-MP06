"""MP06: Nagel-Schreckenberg traffic model (Physics 195). Run: python ns_traffic.py"""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

EMPTY = -1
VMAX = 5
plt.rcParams.update({"figure.dpi": 110, "font.size": 11})

def init_road(L, rho, vmax, rng):
    n_cars = int(round(rho * L))
    road = np.full(L, EMPTY, dtype=np.int64)
    cells = rng.choice(L, size=n_cars, replace=False)          # distinct positions
    road[cells] = rng.integers(0, vmax + 1, size=n_cars)       # initial speeds
    return road


def step_nasch(road, vmax, p_brake, rng):
    L = road.size
    next_road = np.full(L, EMPTY, dtype=np.int64)
    total_speed, count = 0, 0
    for i in range(L):
        if road[i] == EMPTY:
            continue
        v = road[i]
        count += 1
        d, step = 0, 1                                  # gap to the car ahead
        while road[(i + step) % L] == EMPTY and step <= L:
            d += 1
            step += 1
        v = min(v + 1, vmax)                            # rule 1: accelerate
        v = min(v, d)                                   # rule 2: brake
        if v > 0 and rng.random() < p_brake:            # rule 3: random slowdown
            v -= 1
        next_road[(i + v) % L] = v                      # rule 4: move
        total_speed += v
    road[:] = next_road
    return total_speed / count if count > 0 else 0.0


def simulate(L, rho, vmax, p_brake, t_burn, t_measure, rng, step=step_nasch, record=True):
    road = init_road(L, rho, vmax, rng)
    for _ in range(t_burn):
        step(road, vmax, p_brake, rng)
    history = np.empty((t_measure, L), dtype=np.int64) if record else None
    flux_sum = 0.0
    rho_real = np.count_nonzero(road != EMPTY) / L
    for t in range(t_measure):
        mean_v = step(road, vmax, p_brake, rng)
        flux_sum += rho_real * mean_v
        if record:
            history[t] = road
    return flux_sum / t_measure, history

def step_fast(road, vmax, p_brake, rng):
    L = road.size
    pos = np.flatnonzero(road != EMPTY)                 # cars in order of position
    if pos.size == 0:
        return 0.0
    gap = (np.roll(pos, -1) - pos - 1) % L              # empty cells to the next car
    if pos.size == 1:
        gap[:] = L - 1
    v = np.minimum(road[pos] + 1, vmax)                 # rule 1
    v = np.minimum(v, gap)                              # rule 2
    moving = np.flatnonzero(v > 0)
    r = rng.random(moving.size)                         # rule 3
    v[moving[r < p_brake]] -= 1
    road[:] = EMPTY                                     # rule 4
    road[(pos + v) % L] = v
    return v.mean()


# both versions from the same seed should give identical roads at every step
for p in (0.0, 0.3, 0.5):
    rng_a, rng_b = np.random.default_rng(11), np.random.default_rng(11)
    J_a, H_a = simulate(200, 0.35, VMAX, p, 50, 300, rng_a, step_nasch)
    J_b, H_b = simulate(200, 0.35, VMAX, p, 50, 300, rng_b, step_fast)
    print(f"p = {p}: identical space-time histories: {np.array_equal(H_a, H_b)},  J = {J_a:.4f} vs {J_b:.4f}")

# space-time diagrams at rho = 0.35, using the literal pseudocode version
L_st, T_st = 300, 300
cmap = ListedColormap(["white"] + [plt.cm.plasma(x) for x in np.linspace(0.0, 0.85, VMAX + 1)])
fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2), sharey=True)
st = {}
for ax, p in zip(axes, (0.3, 0.0)):
    rng = np.random.default_rng(2024)
    Jst, H = simulate(L_st, 0.35, VMAX, p, 1000, T_st, rng, step_nasch)
    st[p] = (Jst, H)
    im = ax.imshow(H + 1, cmap=cmap, vmin=-0.5, vmax=VMAX + 1.5, aspect="auto", interpolation="nearest")
    ax.set_title(f"$p$ = {p},  $J$ = {Jst:.3f}")
    ax.set_xlabel("position (cell)")
axes[0].set_ylabel("time step (after 1000 burn-in steps)")
cb = fig.colorbar(im, ax=axes, ticks=np.arange(VMAX + 2), fraction=0.03)
cb.ax.set_yticklabels(["empty"] + [f"v = {k}" for k in range(VMAX + 1)])
fig.suptitle(r"KR1: space-time diagram, $\rho=0.35$, $L=300$, $v_{max}=5$")
fig.savefig("figures/fig_kr1_spacetime.png", dpi=200, bbox_inches="tight"); plt.close(fig)

for p in (0.3, 0.0):
    Jst, H = st[p]
    cars = np.count_nonzero(H != EMPTY, axis=1)
    print(f"p = {p}: J = {Jst:.4f}, cars in every row: {cars.min()}-{cars.max()}, "
          f"fraction of stopped cars = {np.mean(H[H != EMPTY] == 0):.3f}")

# jam speed: the shift that best lines up the stopped cars at t with those at t + tau
def jam_velocity(H, tau=10):
    stopped = (H == 0).astype(float)
    L = H.shape[1]; shifts = np.arange(-L // 2, L // 2)
    score = [np.sum(stopped[:-tau] * np.roll(stopped[tau:], -s, axis=1)) for s in shifts]
    return shifts[int(np.argmax(score))] / tau

for p in (0.3, 0.0):
    print(f"p = {p}: jams move at about {jam_velocity(st[p][1]):+.2f} cells per step")

L, T_BURN, T_MEAS, N_SEEDS = 1000, 2000, 2000, 4
rhos = np.round(np.arange(0.02, 0.981, 0.01), 2)
J_runs = {}
for p in (0.0, 0.3):
    runs = np.empty((N_SEEDS, rhos.size))
    for s in range(N_SEEDS):
        for k, rho in enumerate(rhos):
            rng = np.random.default_rng([s, k, int(p * 10)])
            runs[s, k], _ = simulate(L, rho, VMAX, p, T_BURN, T_MEAS, rng, step_fast, record=False)
    J_runs[p] = runs
J_mean = {p: J_runs[p].mean(axis=0) for p in J_runs}
J_std = {p: J_runs[p].std(axis=0, ddof=1) for p in J_runs}

J_exact = np.minimum(rhos * VMAX, 1 - rhos)
dev = np.abs(J_mean[0.0] - J_exact)
print(f"p = 0: largest |J - min(5 rho, 1 - rho)| = {dev.max():.4f} at rho = {rhos[np.argmax(dev)]}")
print(f"p = 0: max flow J = {J_mean[0.0].max():.4f} at rho = {rhos[np.argmax(J_mean[0.0])]}   (exact 5/6 = {5/6:.4f} at 1/6 = {1/6:.3f})")
k3 = np.argmax(J_mean[0.3])
print(f"p = 0.3: max flow J = {J_mean[0.3][k3]:.4f} +- {J_std[0.3][k3]:.4f} at rho = {rhos[k3]}")
for rho in (0.02, 0.04):
    k = np.argmin(np.abs(rhos - rho))
    print(f"p = 0.3, rho = {rho}: J = {J_mean[0.3][k]:.4f}, free-flow estimate rho(vmax - p) = {rho*(VMAX-0.3):.4f}")
for rho in (0.35, 0.5, 0.8):
    k = np.argmin(np.abs(rhos - rho))
    print(f"rho = {rho}: J(p=0) = {J_mean[0.0][k]:.4f}, J(p=0.3) = {J_mean[0.3][k]:.4f}")

fig, ax = plt.subplots(figsize=(7.4, 4.6))
ax.plot(rhos, J_exact, "-", color="0.65", lw=3, label=r"exact for $p=0$: $\min(5\rho,\,1-\rho)$")
ax.errorbar(rhos, J_mean[0.0], yerr=J_std[0.0], fmt="o", ms=3.5, color="#2171b5", label=r"simulation, $p=0$")
ax.errorbar(rhos, J_mean[0.3], yerr=J_std[0.3], fmt="s", ms=3.5, color="#cb181d", label=r"simulation, $p=0.3$")
ax.axvline(1 / 6, color="#2171b5", ls=":", lw=1)
ax.axvline(rhos[k3], color="#cb181d", ls=":", lw=1)
ax.set_xlabel(r"density $\rho$"); ax.set_ylabel(r"flux $J=\rho\langle v\rangle$")
ax.set_title(r"KR2: fundamental diagram, $L=1000$, $v_{max}=5$"); ax.legend()
fig.tight_layout(); fig.savefig("figures/fig_kr2_fundamental.png", dpi=200); plt.close(fig)

def measure_congestion(L, rho, p, t_burn, t_meas, rng):
    road = init_road(L, rho, VMAX, rng)
    for _ in range(t_burn):
        step_fast(road, VMAX, p, rng)
    n_stop, sizes = [], []
    for _ in range(t_meas):
        step_fast(road, VMAX, p, rng)
        stopped = road == 0
        n_stop.append(stopped.sum() / np.count_nonzero(road != EMPTY))
        if stopped.any() and not stopped.all():
            s = np.roll(stopped, -np.argmin(stopped))              # start at a non-stopped cell
            edges = np.diff(np.concatenate(([0], s.astype(int), [0])))
            sizes.extend(np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1))
    return np.mean(n_stop), np.array(sizes)

rho_fine = np.round(np.arange(0.02, 0.301, 0.01), 2)
nstop = {p: np.array([measure_congestion(5000, r, p, 2000, 1000, np.random.default_rng([7, i, int(p * 10)]))[0]
                      for i, r in enumerate(rho_fine)]) for p in (0.0, 0.3)}
for r, a, b in zip(rho_fine, nstop[0.0], nstop[0.3]):
    if r in (0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.17, 0.18, 0.20, 0.25, 0.30):
        print(f"rho = {r:.2f}:  n_stop(p=0) = {a:.4f}   n_stop(p=0.3) = {b:.4f}")

rho_cl = (0.10, 0.11, 0.12, 0.14, 0.20)
clusters = {}
for i, r in enumerate(rho_cl):
    _, sizes = measure_congestion(5000, r, 0.3, 2000, 2000, np.random.default_rng([9, i]))
    clusters[r] = sizes
    print(f"rho = {r:.2f}: clusters counted = {sizes.size:7d}, mean size = {sizes.mean():5.2f}, "
          f"largest = {sizes.max():4d}, P(s >= 10) = {np.mean(sizes >= 10):.4f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
ax = axes[0]
ax.plot(rho_fine, nstop[0.0], "o-", ms=3.5, color="#2171b5", label=r"$p=0$")
ax.plot(rho_fine, nstop[0.3], "s-", ms=3.5, color="#cb181d", label=r"$p=0.3$")
ax.axvline(1 / 6, color="#2171b5", ls=":", lw=1); ax.axvline(rhos[k3], color="#cb181d", ls=":", lw=1)
ax.set_xlabel(r"density $\rho$"); ax.set_ylabel(r"fraction of stopped cars $n_{stop}$")
ax.set_title(r"$n_{stop}$ near the critical density"); ax.legend()
ax = axes[1]
for r, c in zip(rho_cl, plt.cm.viridis(np.linspace(0, 0.9, len(rho_cl)))):
    s = clusters[r]; counts = np.bincount(s)[1:]
    ks = np.arange(1, counts.size + 1); m = counts > 0
    ax.semilogy(ks[m], counts[m] / counts.sum(), "o-", ms=3, lw=1, color=c, label=fr"$\rho={r}$")
ax.set_xlim(0, 20); ax.set_xlabel("jam cluster size $s$ (stopped cars)"); ax.set_ylabel("$P(s)$")
ax.set_title(r"jam cluster size distribution, $p=0.3$"); ax.legend()
fig.tight_layout(); fig.savefig("figures/fig_kr3adv_congestion.png", dpi=200); plt.close(fig)

def gaps_ahead_behind(occ_other, x):
    # empty cells ahead of and behind position x in the other lane
    L = occ_other.size
    cars = np.flatnonzero(occ_other)
    if cars.size == 0:
        return np.full(x.size, L - 1), np.full(x.size, L - 1)
    j = np.searchsorted(cars, x, side="right")
    ahead = (cars[j % cars.size] - x - 1) % L
    behind = (x - cars[(j - 1) % cars.size] - 1) % L
    return ahead, behind


def lane_change(lanes, vmax, p_change, rng):
    L = lanes[0].size
    movers = []
    for a in (0, 1):
        road, other = lanes[a], lanes[1 - a]
        pos = np.flatnonzero(road != EMPTY)
        if pos.size == 0:
            movers.append(pos); continue
        v = road[pos]
        gap = (np.roll(pos, -1) - pos - 1) % L
        if pos.size == 1:
            gap[:] = L - 1
        ahead_o, behind_o = gaps_ahead_behind(other != EMPTY, pos)
        l = v + 1
        ok = ((gap < l) & (ahead_o > l) & (other[pos] == EMPTY) & (behind_o > vmax)
              & (rng.random(pos.size) < p_change))
        movers.append(pos[ok])
    new = [lanes[0].copy(), lanes[1].copy()]
    for a in (0, 1):                                 # all changes use the old configuration
        x = movers[a]
        new[1 - a][x] = lanes[a][x]
        new[a][x] = EMPTY
    lanes[0][:], lanes[1][:] = new[0], new[1]
    return movers[0].size + movers[1].size


def simulate_two_lane(L, rho, vmax, p_brake, t_burn, t_meas, rng, p_change=1.0):
    lanes = [init_road(L, rho, vmax, rng), init_road(L, rho, vmax, rng)]
    n_cars = sum(np.count_nonzero(r != EMPTY) for r in lanes)
    flux, changes, lane_share = 0.0, 0, 0.0
    for t in range(t_burn + t_meas):
        c = lane_change(lanes, vmax, p_change, rng)
        moved = sum(step_fast(r, vmax, p_brake, rng) * np.count_nonzero(r != EMPTY) for r in lanes)
        assert sum(np.count_nonzero(r != EMPTY) for r in lanes) == n_cars
        if t >= t_burn:
            flux += moved / (2 * L)                  # flux per lane
            changes += c
            lane_share += np.count_nonzero(lanes[0] != EMPTY) / n_cars
    return flux / t_meas, changes / (t_meas * n_cars), lane_share / t_meas

rho2 = np.round(np.concatenate((np.arange(0.02, 0.2, 0.01), np.arange(0.2, 0.981, 0.04))), 2)
two = np.array([[simulate_two_lane(1000, r, VMAX, 0.3, 2000, 2000, np.random.default_rng([s, i, 5]))
                 for i, r in enumerate(rho2)] for s in range(3)])            # seeds x rho x (J, rate, share)
J2, J2_std = two[:, :, 0].mean(0), two[:, :, 0].std(0, ddof=1)
rate2 = two[:, :, 1].mean(0); share2 = two[:, :, 2].mean(0)
J1 = np.interp(rho2, rhos, J_mean[0.3])

k2 = np.argmax(J2)
print(f"single lane (p=0.3): max J per lane = {J_mean[0.3][k3]:.4f} at rho = {rhos[k3]}")
print(f"two lanes   (p=0.3): max J per lane = {J2[k2]:.4f} +- {J2_std[k2]:.4f} at rho = {rho2[k2]}")
print(f"increase in max flow per lane: {(J2[k2]/J_mean[0.3][k3]-1)*100:.1f} %")
for r in (0.05, 0.08, 0.10, 0.15, 0.30, 0.50, 0.70):
    i = np.argmin(np.abs(rho2 - r))
    print(f"rho = {rho2[i]:.2f}: J two-lane = {J2[i]:.4f}, J single = {J1[i]:.4f}, ratio = {J2[i]/J1[i]:.3f}, "
          f"lane changes per car per step = {rate2[i]:.4f}, share in lane 1 = {share2[i]:.3f}")
print(f"highest lane-change rate = {rate2.max():.4f} at rho = {rho2[np.argmax(rate2)]}")
print(f"lane-change rate below 1e-4 from rho = {rho2[np.flatnonzero(rate2 < 1e-4)[0]]}")
print(f"lane 1 share stays between {share2.min():.3f} and {share2.max():.3f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
ax = axes[0]
ax.plot(rhos, J_mean[0.3], "-", color="#cb181d", lw=2, label="single lane (baseline)")
ax.errorbar(rho2, J2, yerr=J2_std, fmt="o", ms=3.5, color="#238b45", label="two lanes, flux per lane")
ax.set_xlabel(r"density per lane $\rho$"); ax.set_ylabel(r"flux per lane $J$")
ax.set_title(r"two-lane vs single-lane, $p=0.3$"); ax.legend()
ax = axes[1]
ax.plot(rho2, rate2, "o-", ms=3.5, color="#6a51a3")
ax.set_xlabel(r"density per lane $\rho$"); ax.set_ylabel("lane changes per car per step")
ax.set_title("lane-change rate")
fig.tight_layout(); fig.savefig("figures/fig_kr4_twolane.png", dpi=200); plt.close(fig)
