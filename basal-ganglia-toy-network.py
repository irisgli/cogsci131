import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

dt = 0.5  # ms
T = 5000  # ms
time = np.arange(0, T, dt)
n_steps = len(time)

rng = np.random.default_rng(7)

N_CTX = 120
N_D1 = 80
N_D2 = 80
N_GPe = 50
N_STN = 40
N_GPi = 40
N_TH = 60


def sigmoid(x, gain=1.0, x0=0.0):
    """Map input to firing rate."""
    return 1.0 / (1.0 + np.exp(-gain * (x - x0)))


def lowpass(x, fs_hz, cutoff_hz=80):
    """Low-pass filter a signal."""
    b, a = butter(2, cutoff_hz / (fs_hz / 2), btype="low")
    return filtfilt(b, a, x)


def zscore(x):
    """Standardize a signal."""
    return (x - np.mean(x)) / (np.std(x) + 1e-12)


DA_tone = 0.25  # 1.0 healthy, low values Parkinsonian

gD1 = 1.0 + 0.9 * DA_tone
gD2 = 1.4 - 0.9 * DA_tone

# Connectivity weights
w_ctx_d1 = +1.2
w_ctx_d2 = +1.2
w_ctx_stn = +0.8
w_d1_gpi = -1.3
w_d2_gpe = -1.2
w_stn_gpe = +0.9
w_gpe_stn = -1.0
w_gpe_gpi = -0.8
w_stn_gpi = +1.1
w_gpi_th = -1.5
w_th_ctx = +0.7

# Baseline drive
b_ctx = 0.3
b_d1 = 0.1
b_d2 = 0.1
b_stn = 0.2
b_gpe = 0.35
b_gpi = 0.35
b_th = 0.3

# Population activity
r_ctx = np.zeros(n_steps)
r_d1 = np.zeros(n_steps)
r_d2 = np.zeros(n_steps)
r_stn = np.zeros(n_steps)
r_gpe = np.zeros(n_steps)
r_gpi = np.zeros(n_steps)
r_th = np.zeros(n_steps)

r_ctx[0] = 0.35
r_d1[0] = 0.25
r_d2[0] = 0.30
r_stn[0] = 0.30
r_gpe[0] = 0.40
r_gpi[0] = 0.45
r_th[0] = 0.35

move_on, move_off = 1500, 3000

tau = {
    "ctx": 25.0,
    "d1": 30.0,
    "d2": 30.0,
    "stn": 20.0,
    "gpe": 20.0,
    "gpi": 20.0,
    "th": 25.0,
}

for k in range(n_steps - 1):
    t = time[k]

    # Increase cortical drive during movement
    u_move = 0.45 if (move_on <= t <= move_off) else 0.10
    noise = lambda s: rng.normal(0, s)

    I_ctx = b_ctx + u_move + w_th_ctx * r_th[k] + noise(0.03)
    I_d1 = b_d1 + gD1 * (w_ctx_d1 * r_ctx[k]) + noise(0.03)
    I_d2 = b_d2 + gD2 * (w_ctx_d2 * r_ctx[k]) + noise(0.03)
    I_stn = b_stn + w_ctx_stn * r_ctx[k] + w_gpe_stn * r_gpe[k] + noise(0.03)
    I_gpe = b_gpe + w_d2_gpe * r_d2[k] + w_stn_gpe * r_stn[k] + noise(0.03)
    I_gpi = b_gpi + w_d1_gpi * r_d1[k] + w_stn_gpi * r_stn[k] + w_gpe_gpi * r_gpe[k] + noise(0.03)
    I_th = b_th + w_gpi_th * r_gpi[k] + noise(0.03)

    f_ctx = sigmoid(I_ctx, gain=2.4, x0=0.4)
    f_d1 = sigmoid(I_d1, gain=2.5, x0=0.35)
    f_d2 = sigmoid(I_d2, gain=2.5, x0=0.35)
    f_stn = sigmoid(I_stn, gain=2.8, x0=0.35)
    f_gpe = sigmoid(I_gpe, gain=2.8, x0=0.35)
    f_gpi = sigmoid(I_gpi, gain=2.8, x0=0.35)
    f_th = sigmoid(I_th, gain=2.4, x0=0.35)

    r_ctx[k + 1] = r_ctx[k] + dt / tau["ctx"] * (-r_ctx[k] + f_ctx)
    r_d1[k + 1] = r_d1[k] + dt / tau["d1"] * (-r_d1[k] + f_d1)
    r_d2[k + 1] = r_d2[k] + dt / tau["d2"] * (-r_d2[k] + f_d2)
    r_stn[k + 1] = r_stn[k] + dt / tau["stn"] * (-r_stn[k] + f_stn)
    r_gpe[k + 1] = r_gpe[k] + dt / tau["gpe"] * (-r_gpe[k] + f_gpe)
    r_gpi[k + 1] = r_gpi[k] + dt / tau["gpi"] * (-r_gpi[k] + f_gpi)
    r_th[k + 1] = r_th[k] + dt / tau["th"] * (-r_th[k] + f_th)

# LFP-like proxy
lfp_proxy = 1.2 * r_stn + 0.9 * r_gpe + 0.7 * r_gpi - 0.4 * r_ctx

fs = 1000.0 / dt
lfp = lowpass(lfp_proxy, fs_hz=fs, cutoff_hz=100)
lfp = zscore(lfp)

movement_mask = (time >= move_on) & (time <= move_off)
rest_mask = ~movement_mask

movement_index = np.mean(r_th[movement_mask])
rest_index = np.mean(r_th[rest_mask])

print(
    f"DA_tone={DA_tone:.2f}, "
    f"thalamic movement index={movement_index:.3f}, "
    f"rest={rest_index:.3f}"
)

fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True)

ax[0].plot(time, r_ctx, label="Cortex", lw=1.2)
ax[0].plot(time, r_th, label="Thalamus", lw=1.2)
ax[0].axvspan(move_on, move_off, alpha=0.15, color="green", label="Movement cue")
ax[0].set_ylabel("Rate")
ax[0].legend(loc="upper right")

ax[1].plot(time, r_d1, label="Striatum D1 (direct)")
ax[1].plot(time, r_d2, label="Striatum D2 (indirect)")
ax[1].set_ylabel("Rate")
ax[1].legend(loc="upper right")

ax[2].plot(time, r_stn, label="STN")
ax[2].plot(time, r_gpe, label="GPe")
ax[2].plot(time, r_gpi, label="GPi")
ax[2].set_ylabel("Rate")
ax[2].legend(loc="upper right")

ax[3].plot(time, lfp, label="LFP proxy (BG)", color="black", lw=1.0)
ax[3].set_ylabel("z-LFP")
ax[3].set_xlabel("Time (ms)")
ax[3].legend(loc="upper right")

plt.suptitle("Basal Ganglia Toy Dynamics with Dopamine Modulation")
plt.tight_layout()
plt.show()