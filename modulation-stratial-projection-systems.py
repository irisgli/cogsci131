# Modulation of striatal projection systems by dopamine (toy rate model)

import numpy as np
import matplotlib.pyplot as plt

dt = 0.5
T = 2500
time = np.arange(0, T, dt)
rng_global = np.random.default_rng(1)

def sigmoid(x, gain=3.0, x0=0.0):
    return 1.0 / (1.0 + np.exp(-gain * (x - x0)))

def exp_euler_step(x, target, tau):
    return x + (dt / tau) * (-x + target)

def simulate(DA_tone, seed=0):
    rng = np.random.default_rng(seed)

    gD1 = 1.0 + 1.8 * DA_tone
    gD2 = 1.0 + 2.2 * (1.0 - DA_tone)

    b_ctx = 0.15
    b_gpi = 0.20
    b_stn = 0.10
    b_gpe = 0.18
    b_th  = 0.10

    tau = dict(d1=25.0, d2=25.0, stn=20.0, gpe=20.0, gpi=20.0, th=25.0)

    w_d1_gpi = -1.4
    w_d2_gpe = -1.2
    w_gpe_stn = -1.0
    w_stn_gpi = +1.3
    w_gpi_th = -1.6

    w_ctx_d1 = +1.1
    w_ctx_d2 = +1.0
    w_ctx_stn = +0.7

    move_on, move_off = 800, 1700
    u_ctx = np.where((time >= move_on) & (time <= move_off), 0.65, 0.22)

    r_d1 = np.zeros_like(time)
    r_d2 = np.zeros_like(time)
    r_stn = np.zeros_like(time)
    r_gpe = np.zeros_like(time)
    r_gpi = np.zeros_like(time)
    r_th  = np.zeros_like(time)

    r_d1[0] = 0.25
    r_d2[0] = 0.30
    r_stn[0] = 0.22
    r_gpe[0] = 0.30
    r_gpi[0] = 0.35
    r_th[0]  = 0.25

    noise_sigma = 0.02

    for k in range(len(time) - 1):
        n = rng.normal(0.0, noise_sigma)

        I_d1 = b_ctx + gD1 * (w_ctx_d1 * u_ctx[k]) + 0.2 * n
        I_d2 = b_ctx + gD2 * (w_ctx_d2 * u_ctx[k]) + 0.2 * n

        I_gpe = b_gpe + (w_d2_gpe * r_d2[k]) + 0.5 * n
        I_stn = b_stn + (w_ctx_stn * u_ctx[k]) + (w_gpe_stn * r_gpe[k]) + 0.5 * n

        I_gpi = b_gpi + (w_stn_gpi * r_stn[k]) + (w_d1_gpi * r_d1[k]) + 0.5 * n

        I_th = b_th + (w_gpi_th * r_gpi[k]) + 0.3 * n

        f_d1 = sigmoid(I_d1, gain=3.5, x0=0.25)
        f_d2 = sigmoid(I_d2, gain=3.5, x0=0.25)
        f_gpe = sigmoid(I_gpe, gain=3.0, x0=0.20)
        f_stn = sigmoid(I_stn, gain=3.0, x0=0.18)
        f_gpi = sigmoid(I_gpi, gain=3.0, x0=0.25)
        f_th = sigmoid(I_th, gain=3.5, x0=0.20)

        r_d1[k + 1] = exp_euler_step(r_d1[k], f_d1, tau["d1"])
        r_d2[k + 1] = exp_euler_step(r_d2[k], f_d2, tau["d2"])
        r_gpe[k + 1] = exp_euler_step(r_gpe[k], f_gpe, tau["gpe"])
        r_stn[k + 1] = exp_euler_step(r_stn[k], f_stn, tau["stn"])
        r_gpi[k + 1] = exp_euler_step(r_gpi[k], f_gpi, tau["gpi"])
        r_th[k + 1]  = exp_euler_step(r_th[k],  f_th,  tau["th"])

    move_mask = (time >= move_on) & (time <= move_off)
    movement_proxy = float(np.mean(r_th[move_mask]))
    return r_d1, r_d2, r_gpi, r_th, movement_proxy

healthy = simulate(DA_tone=1.0, seed=1)
parkinson = simulate(DA_tone=0.2, seed=2)

print("Movement proxy (healthy):", healthy[4])
print("Movement proxy (PD):", parkinson[4])

r_d1_h, r_d2_h, r_gpi_h, r_th_h, _ = healthy
r_d1_p, r_d2_p, r_gpi_p, r_th_p, _ = parkinson

fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

ax[0].plot(time, r_d1_h, label="D1 (direct)")
ax[0].plot(time, r_d1_p, "--", label="D1 (PD)")
ax[0].set_ylabel("Rate")
ax[0].legend()

ax[1].plot(time, r_d2_h, label="D2 (indirect)")
ax[1].plot(time, r_d2_p, "--", label="D2 (PD)")
ax[1].set_ylabel("Rate")
ax[1].legend()

ax[2].plot(time, r_th_h, label="Thalamus (movement proxy)")
ax[2].plot(time, r_th_p, "--", label="Thalamus (PD)")
ax[2].set_ylabel("Rate")
ax[2].set_xlabel("Time (ms)")
ax[2].legend()

plt.tight_layout()
plt.show()
