"""Simulasi LQR dan LQG untuk pengendalian kecepatan motor DC.

Tugas EAS Kontrol Otomatik Lanjut, semester ganjil 2026/2027.
State: x = [kecepatan motor (rad/s), arus armatur (A)].
Input: tegangan armatur (V). Gangguan: torsi beban (N.m).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapezoid
from scipy.linalg import expm, solve_discrete_are


# =====================================================================
# 1. PARAMETER MOTOR DAN KONFIGURASI SIMULASI
# =====================================================================

OUTPUT_DIR = Path(__file__).resolve().parent

# Parameter ilustratif motor DC (bukan hasil identifikasi motor aktual).
J = 0.02      # Momen inersia (kg.m^2)
b = 0.02      # Koefisien gesekan viskos (N.m.s/rad)
Kt = 0.1      # Konstanta torsi (N.m/A)
Ke = 0.1      # Konstanta back-EMF (V.s/rad)
Rm = 1.0      # Resistansi armatur (ohm)
L = 0.1       # Induktansi armatur (H)

Ts = 0.02     # Periode sampling (s)
TIME = np.arange(401) * Ts  # 0 sampai 8 detik
N_SAMPLES = len(TIME)

SPEED_REF = 10.0    # rad/s
CURRENT_REF = 2.0   # A, arus pada equilibrium nominal
VOLTAGE_REF = 3.0   # V, tegangan pada equilibrium nominal
X_REF = np.array([SPEED_REF, CURRENT_REF])

LOAD_START = 3.0    # s
LOAD_END = 5.0      # s
LOAD_TORQUE = 0.06  # N.m
RANDOM_SEED = 20261208

# Pembobot LQR: penalti error state dan usaha kontrol.
Q = np.diag([10.0, 1.0])
R = np.array([[3.0]])

# Kovarians noise proses diskrit dan noise pengukuran kecepatan.
W = np.diag([0.02**2, 0.01**2])
V = np.array([[0.2**2]])


@dataclass
class SimulationResult:
    """Data hasil satu skenario simulasi."""

    state: np.ndarray
    estimated_state: np.ndarray
    voltage: np.ndarray
    measurement: np.ndarray
    load_torque: np.ndarray


# =====================================================================
# 2. PEMODELAN STATE-SPACE MOTOR DC
# =====================================================================


def build_motor_model():
    """Model kontinu: dx/dt = A*x + B*u + E*d; y = C*x."""
    A = np.array([
        [-b / J, Kt / J],
        [-Ke / L, -Rm / L],
    ])
    B = np.array([[0.0], [1 / L]])
    E = np.array([[-1 / J], [0.0]])
    C = np.array([[1.0, 0.0]])
    return A, B, E, C


def discretize_model(A, B, E):
    """Diskritisasi eksak zero-order hold untuk input dan gangguan."""
    augmented = np.zeros((4, 4))
    augmented[:2, :2] = A
    augmented[:2, 2:3] = B
    augmented[:2, 3:] = E

    discrete = expm(augmented * Ts)
    Ad = discrete[:2, :2]
    Bd = discrete[:2, 2:3]
    Ed = discrete[:2, 3:]
    return Ad, Bd, Ed


# =====================================================================
# 3. PERANCANGAN LQR DAN KALMAN FILTER (LQG)
# =====================================================================


def design_lqr(Ad, Bd):
    """Hitung gain LQR dari persamaan Riccati aljabar diskrit."""
    P = solve_discrete_are(Ad, Bd, Q, R)
    K = np.linalg.solve(
        R + Bd.T @ P @ Bd,
        Bd.T @ P @ Ad,
    )
    return K, P


def design_kalman_filter(Ad, C):
    """Hitung gain Kalman steady-state untuk koreksi pengukuran."""
    # S adalah kovarians error prediksi sebelum koreksi pengukuran.
    S = solve_discrete_are(Ad.T, C.T, W, V)
    G = S @ C.T @ np.linalg.inv(C @ S @ C.T + V)
    return G, S


def calculate_control_voltage(K, feedback_state):
    """Tracking setpoint melalui equilibrium nominal (tanpa integrator)."""
    state_error = feedback_state - X_REF
    return VOLTAGE_REF - (K @ state_error).item()


# =====================================================================
# 4. PEMBANGKITAN GANGGUAN DAN NOISE
# =====================================================================


def generate_noise():
    """Noise yang sama digunakan pada kedua pengendali agar konsisten."""
    rng = np.random.default_rng(RANDOM_SEED)
    noise = np.column_stack((
        rng.normal(0, 0.02, N_SAMPLES),  # Noise state kecepatan
        rng.normal(0, 0.01, N_SAMPLES),  # Noise state arus
        rng.normal(0, 0.2, N_SAMPLES),   # Noise pengukuran kecepatan
    ))
    np.savetxt(
        OUTPUT_DIR / "noise.csv",
        noise,
        delimiter=",",
        header="w_speed,w_current,v_speed",
        comments="",
    )
    return noise


def generate_load_torque(with_disturbance):
    """Torsi beban 0,06 N.m diberikan pada interval 3 <= t < 5 s."""
    if not with_disturbance:
        return np.zeros(N_SAMPLES)

    load_active = (TIME >= LOAD_START) & (TIME < LOAD_END)
    return np.where(load_active, LOAD_TORQUE, 0.0)


# =====================================================================
# 5. SIMULASI CLOSED-LOOP LQR DAN LQG
# =====================================================================


def simulate(controller, with_disturbance, Ad, Bd, Ed, C, K, G, noise):
    """Simulasikan plant dan pengendali untuk satu skenario.

    LQR: feedback menggunakan state aktual yang tersedia secara ideal.
    LQG: feedback menggunakan estimasi Kalman dari pengukuran kecepatan.
    Estimator tidak mengetahui torsi beban aktual.
    """
    if controller not in ("LQR", "LQG"):
        raise ValueError("Controller harus LQR atau LQG.")

    state = np.zeros((N_SAMPLES, 2))
    estimated_state = np.zeros((N_SAMPLES, 2))
    voltage = np.zeros(N_SAMPLES)
    measurement = np.zeros(N_SAMPLES)
    predicted_state = np.zeros(2)
    load_torque = generate_load_torque(with_disturbance)

    for k in range(N_SAMPLES):
        # 5.1 Noise proses dan pengukuran pada sampling ke-k.
        process_noise = noise[k, :2] if with_disturbance else np.zeros(2)
        measurement_noise = noise[k, 2] if with_disturbance else 0.0
        measurement[k] = state[k, 0] + measurement_noise

        # 5.2 Koreksi Kalman atau feedback state aktual.
        if controller == "LQG":
            innovation = measurement[k] - (C @ predicted_state).item()
            estimated_state[k] = predicted_state + G[:, 0] * innovation
            feedback_state = estimated_state[k]
        else:
            estimated_state[k] = state[k]
            feedback_state = state[k]

        # 5.3 Hukum kontrol: u = u_ref - K (x_feedback - x_ref).
        voltage[k] = calculate_control_voltage(K, feedback_state)

        # 5.4 Propagasi plant dan prediksi Kalman ke sampling berikutnya.
        if k < N_SAMPLES - 1:
            state[k + 1] = (
                Ad @ state[k]
                + Bd[:, 0] * voltage[k]
                + Ed[:, 0] * load_torque[k]
                + process_noise
            )
            predicted_state = (
                Ad @ estimated_state[k] + Bd[:, 0] * voltage[k]
            )

    return SimulationResult(
        state, estimated_state, voltage, measurement, load_torque
    )


# =====================================================================
# 6. ANALISIS KESTABILAN DAN PERFORMANSI
# =====================================================================


def analyze_stability(Ad, Bd, C, K, G):
    """Evaluasi pole diskrit, controllability, dan observability."""
    controllability = np.hstack([Bd, Ad @ Bd])
    observability = np.vstack([C, C @ Ad])

    # Sistem diskrit stabil apabila semua pole berada di dalam unit circle.
    closed_loop = Ad - Bd @ K
    observer_error = Ad @ (np.eye(2) - G @ C)

    return {
        "open_poles": np.linalg.eigvals(Ad).tolist(),
        "lqr_poles": np.linalg.eigvals(closed_loop).tolist(),
        "observer_poles": np.linalg.eigvals(observer_error).tolist(),
        "cont_rank": int(np.linalg.matrix_rank(controllability)),
        "obs_rank": int(np.linalg.matrix_rank(observability)),
    }


def calculate_metrics(result):
    """Hitung metrik dengan definisi yang sama seperti simulasi awal."""
    speed = result.state[:, 0]
    voltage = result.voltage
    error = speed - SPEED_REF
    estimation_error = result.estimated_state - result.state

    # Rise time: waktu antara pencapaian pertama 10% dan 90% setpoint.
    t10 = TIME[np.where(speed >= 1)[0][0]]
    t90 = TIME[np.where(speed >= 9)[0][0]]
    rise_time = t90 - t10

    # Settling time: waktu setelah pelanggaran terakhir pita +/- 2%.
    outside_band = np.where(np.abs(error) > 0.2)[0]
    settling_time = None
    if len(outside_band) and outside_band[-1] < N_SAMPLES - 1:
        settling_time = TIME[outside_band[-1] + 1]

    after_startup = TIME >= 2
    during_load = (TIME >= LOAD_START) & (TIME <= LOAD_END)

    return {
        "rise": float(rise_time),
        "settling": float(settling_time) if settling_time is not None else None,
        "overshoot": float(max(0, (max(speed) - SPEED_REF) * 10)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "rmse_after2": float(np.sqrt(np.mean(error[after_startup]**2))),
        "max_load_dev": float(np.max(np.abs(error[during_load]))),
        "effort": float(trapezoid(voltage * voltage, TIME)),
        "peak_u": float(max(abs(voltage))),
        "est_rmse_speed": float(np.sqrt(np.mean(estimation_error[:, 0]**2))),
        "est_rmse_current": float(np.sqrt(np.mean(estimation_error[:, 1]**2))),
    }


# =====================================================================
# 7. VISUALISASI HASIL SIMULASI
# =====================================================================


def configure_plots():
    plt.rcParams.update({
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
    })


def save_figure(fig, filename):
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=200)
    plt.close(fig)


def plot_speed(data, filename, show_load=False):
    """Respons kecepatan motor terhadap setpoint."""
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.axhline(SPEED_REF, ls=":", color="gray", label="Referensi 10 rad/s")

    if show_load:
        ax.axvspan(
            LOAD_START, LOAD_END, color="gray", alpha=0.13,
            label="Beban 0,06 N·m",
        )

    for controller, result in data.items():
        ax.plot(
            TIME, result.state[:, 0], label=controller,
            lw=2, ls="-" if controller == "LQR" else "--",
        )

    ax.set(xlabel="Waktu (s)", ylabel="Kecepatan (rad/s)")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", ncol=2)
    save_figure(fig, filename)


def plot_disturbance_detail(data):
    """Perbesar respons di sekitar interval gangguan."""
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.axvspan(LOAD_START, LOAD_END, color="gray", alpha=0.13)
    ax.axhline(SPEED_REF, color="gray", ls=":")

    for controller, result in data.items():
        ax.plot(
            TIME, result.state[:, 0], label=controller,
            lw=1.7, ls="-" if controller == "LQR" else "--",
        )

    ax.set(
        xlim=(2, 8), ylim=(8.7, 10.45),
        xlabel="Waktu (s)", ylabel="Kecepatan (rad/s)",
    )
    ax.grid(alpha=0.2)
    ax.legend()
    save_figure(fig, "zoom.png")


def plot_kalman_estimate(result):
    """Bandingkan pengukuran, state aktual, dan estimasi kecepatan."""
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(TIME, result.measurement, label="Pengukuran", alpha=0.35, lw=1)
    ax.plot(TIME, result.state[:, 0], label="Kecepatan aktual", lw=2)
    ax.plot(
        TIME, result.estimated_state[:, 0], label="Estimasi Kalman",
        lw=1.5, ls="--",
    )
    ax.set(
        xlim=(2, 8), ylim=(8.8, 10.8),
        xlabel="Waktu (s)", ylabel="Kecepatan (rad/s)",
    )
    ax.legend(ncol=3)
    ax.grid(alpha=0.2)
    save_figure(fig, "estimate.png")


def plot_control_voltage(data):
    """Bandingkan sinyal tegangan armatur kedua pengendali."""
    fig, ax = plt.subplots(figsize=(9, 4))

    for controller, result in data.items():
        ax.plot(
            TIME, result.voltage, label=controller,
            lw=1.7, ls="-" if controller == "LQR" else "--",
        )

    ax.axvspan(LOAD_START, LOAD_END, color="gray", alpha=0.13)
    ax.set(xlabel="Waktu (s)", ylabel="Tegangan armatur (V)")
    ax.legend()
    ax.grid(alpha=0.2)
    save_figure(fig, "voltage.png")


# =====================================================================
# 8. PROGRAM UTAMA
# =====================================================================


def main():
    # Bangun model dan hitung gain pengendali.
    A, B, E, C = build_motor_model()
    Ad, Bd, Ed = discretize_model(A, B, E)
    K, P = design_lqr(Ad, Bd)
    G, S = design_kalman_filter(Ad, C)
    noise = generate_noise()

    # Jalankan dua pengendali pada dua kondisi pengujian.
    controllers = ("LQR", "LQG")
    nominal = {
        mode: simulate(mode, False, Ad, Bd, Ed, C, K, G, noise)
        for mode in controllers
    }
    stress = {
        mode: simulate(mode, True, Ad, Bd, Ed, C, K, G, noise)
        for mode in controllers
    }

    # Simpan matriks, hasil kestabilan, dan metrik dalam format JSON.
    results = {
        "A": A.tolist(),
        "B": B.tolist(),
        "E": E.tolist(),
        "Ad": Ad.tolist(),
        "Bd": Bd.tolist(),
        "Ed": Ed.tolist(),
        "K": K.tolist(),
        "G": G.tolist(),
        "P": P.tolist(),
        "S": S.tolist(),
    }
    results.update(analyze_stability(Ad, Bd, C, K, G))
    results["nominal"] = {
        mode: calculate_metrics(result) for mode, result in nominal.items()
    }
    results["stress"] = {
        mode: calculate_metrics(result) for mode, result in stress.items()
    }
    results_text = json.dumps(results, indent=2, default=str)
    (OUTPUT_DIR / "results.json").write_text(results_text, encoding="utf-8")
    print(results_text)

    # Buat lima grafik untuk laporan dan presentasi.
    configure_plots()
    plot_speed(nominal, "nominal.png")
    plot_speed(stress, "stress.png", show_load=True)
    plot_disturbance_detail(stress)
    plot_kalman_estimate(stress["LQG"])
    plot_control_voltage(stress)


if __name__ == "__main__":
    main()
