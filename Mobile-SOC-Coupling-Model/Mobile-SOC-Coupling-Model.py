import numpy as np
import matplotlib.pyplot as plt

# ======================================
# 1. Basic Parameter Library: Phones + Communication + Hardware Switches (GPS/Camera/Flashlight)
# ======================================
PHONE_PARAMS = {
    1: {"name": "iPhone14", "C0": 12.48 * 1000 / 3.7, "S": 6.1},
    2: {"name": "iPhone15", "C0": 12.81 * 1000 / 3.7, "S": 6.1},
    3: {"name": "Xiaomi14", "C0": 13.32 * 1000 / 3.7, "S": 6.36},
    4: {"name": "Xiaomi15", "C0": 14.06 * 1000 / 3.7, "S": 6.36},
    5: {"name": "HuaweiMate60", "C0": 15.67 * 1000 / 3.7, "S": 6.69},
    6: {"name": "HuaweiMate70", "C0": 16.41 * 1000 / 3.7, "S": 6.69}
}
COMM_MODE_PARAMS = {
    1: {"name": "5G", "P_mode": 1.45},
    2: {"name": "4G", "P_mode": 0.95},
    3: {"name": "Wi-Fi", "P_mode": 0.3}
}
GPS_PARAMS = {1: {"name": "On", "I_GPS": 1}, 2: {"name": "Off", "I_GPS": 0}}
CAM_PARAMS = {1: {"name": "On", "I_CAM": 1}, 2: {"name": "Off", "I_CAM": 0}}
FLASH_PARAMS = {1: {"name": "On", "I_FLASH": 1}, 2: {"name": "Off", "I_FLASH": 0}}

# ======================================
# 2. Core Params of Coupling Extension Model: 1:1 Aligned with Paper Formula (Unit: W)
# Linear Coupling / Nonlinear Coupling / Physical Residual Coupling
# ======================================
# Fixed basic configuration (dimension/solver stability)
DT = 1.0  # RK4 solving step (seconds)
U_BATT = 3.7  # Nominal voltage of mobile lithium battery (V)
S_MAX = 1.0  # Max relative screen brightness (0~1)
P_COMM_MAX = 1.35  # Max communication power consumption (W) for coupling normalization

# CPU Coupling Correction Formula Params
K_CPU_BASE = 0.1000  # CPU base power coefficient
K_CPU_U = 2.2553     # Core coefficient for CPU load U(t)
K_CPU_LIN_NBG = 0.0429   # Linear coupling: Number of background apps
K_CPU_NON_U_NBG = -0.1669# Nonlinear coupling: U*N_bg interaction
K_CPU_PHYS_SCR = -0.5501 # Physical residual coupling: Screen interference on CPU
K_CPU_OFFSET = -0.1296   # CPU power correction offset

# Screen Coupling Correction Formula Params
K_SCR_BASE = 0.4140      # Screen base power coefficient
K_SCR_ON2DIM = 0.59010   # Screen state: On → Dim
K_SCR_DIM2OFF = 0.40803  # Screen state: Dim → Off
K_SCR_OFF2ON = 0.41083   # Screen state: Off → On
K_SCR_LIN_CPU = 0.0557   # Linear coupling: CPU interference on screen
P_SCREEN_MAX = 2.0       # Max screen power (W) for brightness/size normalization

# Communication Coupling Correction Formula Params
K_COMM_SOC = 0.006657    # SOC correction: abs(SOC-0.5)
K_COMM_LIN_U = -0.1794   # Linear coupling: CPU load U on communication
K_COMM_NON_MODE_SIG = 0.027075  # Nonlinear coupling: Communication mode * signal strength
K_COMM_PHYS_CPU = -1.5084 # Physical residual coupling: CPU interference on communication
K_COMM_OFFSET = 0.5128    # Communication power correction offset

# Background Module Coupling Correction Formula Params
K_BG_NBG = 0.047945    # Single background app power coefficient
K_BG_GPS = 0.395227    # GPS on power coefficient
K_BG_CAM = 0.265039    # Camera on power coefficient
K_BG_FLASH = 0.223652  # Flashlight on power coefficient
K_BG_LIN_U = 1.1136    # Linear coupling: CPU load U on background
K_BG_NON_U_GPS = -0.5676 # Nonlinear coupling: U*GPS interaction
K_BG_PHYS_SCR = -0.7542  # Physical residual coupling: Screen interference on background
K_BG_OFFSET = -0.3600    # Background power correction offset

# ======================================
# 3. Input Validation Functions: Anti-error/leakage, user-friendly
# ======================================
def input_number(prompt, dtype=float, min_val=None, max_val=None):
    """General numeric input validation: re-prompt for non-numeric/out-of-range"""
    while True:
        try:
            val = dtype(input(prompt))
            if (min_val is not None and val < min_val) or (max_val is not None and val > max_val):
                print(f"❌ Input out of range! Valid range: {min_val}~{max_val}, please re-enter!\n")
                continue
            return val
        except ValueError:
            print(f"❌ Input error! Please enter a {dtype.__name__} number!\n")

def input_choice(prompt, choice_dict):
    """General selection input validation: re-prompt for invalid serial number"""
    while True:
        for idx, info in choice_dict.items():
            print(f"  {idx} → {info['name']}")
        try:
            choice_idx = int(input(prompt))
            if choice_idx in choice_dict:
                return choice_dict[choice_idx], choice_idx
            else:
                print(f"❌ Invalid serial number! Valid numbers: {list(choice_dict.keys())}, please re-enter!\n")
        except ValueError:
            print("❌ Input error! Please enter a numeric serial number!\n")

# ======================================
# 4. Battery Correction Functions: Temperature/Aging/Charge-Discharge Efficiency
# ======================================
def temp_correction(T):
    """Battery capacity temperature correction coefficient (segmented function)"""
    if T < 0:
        return 0.85
    elif 0 <= T <= 35:
        return 1.0
    else:  # T > 35
        return 0.90

def aging_correction(N_cycle):
    """Battery capacity aging correction coefficient (by cycle times)"""
    if N_cycle <= 300:
        return 1.0
    elif 300 < N_cycle <= 500:
        return 0.95
    elif 500 < N_cycle <= 800:
        return 0.90
    else:  # N_cycle > 800
        return 0.80

def charge_discharge_eff(SOC, T):
    """Charge-discharge efficiency: dual correction by SOC + temperature"""
    eta_soc = 0.85 + 0.15 * SOC  # Higher SOC → higher efficiency
    eta_T = temp_correction(T)
    return eta_soc * eta_T

# ======================================
# 5. Core Power Calculation: Coupling Extension Model
# Replace simple superposition with paper's coupling correction formula
# ======================================
def calc_coupling_power(t, SOC, T, phone_S, L, U, P_mode, N_bg, I_GPS, I_CAM, I_FLASH):
    """
    Calculate total power consumption based on coupling correction model
    Input: All scene/hardware/coupling parameters
    Output: Total power with anti-abnormal protection (no negative power)
    Core: CPU/Screen/Communication/Background with Linear+Nonlinear+Physical coupling
    """
    # 1. CPU Power: Coupling correction (Linear+Nonlinear+Physical)
    P_cpu = K_CPU_BASE + K_CPU_U * (U ** 1.5972) \
            + K_CPU_LIN_NBG * N_bg \            # Linear coupling
            + K_CPU_NON_U_NBG * U * N_bg \      # Nonlinear coupling
            + K_CPU_PHYS_SCR * (L/S_MAX) * (phone_S/6.0) * P_SCREEN_MAX \ # Physical residual coupling
            + K_CPU_OFFSET
    P_cpu = max(P_cpu, 0.05)  # CPU minimum power protection

    # 2. Screen Power: Coupling correction (Linear CPU coupling)
    # Integrate screen state terms into brightness+size equivalent for input compatibility
    scr_state = K_SCR_ON2DIM + K_SCR_DIM2OFF + K_SCR_OFF2ON
    scr_bright_size = (L / S_MAX) * (phone_S / 6.0)
    P_screen = K_SCR_BASE + scr_state * scr_bright_size \
               + K_SCR_LIN_CPU * U  # Linear coupling: CPU interference
    P_screen = max(P_screen, 0.0)  # Screen power protection

    # 3. Communication Power: Coupling correction (SOC+Linear+Physical)
    sig_norm = P_mode / P_COMM_MAX  # Communication signal strength normalization
    P_comm = P_mode * (1 + K_COMM_SOC * abs(SOC - 0.5)) \
             * (1 + K_COMM_LIN_U * U) \          # Linear coupling: CPU load
             + K_COMM_NON_MODE_SIG * P_mode * sig_norm \ # Nonlinear coupling: Mode*Signal
             + K_COMM_PHYS_CPU * P_cpu \          # Physical residual coupling: CPU interference
             + K_COMM_OFFSET
    P_comm = max(P_comm, 0.0)  # Communication power protection

    # 4. Background Power: Coupling correction (Linear+Nonlinear+Physical)
    # Base term: GPS+Camera+Flashlight+Background apps (linear superposition)
    P_bg_base = K_BG_NBG * N_bg + K_BG_GPS * I_GPS + K_BG_CAM * I_CAM + K_BG_FLASH * I_FLASH
    P_bg = P_bg_base \
           + K_BG_LIN_U * U \                  # Linear coupling: CPU load
           + K_BG_NON_U_GPS * U * I_GPS \      # Nonlinear coupling: U*GPS interaction
           + K_BG_PHYS_SCR * P_screen \        # Physical residual coupling: Screen interference
           + K_BG_OFFSET
    P_bg = max(P_bg, 0.0)  # Background power protection

    # Total power: superposition of four coupled modules + final protection
    P_total = P_cpu + P_screen + P_comm + P_bg
    return max(P_total, 0.01)

# ======================================
# 6. SOC Differential Equation + RK4 Solver: Original logic retained
# Only replace power calculation with coupling model
# ======================================
def soc_derivative(t, SOC, T, phone_C0, phone_S, N_cycle, L, U, P_mode, N_bg, I_GPS, I_CAM, I_FLASH):
    """Core SOC differential equation: dSOC/dt = -P_coupling / (U*C_eff*η) (dimension unification)"""
    C_eff = phone_C0 * temp_correction(T) * aging_correction(N_cycle)  # Effective battery capacity
    P_total = calc_coupling_power(t, SOC, T, phone_S, L, U, P_mode, N_bg, I_GPS, I_CAM, I_FLASH)
    eta = charge_discharge_eff(SOC, T)  # Charge-discharge efficiency
    # Dimension conversion: mAh→Ah, seconds→hours
    dSOC_dt = - (P_total / U_BATT) / (C_eff / 1000) / 3600 / eta
    return dSOC_dt

def rk4_solve_soc(phone_C0, phone_S, SOC0, T0, N_cycle, L, U, P_mode, N_bg, I_GPS, I_CAM, I_FLASH):
    """RK4 Fourth-Order Runge-Kutta Solver for SOC
    Termination condition: SOC drops by 0.05 or SOC ≤ 0
    Return: time array, SOC array, total consumption time (s)
    """
    t = 0.0
    SOC = SOC0
    SOC_THRESHOLD = SOC0 - 0.05
    t_list = [t]
    soc_list = [SOC]

    while SOC > SOC_THRESHOLD and SOC > 0:
        # Classic RK4 four-order increment calculation
        k1 = DT * soc_derivative(t, SOC, T0, phone_C0, phone_S, N_cycle, L, U, P_mode, N_bg, I_GPS, I_CAM, I_FLASH)
        k2 = DT * soc_derivative(t + DT/2, SOC + k1/2, T0, phone_C0, phone_S, N_cycle, L, U, P_mode, N_bg, I_GPS, I_CAM, I_FLASH)
        k3 = DT * soc_derivative(t + DT/2, SOC + k2/2, T0, phone_C0, phone_S, N_cycle, L, U, P_mode, N_bg, I_GPS, I_CAM, I_FLASH)
        k4 = DT * soc_derivative(t + DT, SOC + k3, T0, phone_C0, phone_S, N_cycle, L, U, P_mode, N_bg, I_GPS, I_CAM, I_FLASH)

        SOC += (k1 + 2*k2 + 2*k3 + k4) / 6
        t += DT
        t_list.append(t)
        soc_list.append(SOC)

    return np.array(t_list), np.array(soc_list), t

# ======================================
# 7. Visualization + Result Report: English adaptation, original format retained
# ======================================
def plot_soc_curve(t_array, soc_array, phone_name, total_time):
    """Plot SOC-time curve (convert seconds to minutes for readability)"""
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.figure(figsize=(10, 6))

    t_min = t_array / 60  # Convert seconds to minutes
    plt.plot(t_min, soc_array, color="#2E86AB", linewidth=2.5, label=f"Device: {phone_name} (Coupling Model)")
    plt.axhline(y=soc_array[0] - 0.05, color="#E63946", linestyle="--", linewidth=2, label="SOC Drop 0.05 Threshold")

    # Chart configuration
    plt.xlabel("Time (minutes)", fontsize=12)
    plt.ylabel("SOC (0~1)", fontsize=12)
    plt.title(f"SOC Variation Curve of Mobile Phone (RK4 Coupling Model) | Total Time: {total_time / 60:.1f} mins", fontsize=14, pad=20)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.show()

def print_result(phone_name, phone_C0, phone_S, current_bat, SOC0, T0, N_cycle, L, U, comm_mode, N_bg, gps_state,
                 cam_state, flash_state, total_time):
    """Print detailed result report (English version), original format retained"""
    print("\n" + "=" * 80)
    print("          Mobile Phone SOC Variation RK4 Solver - Coupling Extension Model Report")
    print("=" * 80)
    print(f"📱 Device: {phone_name} | Rated Capacity {phone_C0:.0f}mAh | Screen Size {phone_S} inch")
    print(f"🔋 Battery State: Current Capacity {current_bat}mAh | Initial SOC={SOC0:.2f} | Cycle Times {N_cycle}")
    print(f"🌡️  Env Condition: Temperature={T0}℃ | Battery Temp Correction={temp_correction(T0):.2f}")
    print(f"📊 Usage Scenario: Screen Brightness {L:.1f}(0~1) | CPU Load {U:.1f}(0~1)")
    print(f"📶 Communication: {comm_mode} | Background Apps {N_bg}(0~10)")
    print(f"🔧 Hardware Switches: GPS {gps_state} | Camera {cam_state} | Flashlight {flash_state}")
    print(f"⚙️  Solver Config: RK4 Step {DT}s | Coupling Model=Linear-Nonlinear-Physical | Battery Voltage {U_BATT}V")
    print("-" * 80)
    print(f"⏱️  Total time for SOC dropping 0.05 from {current_bat}mAh (SOC={SOC0:.2f}):")
    print(f"   🕐 Seconds: {total_time:.1f}s")
    print(f"   🕑 Minutes: {total_time / 60:.1f}min")
    print(f"   🕒 Hours: {total_time / 3600:.2f}h")
    print("=" * 80 + "\n")

# ======================================
# 8. Interactive Main Function: Full process guidance, no code modification needed
# Follow console prompts, all inputs have validation
# ======================================
def main():
    # Welcome & Instructions
    print("=" * 80)
    print("          Mobile Phone SOC RK4 Solver - Coupling Extension Model (Linear-Nonlinear-Physical)")
    print("=" * 80)
    print("💡 Instructions: Support independent GPS/Camera/Flashlight switches, coupling model integrated, auto-validate inputs!\n")

    # Step 1: Select mobile device
    print("[Step 1: Select Mobile Device]")
    phone_info, _ = input_choice("Please enter the serial number of the device: ", PHONE_PARAMS)
    phone_name, phone_C0, phone_S = phone_info["name"], phone_info["C0"], phone_info["S"]
    print(f"✅ Device selected: {phone_name} (Rated {phone_C0:.0f}mAh, Screen {phone_S} inch)\n")

    # Step 2: Input current battery capacity (mAh) → Auto convert to SOC
    print("[Step 2: Input Current Battery Capacity (mAh)]")
    current_bat = input_number(
        prompt=f"Current capacity (0~{phone_C0:.0f}mAh, full charge input {phone_C0:.0f}, e.g., 1686/3000): ",
        dtype=int, min_val=0, max_val=phone_C0
    )
    SOC0 = current_bat / phone_C0
    bat_level = "Full" if SOC0 >= 0.99 else "Low" if SOC0 <= 0.2 else "Medium"
    print(f"✅ Current capacity input: {current_bat}mAh ({bat_level}) → Auto converted to Initial SOC={SOC0:.2f}\n")

    # Step 3: Input battery cycle times (aging parameter)
    print("[Step 3: Input Battery Cycle Times]")
    N_cycle = input_number(
        prompt="Battery cycle times (0~2000, input 0 for new device, e.g., 100/200/500): ",
        dtype=int, min_val=0, max_val=2000
    )
    print(f"✅ Battery cycle times set: {N_cycle} | Aging Correction Coefficient={aging_correction(N_cycle):.2f}\n")

    # Step 4: Input environment temperature
    print("[Step 4: Input Environment Temperature]")
    T0 = input_number(
        prompt="Temperature (℃, -20~60, normal use 0~35, e.g., 25/10/30): ",
        dtype=float, min_val=-20, max_val=60
    )
    print(f"✅ Env temperature set: {T0}℃ | Temp Correction Coefficient={temp_correction(T0):.2f}\n")

    # Step 5: Input screen brightness + CPU load
    print("[Step 5: Input Usage Scenario Params]")
    L = input_number(
        prompt="Relative screen brightness (0~1, input 0.5 for 50%, e.g., 0.3/0.5/1.0): ",
        dtype=float, min_val=0, max_val=1
    )
    U = input_number(
        prompt="CPU load rate (0~1, 0.3 for light use, 0.8 for heavy use, e.g., 0.2/0.5/0.9): ",
        dtype=float, min_val=0, max_val=1
    )
    print(f"✅ Scenario params set: Brightness {L:.1f} | CPU Load {U:.1f}\n")

    # Step 6: Select communication mode + input background app number
    print("[Step 6: Select Communication Mode + Input Background Apps]")
    comm_info, _ = input_choice("Please enter the serial number of communication mode: ", COMM_MODE_PARAMS)
    comm_mode, P_mode = comm_info["name"], comm_info["P_mode"]
    N_bg = input_number(
        prompt="Number of background apps (0~10, e.g., 0/3/5/10): ",
        dtype=int, min_val=0, max_val=10
    )
    print(f"✅ Communication+Background set: {comm_mode} | Background Apps {N_bg}\n")

    # Step 7: Select hardware switch states (GPS/Camera/Flashlight)
    print("[Step 7: Select Hardware Switch States]")
    gps_info, _ = input_choice("Please enter the serial number of GPS state: ", GPS_PARAMS)
    cam_info, _ = input_choice("Please enter the serial number of Camera state: ", CAM_PARAMS)
    flash_info, _ = input_choice("Please enter the serial number of Flashlight state: ", FLASH_PARAMS)
    gps_state, I_GPS = gps_info["name"], gps_info["I_GPS"]
    cam_state, I_CAM = cam_info["name"], cam_info["I_CAM"]
    flash_state, I_FLASH = flash_info["name"], flash_info["I_FLASH"]
    print(f"✅ Hardware switches set: GPS {gps_state} | Camera {cam_state} | Flashlight {flash_state}\n")

    # Step 8: RK4 solving with coupling model
    print("🚀 Starting RK4 Fourth-Order Runge-Kutta Solver (Coupling Model)... (Please wait 1~3s)")
    t_array, soc_array, total_time = rk4_solve_soc(
        phone_C0=phone_C0, phone_S=phone_S, SOC0=SOC0, T0=T0, N_cycle=N_cycle,
        L=L, U=U, P_mode=P_mode, N_bg=N_bg,
        I_GPS=I_GPS, I_CAM=I_CAM, I_FLASH=I_FLASH
    )

    # Step 9: Print report + plot curve
    print("✅ Coupling Model Solving Completed! Detailed Report Below:")
    print_result(
        phone_name=phone_name, phone_C0=phone_C0, phone_S=phone_S,
        current_bat=current_bat, SOC0=SOC0, T0=T0, N_cycle=N_cycle,
        L=L, U=U, comm_mode=comm_mode, N_bg=N_bg,
        gps_state=gps_state, cam_state=cam_state, flash_state=flash_state,
        total_time=total_time
    )
    print("📈 Plotting SOC variation curve...")
    plot_soc_curve(t_array, soc_array, phone_name, total_time)
    print("🎉 All solving operations completed! Program ends when the curve window is closed～")

# Program Entry: Run directly
if __name__ == "__main__":
    main()
