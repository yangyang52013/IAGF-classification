import numpy as np
from scipy.optimize import curve_fit
from scipy.special import erfc

def emg_model(x, A, mu, sigma, tau):
    """
    指数修饰高斯模型 (EMG)
    用于标定仪器的本底响应函数
    """
    tau = max(tau, 1e-6)
    sigma = max(sigma, 1e-6)
    # 指数项保护，防止数值溢出
    term1 = (sigma ** 2 / (2 * tau ** 2)) - ((x - mu) / tau)
    term1 = np.clip(term1, -np.inf, 700)
    # 互补误差函数
    term2 = (sigma / (np.sqrt(2) * tau)) - ((x - mu) / (np.sqrt(2) * sigma))
    return (A / (2 * tau)) * np.exp(term1) * erfc(term2)


def calibrate_peak_params(x_data, y_data):
    """
    核心标定函数：从单峰标样中提取 sigma 和 tau
    """
    # 1. 自动初猜
    max_idx = np.argmax(y_data)
    a_guess = np.max(y_data) * 0.1  # 面积初猜
    mu_guess = x_data[max_idx]  # 峰位初猜
    sigma_guess = 0.04  # VUV-PI-TOFMS 典型高斯宽
    tau_guess = 0.06  # VUV-PI-TOFMS 典型拖尾因子

    p0 = [a_guess, mu_guess, sigma_guess, tau_guess]

    # 2. 物理边界约束 [A, mu, sigma, tau]
    # 限制 sigma 和 tau 不能太离谱
    bounds = (
        [0, x_data[0], 0.001, 0.001],
        [np.inf, x_data[-1], 0.2, 0.3]
    )

    try:
        popt, pcov = curve_fit(emg_model, x_data, y_data, p0=p0, bounds=bounds)

        # 计算标准差（评估拟合的可信度）
        perr = np.sqrt(np.diag(pcov))

        print("-" * 30)
        print(f"标定成功！质心 m/z: {popt[1]:.5f}")
        print(f"高斯宽 (Sigma): {popt[2]:.6f} ± {perr[2]:.6e}")
        print(f"拖尾因子 (Tau): {popt[3]:.6f} ± {perr[3]:.6e}")
        print("-" * 30)

        return popt  # 返回 [A, mu, sigma, tau]
    except Exception as e:
        print(f"标定拟合失败: {e}")
        return None

if __name__ == "__main__":
# -- 1ppb --
#     x_data = [55.94614,        # 56左右
# 56.23922]
#     x_data = [69.9267,         # 70左右
# 70.3028]
#     x_data = [91.87044,        # 92左右
# 92.31525]
#     x_data = [119.80648,       # 120左右
# 120.60035]
#     x_data = [156.12619,       # 156左右
# 156.32527]
#     x_data = [170.08435,       # 170左右
# 170.32992]
# -- 10ppb --
#     x_data = [55.9353,         # 56左右
# 56.31533]
#     x_data = [69.91458,        # 70左右
# 70.42433]
#     x_data = [91.87044,        # 92左右
# 92.32917]
#     x_data = [119.71139,       # 120左右
# 120.66398]
#     x_data = [156.03574,       # 156左右
# 156.43391]
#     x_data = [169.98995,       # 170左右
# 170.44331]
#  -- 100ppb --
#     x_data = [55.91363,        # 56左右
# 56.33708]
#     x_data = [69.829           # 70左右
# 70.47298]
#     x_data = [91.80103,        # 92左右
# 92.38485]
#     x_data = [119.69555,       # 120左右
# 120.6958]
#     x_data = [155.90916,       # 156左右
# 156.47013]
    x_data = [169.85783,
169.8767,
169.89557,
169.91444,
169.93332,
169.95219,
169.97107,
169.98995,
170.00883,
170.0277,
170.04658,
170.06547,
170.08435,
170.10323,
170.12212,
170.141,
170.15989,
170.17878,
170.19766,
170.21655,
170.23545,
170.25434,
170.27323,
170.29212,
170.31102,
170.32992,
170.34881,
170.36771,
170.38661,
170.40551,
170.42441,
170.44331,
170.46222,
170.48112,
170.50003,
170.51893]
    y_data = [2.14035,
3.78947,
8.03509,
10.00585,
13.47953,
18.66082,
18.1345,
22.84211,
24.69006,
34.63743,
49.35673,
62.25146,
96.5848,
234.33918,
542.4269,
796.65497,
691.98246,
522.8538,
369.59649,
276.04678,
183.09357,
123.54386,
69.95906,
49.10526,
34.81287,
21.81871,
18.46199,
13.47953,
9.85965,
8.94152,
9.18713,
5.29825,
5.63158,
4.08772,
4.24561,
2.74269]
    params = calibrate_peak_params(x_data, y_data)
    print(params)
# --- 使用说明 ---
# 1. 从你的标准谱中截取一段只包含一个单峰的 x 和 y (比如 0.5u 的宽度)
# 2. 调用: params = calibrate_peak_params(x_seg, y_seg)
# 3. 记录下返回的 params[3] (Tau)，这就是你后续要固定的常量。