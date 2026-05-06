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
#     x_data = [55.94614,        # 56左右
# 55.95699,
# 55.96783,
# 55.97867,
# 55.98952,
# 56.00036,
# 56.01121,
# 56.02205,
# 56.0329,
# 56.04375,
# 56.0546,
# 56.06545,
# 56.07631,
# 56.08716,
# 56.09802,
# 56.10887,
# 56.11973,
# 56.13059,
# 56.14144,
# 56.1523,
# 56.16317,
# 56.17403,
# 56.18489,
# 56.19575,
# 56.20662,
# 56.21749,
# 56.22835,
# 56.23922]
#
    x_data = []
    y_data = [0.29825,1.29825,3.4386,
6.94737,
10.83041,
17.61988,
22.92398,
33.36842,
68.44444,
313.52632,
559.61988,
427.14035,
286.2924,
175.70175,
90.38596,
43.54971,
24.55556,
17.4386,
10.64912,
5.07018,
4.14035,
3.39181,
1.80117,
1.34503,
1.83626,
0.17544,
0.78947,
0.45614]
    params = calibrate_peak_params(x_data, y_data)
    print(params)
# --- 使用说明 ---
# 1. 从你的标准谱中截取一段只包含一个单峰的 x 和 y (比如 0.5u 的宽度)
# 2. 调用: params = calibrate_peak_params(x_seg, y_seg)
# 3. 记录下返回的 params[3] (Tau)，这就是你后续要固定的常量。