import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy.special import erfc
from scipy.ndimage import gaussian_filter1d


# =====================================================================
# 模块 1: 数学物理模型与先验关系式
# =====================================================================

def get_phys_tau(mz):
    """
    基于标定曲线计算理论拖尾因子
    公式: tau = 0.00029 * (m/z) + 0.006
    """
    return 0.00029 * mz + 0.006


def emg_model(x, A, mu, sigma, tau):
    """指数修饰高斯模型"""
    tau = max(tau, 1e-6)
    sigma = max(sigma, 1e-6)

    term1 = (sigma ** 2 / (2 * tau ** 2)) - ((x - mu) / tau)
    term1 = np.clip(term1, -np.inf, 700)
    term2 = (sigma / (np.sqrt(2) * tau)) - ((x - mu) / (np.sqrt(2) * sigma))

    return (A / (2 * tau)) * np.exp(term1) * erfc(term2)


def multi_emg_model(x, *params):
    """动态叠加模型"""
    y = np.zeros_like(x)
    for i in range(0, len(params), 4):
        y += emg_model(x, params[i], params[i + 1], params[i + 2], params[i + 3])
    return y


# =====================================================================
# 模块 2: 信号预处理与特征提取
# =====================================================================

def get_smart_baseline(x, y, start_mz, end_mz):
    mask = (x >= start_mz) & (x <= end_mz)
    noise_region = y[mask]
    if len(noise_region) < 10:
        noise_region = y[:500]
    return np.mean(noise_region) + 3 * np.std(noise_region)


def estimate_peaks(x, y, dist, height_th):
    peaks, _ = find_peaks(y, distance=dist, height=height_th)
    guesses = []
    for p in peaks:
        mz_val = x[p]
        sigma_guess = 0.04

        # 【修改 1】：初始猜测直接使用你的物理公式
        tau_guess = get_phys_tau(mz_val)

        A_init = y[p] * (sigma_guess + tau_guess) * 2.0
        guesses.extend([A_init, mz_val, sigma_guess, tau_guess])
    return guesses


def auto_slice_islands(x, y, threshold, min_width=5, padding=20):
    is_signal = y > threshold
    diff = np.diff(is_signal.astype(int))
    starts = np.where(diff == 1)[0] + 1
    ends = np.where(diff == -1)[0] + 1

    if is_signal[0]: starts = np.insert(starts, 0, 0)
    if is_signal[-1]: ends = np.append(ends, len(y))

    rois = []
    for s, e in zip(starts, ends):
        if (e - s) < min_width:
            continue
        s_padded = max(0, s - padding)
        e_padded = min(len(y), e + padding)
        rois.append((s_padded, e_padded))
    return rois


# =====================================================================
# 模块 3: IAGF 核心迭代引擎
# =====================================================================

def iagf_emg_main(x, y, base_noise_limit, window_pts=7, max_iter=5, dynamic_c=300):
    current_params = estimate_peaks(x, y, window_pts, base_noise_limit)
    if not current_params:
        return None, None, None

    iteration = 0
    fitted_y = np.zeros_like(y)

    # 设定弹性容差：允许 tau 在理论值上下波动 20%
    # 如果你的公式偏差较大，可以把这里调高到 0.3 (30%)
    tau_tolerance = 0.20

    while iteration < max_iter:
        num_peaks = len(current_params) // 4

        # 【修改 2】：为每一个峰动态构建物理边界
        low_bounds = []
        high_bounds = []

        for i in range(num_peaks):
            mu_g = current_params[i * 4 + 1]  # 提取当前峰的 m/z
            tau_ref = get_phys_tau(mu_g)  # 计算基准 tau

            # 计算边界
            tau_min = tau_ref * (1 - tau_tolerance)
            tau_max = tau_ref * (1 + tau_tolerance)

            # [A, mu, sigma, tau]
            low_bounds.extend([0, x[0], 0.005, tau_min])
            high_bounds.extend([np.inf, x[-1], 0.5, tau_max])

        try:
            popt, _ = curve_fit(multi_emg_model, x, y, p0=current_params,
                                bounds=(low_bounds, high_bounds), maxfev=5000)
            current_params = popt.tolist()
            fitted_y = multi_emg_model(x, *current_params)
        except Exception as e:
            print(f"    [警告] 局部拟合未能收敛: {e}")
            break

        residuals = y - fitted_y
        smooth_res = gaussian_filter1d(residuals, sigma=1.2)

        rms = np.sqrt(np.mean(residuals ** 2))
        dynamic_threshold = base_noise_limit + (np.max(fitted_y) / dynamic_c)

        if rms < dynamic_threshold:
            break

        new_candidate_params = estimate_peaks(x, smooth_res, window_pts, dynamic_threshold * 1.2)
        if not new_candidate_params:
            break

        current_params.extend(new_candidate_params)
        iteration += 1

    return current_params, fitted_y, residuals


# =====================================================================
# 模块 4: 一键式总控程序
# =====================================================================

def run_full_automation(x_all, y_all, plot_results):
    print(">>> 启动 IAGF-EMG 全自动解析管线...")
    base_noise = get_smart_baseline(x_all, y_all, start_mz=80, end_mz=85)
    print(f"[*] 环境基线测定完毕: {base_noise:.4f}")

    regions = auto_slice_islands(x_all, y_all, threshold=base_noise, padding=20)
    print(f"[*] 共探测到 {len(regions)} 个有效信号岛屿，准备逐一攻破。")

    final_results = []

    for i, (s_idx, e_idx) in enumerate(regions):
        x_seg = x_all[s_idx:e_idx]
        y_seg = y_all[s_idx:e_idx]

        if np.max(y_seg) < base_noise * 1.5:
            continue

        print(f"  -> 正在处理第 {i + 1}/{len(regions)} 区间 (m/z {x_seg[0]:.2f} - {x_seg[-1]:.2f})")
        params, fit_y, res = iagf_emg_main(x_seg, y_seg, base_noise, window_pts=7)

        if params:
            final_results.append({
                'mz_start': x_seg[0],
                'mz_end': x_seg[-1],
                'params': params,
                'x_data': x_seg,
                'y_data': y_seg,
                'fit_y': fit_y,
                'residuals': res
            })

    print(f">>> 解析完成！成功提取 {len(final_results)} 个区域的化学特征。")

    if plot_results and final_results:
        sorted_results = sorted(final_results, key=lambda d: len(d['params']), reverse=True)
        plots_to_show = min(3, len(sorted_results))

        plt.figure(figsize=(12, 4 * plots_to_show))
        for i in range(plots_to_show):
            res_dict = sorted_results[i]
            plt.subplot(plots_to_show, 1, i + 1)
            plt.plot(res_dict['x_data'], res_dict['y_data'], 'k.', label='Raw Data', alpha=0.5)
            plt.plot(res_dict['x_data'], res_dict['fit_y'], 'r-', linewidth=2, label='Cumulative Fit')
            plt.plot(res_dict['x_data'], res_dict['residuals'], 'g--', label='Residuals', alpha=0.7)

            p = res_dict['params']
            for j in range(0, len(p), 4):
                single_peak = emg_model(res_dict['x_data'], p[j], p[j + 1], p[j + 2], p[j + 3])
                if j == 0:
                    plt.plot(res_dict['x_data'], single_peak, 'b-', alpha=0.3, label='Individual Components')
                else:
                    plt.plot(res_dict['x_data'], single_peak, 'b-', alpha=0.3)

            plt.title(f"Complex Envelope Deconvolution: m/z {res_dict['mz_start']:.2f} - {res_dict['mz_end']:.2f}")
            plt.legend()
            plt.tight_layout()
        plt.show()

    return final_results


def extract_stick_spectrum(final_results, output_path):
    sticks = []
    for res in final_results:
        p = res['params']
        for i in range(0, len(p), 4):
            area = p[i]
            mz_centroid = p[i + 1]
            sticks.append({
                'mz': mz_centroid,  # 【修复 Bug】：统一键名
                'area': area})

    df_sticks = pd.DataFrame(sticks)
    df_sticks = df_sticks.sort_values(by='mz')

    df_sticks['mz'] = df_sticks['mz'].map(lambda x: f"{x:.5f}")
    df_sticks['area'] = df_sticks['area'].map(lambda x: f"{x:.2f}")

    df_sticks.to_csv(output_path, sep='\t', index=False, header=False)

    print(f">>> 棒图数据已保存至: {output_path}")
    print(f">>> 共提取特征峰数量: {len(df_sticks)}")


if __name__ == "__main__":
    sim_mz = np.linspace(80, 100, 1360)

    # 模拟时采用接近你公式的 tau 值
    sim_y = emg_model(sim_mz, A=10000, mu=88.1, sigma=0.04, tau=0.032) + \
            emg_model(sim_mz, A=6000, mu=88.28, sigma=0.05, tau=0.032) + \
            emg_model(sim_mz, A=3000, mu=88.45, sigma=0.04, tau=0.032)

    sim_y += np.random.normal(0, 20, len(sim_mz))

    extracted_features = run_full_automation(sim_mz, sim_y, plot_results=True)

    # 测试棒图导出
    # extract_stick_spectrum(extracted_features, 'test_sticks.txt')