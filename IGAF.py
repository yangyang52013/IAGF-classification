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
    """
    终极防弹版 EMG 模型：彻底免疫 NaN 和 inf 崩溃
    """
    tau = max(float(tau), 1e-6)
    sigma = max(float(sigma), 1e-6)

    term1 = (sigma ** 2 / (2 * tau ** 2)) - ((x - mu) / tau)
    term2 = (sigma / (np.sqrt(2) * tau)) - ((x - mu) / (np.sqrt(2) * sigma))

    term1 = np.clip(term1, -700, 250)
    term2 = np.clip(term2, -700, 700)

    y_calc = (A / (2 * tau)) * np.exp(term1) * erfc(term2)
    y_safe = np.nan_to_num(y_calc, nan=0.0, posinf=1e8, neginf=0.0)

    return y_safe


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
        tau_guess = get_phys_tau(mz_val)
        A_init = y[p] * (sigma_guess + tau_guess) * 2.0
        guesses.extend([A_init, mz_val, sigma_guess, tau_guess])
    return guesses


# 【新增逻辑】：合并相交岛屿
def merge_intersecting_islands(islands):
    """合并有重叠或相交的岛屿区间"""
    if not islands:
        return []

    # 按起始位置排序
    islands.sort(key=lambda x: x[0])
    merged = [list(islands[0])]

    for current_start, current_end in islands[1:]:
        last_merged_end = merged[-1][1]

        # 如果当前岛屿起点在上一个岛屿终点内部或紧挨着，则合并
        if current_start <= last_merged_end:
            merged[-1][1] = max(last_merged_end, current_end)
        else:
            merged.append([current_start, current_end])

    return [tuple(island) for island in merged]


def auto_slice_islands(x, y, threshold, min_width=2, padding=20):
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

    # 【应用新增逻辑】：在返回前，彻底清除重叠区域
    clean_rois = merge_intersecting_islands(rois)
    return clean_rois


# =====================================================================
# 模块 3: IAGF 核心迭代引擎
# =====================================================================

def iagf_emg_main(x, y, base_noise_limit, window_pts=7, max_iter=5):
    initial_threshold = max(base_noise_limit * 2, np.max(y) * 0.05)
    current_params = estimate_peaks(x, y, window_pts, initial_threshold)

    if not current_params:
        return None, None, None

    min_x = float(np.min(x))
    max_x = float(np.max(x))
    iteration = 0
    fitted_y = np.zeros_like(y)
    tau_tolerance = 0.20

    while iteration < max_iter:
        num_peaks = len(current_params) // 4
        low_bounds = []
        high_bounds = []

        for i in range(num_peaks):
            mu_g = float(current_params[i * 4 + 1])
            tau_ref = float(get_phys_tau(mu_g))

            tau_min = tau_ref * (1 - tau_tolerance)
            tau_max = tau_ref * (1 + tau_tolerance)

            sigma_nominal = mu_g * 0.00024
            sigma_min = max(0.003, sigma_nominal * 0.3)
            sigma_max = min(0.3, sigma_nominal * 5.0)

            low_bounds.extend([0, min_x, float(sigma_min), float(tau_min)])
            high_bounds.extend([np.inf, max_x, float(sigma_max), float(tau_max)])

        np_low = np.array(low_bounds)
        np_high = np.array(high_bounds)
        eps = 1e-6
        safe_low = np_low + eps
        safe_high = np_high - eps
        safe_high = np.maximum(safe_low, safe_high)

        p0_safe = np.clip(current_params, safe_low, safe_high).tolist()

        try:
            popt, _ = curve_fit(multi_emg_model, x, y, p0=p0_safe,
                                bounds=(low_bounds, high_bounds),
                                maxfev=10000)

            current_params = popt.tolist()
            fitted_y = multi_emg_model(x, *current_params)
            residuals = y - fitted_y

        except Exception as e:
            print(f"    [警告] 局部拟合未能收敛 ({e})。已启用降级保护，保留上一轮最佳参数。")
            current_params = p0_safe
            fitted_y = multi_emg_model(x, *current_params)
            residuals = y - fitted_y
            break

        smooth_res = gaussian_filter1d(residuals, sigma=1.2)
        rms = np.sqrt(np.mean(residuals ** 2))
        dynamic_threshold = base_noise_limit * 3 + np.max(fitted_y) * 0.02

        if rms < dynamic_threshold:
            break

        new_candidates = estimate_peaks(x, smooth_res, window_pts, dynamic_threshold * 1.2)
        if not new_candidates:
            break

        current_params.extend(new_candidates)
        iteration += 1

    return current_params, fitted_y, residuals


# =====================================================================
# 模块 4: 一键式总控程序
# =====================================================================

def run_full_automation(x_all, y_all, plot_results):
    print(">>> 启动 IAGF-EMG 全自动解析管线...")
    base_noise = get_smart_baseline(x_all, y_all, start_mz=8, end_mz=20)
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

        # 【应用新增逻辑】：安全调用拆包，防御 NoneType 崩溃
        fit_result = iagf_emg_main(x_seg, y_seg, base_noise, window_pts=7)

        if fit_result is None:
            continue
        if isinstance(fit_result, tuple) and fit_result[0] is None:
            continue

        params, fit_y, res = fit_result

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
                'mz': mz_centroid,
                'area': area})

    df_sticks = pd.DataFrame(sticks)
    if not df_sticks.empty:
        df_sticks = df_sticks.sort_values(by='mz')
        df_sticks['mz'] = df_sticks['mz'].map(lambda x: f"{x:.5f}")
        df_sticks['area'] = df_sticks['area'].map(lambda x: f"{x:.2f}")
        df_sticks.to_csv(output_path, sep='\t', index=False, header=False)
        print(f">>> 棒图数据已保存至: {output_path}")
        print(f">>> 共提取特征峰数量: {len(df_sticks)}")
    else:
        print(">>> 提取结果为空，未生成棒图文件。")


if __name__ == "__main__":
    file_path = 'convert_data/10ppb_deduct_back.txt'

    sim_mz = np.linspace(80, 100, 1360)

    # 模拟时采用接近你公式的 tau 值

    sim_y = emg_model(sim_mz, A=10000, mu=88.1, sigma=0.04, tau=0.032) + \
            emg_model(sim_mz, A=6000, mu=88.28, sigma=0.05, tau=0.032) + \
            emg_model(sim_mz, A=3000, mu=88.45, sigma=0.04, tau=0.032)



    sim_y += np.random.normal(0, 20, len(sim_mz))



    extracted_features = run_full_automation(sim_mz, sim_y, plot_results=True)
    # # 增加异常处理防止读取报错
    # try:
    #     df = pd.read_csv(file_path, sep='\t', index_col=0)
    #     x_all = df.index.values.astype(float)
    #     y_first_group = df.iloc[:, 0].values.astype(float)
    #
    #     x_input = x_all.flatten()
    #     y_input = y_first_group.flatten()
    #     y_input = np.nan_to_num(y_input, nan=0.0, posinf=np.max(y_input), neginf=0.0)
    #
    #     print(f"成功加载数据！")
    #     print(f"m/z 范围: {x_all[0]:.5f} - {x_all[-1]:.5f}")
    #     print(f"正在处理的列名: {df.columns[0]}")
    #     print(f"数据点数: {len(x_all)}")
    #
    #     extracted_features = run_full_automation(x_input, y_input, plot_results=True)
    #     extract_stick_spectrum(extracted_features, 'spectrometry_bar_data/test_10ppb.txt')
    # except FileNotFoundError:
    #     print(f"找不到文件: {file_path}，请确认路径正确。")