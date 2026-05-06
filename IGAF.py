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
# 模块 1: 数学物理模型
# =====================================================================

def emg_model(x, A, mu, sigma, tau):
    """
    指数修饰高斯模型 (Exponentially Modified Gaussian)
    吸收 VUV-PI 带来的拖尾效应，防止残差误判。
    """
    # 限制 tau 和 sigma 为正数，防止计算崩溃
    tau = max(tau, 1e-6)
    sigma = max(sigma, 1e-6)

    # 指数项防溢出保护
    term1 = (sigma ** 2 / (2 * tau ** 2)) - ((x - mu) / tau)
    term1 = np.clip(term1, -np.inf, 700)

    # erfc 项
    term2 = (sigma / (np.sqrt(2) * tau)) - ((x - mu) / (np.sqrt(2) * sigma))

    return (A / (2 * tau)) * np.exp(term1) * erfc(term2)


def multi_emg_model(x, *params):
    """动态叠加模型 (供全局优化器调用)"""
    y = np.zeros_like(x)
    for i in range(0, len(params), 4):
        y += emg_model(x, params[i], params[i + 1], params[i + 2], params[i + 3])
    return y


# =====================================================================
# 模块 2: 信号预处理与特征提取
# =====================================================================

def get_smart_baseline(x, y, start_mz, end_mz):
    """寻找物理空白区计算 3-sigma 噪声门槛"""
    mask = (x >= start_mz) & (x <= end_mz)
    noise_region = y[mask]
    if len(noise_region) < 10:
        noise_region = y[:500]  # 退避策略：取前 500 个点
    return np.mean(noise_region) + 3 * np.std(noise_region)


def estimate_peaks(x, y, dist, height_th):
    """
    核心寻峰器：从原始信号或平滑残差中估算初始参数
    dist: 窗口点数 (针对 68点/u 的密度，建议 5-8)
    """
    peaks, _ = find_peaks(y, distance=dist, height=height_th)

    guesses = []
    for p in peaks:
        # 初始宽度预估 (0.04u) 和拖尾预估 (0.05u)
        sigma_guess = 0.04
        tau_guess = 0.05
        # 初始面积估算系数
        A_init = y[p] * (sigma_guess + tau_guess) * 2.0
        guesses.extend([A_init, x[p], sigma_guess, tau_guess])
    return guesses

def auto_slice_islands(x, y, threshold, min_width=5, padding=20):
    """
    全自动切片：将全谱分割为多个独立的“信号岛屿” (ROI)
    padding: 保留边缘缓冲带，确保重叠包络线的拖尾不被截断
    """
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
        # 添加安全缓冲带
        s_padded = max(0, s - padding)
        e_padded = min(len(y), e + padding)
        rois.append((s_padded, e_padded))

    return rois

# =====================================================================
# 模块 3: IAGF 核心迭代引擎
# =====================================================================

def iagf_emg_main(x, y, base_noise_limit, window_pts=7, max_iter=5, dynamic_c=300):
    """局部自适应拟合核心逻辑"""
    # 步骤 A: 获取第一批“显性峰”
    current_params = estimate_peaks(x, y, window_pts, base_noise_limit)
    if not current_params:
        return None, None, None

    iteration = 0
    fitted_y = np.zeros_like(y)

    while iteration < max_iter:
        num_peaks = len(current_params) // 4
        # 参数边界限制 [A, mu, sigma, tau]
        low_bounds = [0, x[0], 0.005, 0.005] * num_peaks
        high_bounds = [np.inf, x[-1], 0.5, 0.5] * num_peaks

        try:
            # 步骤 B & D: 全局自适应优化 (LM 方法)
            popt, _ = curve_fit(multi_emg_model, x, y, p0=current_params,
                                bounds=(low_bounds, high_bounds), maxfev=5000)
            current_params = popt.tolist()
            fitted_y = multi_emg_model(x, *current_params)
        except Exception as e:
            print(f"    [警告] 局部拟合未能收敛: {e}")
            break

        # 计算残差并施加高斯平滑 (抵抗高频电子噪声)
        residuals = y - fitted_y
        smooth_res = gaussian_filter1d(residuals, sigma=1.2)

        # 动态误差阈值评估 (应对大动态范围)
        rms = np.sqrt(np.mean(residuals ** 2))
        dynamic_threshold = base_noise_limit + (np.max(fitted_y) / dynamic_c)

        if rms < dynamic_threshold:
            break

        # 步骤 C: 从平滑残差中挖掘“隐性峰”
        new_candidate_params = estimate_peaks(x, smooth_res, window_pts, dynamic_threshold * 1.2)

        if not new_candidate_params:
            break

        current_params.extend(new_candidate_params)
        iteration += 1

    return current_params, fitted_y, residuals


# =====================================================================
# 模块 4: 一键式总控程序
# =====================================================================

def run_full_automation(x_all, y_all, plot_results=True):
    """
    全自动处理管线：输入全谱数据，输出所有解析后的特征峰。
    """
    print(">>> 启动 IAGF-EMG 全自动解析管线...")

    # 1. 评估环境背景
    base_noise = get_smart_baseline(x_all, y_all, start_mz=80, end_mz=85)
    print(f"[*] 环境基线测定完毕: {base_noise:.4f}")

    # 2. 探测信号岛屿
    regions = auto_slice_islands(x_all, y_all, threshold=base_noise, padding=20)
    print(f"[*] 共探测到 {len(regions)} 个有效信号岛屿，准备逐一攻破。")

    final_results = []

    # 3. 分段执行深度解析
    for i, (s_idx, e_idx) in enumerate(regions):
        x_seg = x_all[s_idx:e_idx]
        y_seg = y_all[s_idx:e_idx]

        # 二次过滤极弱信号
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

    # 4. 可选的可视化校验 (绘制前 3 个最复杂的区域)
    if plot_results and final_results:
        # 按找到的峰数量对结果进行排序，挑出最“复杂”的区域展示
        sorted_results = sorted(final_results, key=lambda d: len(d['params']), reverse=True)
        plots_to_show = min(3, len(sorted_results))

        plt.figure(figsize=(12, 4 * plots_to_show))
        for i in range(plots_to_show):
            res_dict = sorted_results[i]
            plt.subplot(plots_to_show, 1, i + 1)
            plt.plot(res_dict['x_data'], res_dict['y_data'], 'k.', label='Raw Data', alpha=0.5)
            plt.plot(res_dict['x_data'], res_dict['fit_y'], 'r-', linewidth=2, label='Cumulative Fit')
            plt.plot(res_dict['x_data'], res_dict['residuals'], 'g--', label='Residuals', alpha=0.7)

            # 画出各个拆解出来的单峰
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


def extract_stick_spectrum(final_results,output_path):
    """
    将拟合结果转化为 (m/z, Intensity) 的棒图数据
    """
    sticks = []
    for res in final_results:
        p = res['params']
        for i in range(0, len(p), 4):
            area = p[i]  # 面积 A
            mz_centroid = p[i + 1]  # 质心 mu
            sticks.append({
                'm/z': mz_centroid,
                'area': area})
    df_sticks = pd.DataFrame(sticks)

    # 排序：按 m/z 从小到大排列，这是质谱数据的标准做法
    df_sticks = df_sticks.sort_values(by='mz')

    # 【格式化】：m/z 保留 5 位小数
    # 面积 Area 通常数值较大，可以根据需要保留整数或小数，这里保留 2 位
    df_sticks['mz'] = df_sticks['mz'].map(lambda x: f"{x:.5f}")
    df_sticks['area'] = df_sticks['area'].map(lambda x: f"{x:.2f}")

    #  保存为 TXT
    # header=False 表示不保存表头，sep='\t' 表示制表符分隔
    df_sticks.to_csv(output_path, sep='\t', index=False, header=False)

    print(f">>> 棒图数据已保存至: {output_path}")
    print(f">>> 共提取特征峰数量: {len(df_sticks)}")

# =====================================================================
# 如何调用此代码？ (使用示例)
# =====================================================================

    # 1. 在这里加载你的导出数据 (通常是 txt 或 csv)
    # 假设你已经将其读取为一维 NumPy 数组 mz_array 和 intensity_array
    # data = np.loadtxt("your_spectrum_data.txt")
    # mz_array = data[:, 0]
    # intensity_array = data[:, 1]
if __name__ == "__main__":
    # 1. 模拟 68 点/u 的高密度数据
    sim_mz = np.linspace(80, 100, 1360)  # 扩大范围到 20u，让它有空白区

    # 生成三个重叠的“圆脑袋” (在 88 附近)
    sim_y = emg_model(sim_mz, A=10000, mu=88.1, sigma=0.04, tau=0.06) + \
            emg_model(sim_mz, A=6000, mu=88.28, sigma=0.05, tau=0.08) + \
            emg_model(sim_mz, A=3000, mu=88.45, sigma=0.04, tau=0.05)

    # 加入真实的随机噪声 (sigma=5)
    sim_y += np.random.normal(0, 20, len(sim_mz))

    # 2. 调用自动化管线
    # 【核心修改点】：指定空白区为 80-85，避开 88 附近的信号峰
    extracted_features = run_full_automation(sim_mz, sim_y, plot_results=True)

    # 如果你想强制给一个低阈值跑测试，也可以直接这样调：
    # 比如手动设底噪为 20
    # regions = auto_slice_islands(sim_mz, sim_y, threshold=20)

