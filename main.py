import pandas as pd
import numpy as np
import io
import ms_deisotope
from ms_deisotope import deconvolution
from ms_deisotope.averagine import Averagine

#simple_peak = ms_deisotope.peak_set.simple_peak

# --- 1. 校准公式 ---
def calibrate_mz(A):
    # return (0.0000000000005019886136840*A**2 +
    #         0.0000038920741323117921367*A +
    #         7.9133296909788146678010889)
    return (0.0000000000004993375829815*A*A + 0.0000039464491422728257015*A + 7.6326676063165805885546433)
# 处理初始质谱数据，进行切片
def process_single_block(data_list, block_id):
    """处理提取出的单组数据块"""
    if not data_list:
        return None

    # 转换成 DataFrame 并校准
    df_raw = pd.DataFrame(data_list, columns=['channel', 'intensity'])
    # 根据当前数据的范围，生成完整的 1024 整数倍序列
    # 确定序列的起点和终点
    start_val = 0
    stop_val = int(df_raw['channel'].max())
    step = 1024

    # 生成从 start 到 stop，步长为 1024 的完整数组
    # np.arange(start, stop + step, step) 确保包含了最大值
    full_channels = np.arange(start_val, stop_val + step, step)
    df_template = pd.DataFrame({'channel': full_channels})

    # 对齐数据：将原始强度匹配到完整序列上，缺失的填 0
    df = pd.merge(df_template, df_raw, on='channel', how='left').fillna(0)
    df['mz'] = calibrate_mz(df['channel']).round(5)

    # # 构建 ms-deisotope 对象
    # peaks = [simple_peak(mz, inten) for mz, inten in zip(df['mz'], df['intensity'])]
    # peaks.sort(key=lambda x:x.mz)
    # baijiu_averagine = Averagine({
    #     "C": 1.0,
    #     "H": 2.0,
    #     "O": 0.5
    # })
    # # 执行解卷积
    # deconvoluted_peaks, _ = deconvolution.deconvolute_peaks(
    #     peaks,
    #     averagine=baijiu_averagine,
    #     charge_range=(1, 1),
    #     error_tolerance = 1e-4,  # 100 ppm
    #     convergence_strategy = 'all',
    #     truncate_after = 0.95
    # )
    #
    # threshold = 500

    results = [
        {"group_id": block_id, "mz": mz, "intensity": inten}
        for mz, inten in zip(df['mz'], df['intensity'])
        # if p.intensity > threshold
    ]
    return results

#  处理成m/z,intensity1 ..的txt模式
def convert_csv(file_path,output_path):
    all_results = []
    current_block_data = []
    block_count = 0

    with open(file_path, 'r', encoding='gbk', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            # 识别新组的开始（根据 CSV 的特征，新组通常以 "保存刷新数据" 开头）
            if "保存刷新数据" in line:
                # 如果当前已经存了数据，先处理上一组
                if current_block_data:
                    res = process_single_block(current_block_data, block_count)
                    if res: all_results.extend(res)
                    block_count += 1
                    current_block_data = []
                continue

            # 跳过其他非数据行（如 ID, length, CH1 等）
            if "CH1" in line or "ID:" in line or "length" in line:
                continue

            # 尝试解析数据行 (A, Intensity)
            try:
                parts = line.split(',')
                if len(parts) == 2:
                    a_val = float(parts[0])
                    inten_val = float(parts[1])
                    current_block_data.append((a_val, inten_val))
            except ValueError:
                continue  # 如果不是数字，直接跳过

    # 处理最后一组数据
    if current_block_data:
        res = process_single_block(current_block_data, block_count)
        if res: all_results.extend(res)

    # --- 保存所有结果 ---
    # output_df = pd.DataFrame(all_results)
    # --- 矩阵化处理 (长格式转宽格式) ---
    if all_results:
        df_long = pd.DataFrame(all_results)

        # 使用 pivot 进行旋转
        # index='mz' 表示第一列（纵轴）是 m/z
        # columns='group_id' 表示横轴是不同的组别
        # values='intensity' 表示中间填充的是强度
        df_wide = df_long.pivot(index='mz', columns='group_id', values='intensity')

        # 【关键】：如果某些组在某个 m/z 点没有数据，填充为 0
        df_wide = df_wide.fillna(0)
        df_wide = df_wide.astype(int)
        # 排序：确保 m/z 是按从小到大排列的
        df_wide = df_wide.sort_index()

        # 修改列名：让它看起来更直观，比如 Group_0, Group_1...
        df_wide.columns = [f'Group_{int(col)}' for col in df_wide.columns]

        # 给索引列起个名字
        df_wide.index.name = 'm/z'

        # ---  保存结果 ---
        # 保存为 CSV
        # df_wide.to_csv('convert_data/jxb_matrix.csv')

        # 保存为 TXT (制表符分隔)
        df_wide.to_csv(f'{output_path}', sep='\t')

        print(f"处理完成！矩阵形状: {df_wide.shape} (m/z行数 x 样本列数)")
    print(f"处理完成！共识别到 {block_count + 1} 组数据，结果已保存至{output_path}")


def get_noise_profile_from_txt(back_txt_path):
    """
    专门解析 back.txt 这种矩阵格式，返回 {m/z: 平均噪声} 的映射
    """
    # 读取 txt，使用制表符分隔，没有表头
    df_back = pd.read_csv(back_txt_path, sep='\t', header=None)

    # 第一列是 Channel (ToF)
    channels = df_back[0]

    # 后面所有列是不同组的强度，计算行平均值
    # .iloc[:, 1:] 表示取从第二列到最后一列
    avg_noise = df_back.iloc[:, 1:].mean(axis=1)

    # 转换 m/z 并保留 5 位小数对齐
    mz_axis = calibrate_mz(channels).round(5)

    # 返回一个以 m/z 为索引的 Series，方便后续对齐
    return pd.Series(avg_noise.values, index=mz_axis)
#  扣除平均噪声背景
def deduct_back(file_path,noise_series,file_back_path,output_path):
    # 1. 加载数据 (index_col=0 确保 m/z 自动对齐)
    sample_df = pd.read_csv(f'{file_path}', sep='\t', index_col=0)
    #noise_df = pd.read_csv(f'{file_back_path}', sep='\t', index_col=0)

    # 2. 计算噪声的平均值 (按行求平均)
    # axis=1 表示横向对每一行进行平均，得到一个代表平均噪声的向量
    #noise_avg = noise_df.mean(axis=1)

    # 3. 执行背景扣除
    # .sub 指减法，axis=0 确保对齐的是索引 m/z
    corrected_df = sample_df.sub(noise_series, axis=0)

    # 4. 后处理：去除负值
    corrected_df = corrected_df.clip(lower=0)

    # 5. 保存结果
    corrected_df.to_csv(f'{output_path}', sep='\t', index=True)

    print(f"背景平均值扣除完成！")
    print(f"处理后的矩阵形状: {corrected_df.shape}")

if __name__ == '__main__':
    # --- 主解析逻辑 ---
    # file_path = 'initial_data/jxb.csv'  # 质谱数据集
    # output_path = 'convert_data/jxb.txt'  # 处理后未减去背景数据集
    # convert_csv(file_path,output_path)
    # file_back_path = 'initial_data/jxb_back.csv'  # 背景数据集
    # output_back_path = 'convert_data/jxb_back.txt'  # 处理后背景数据集
    # convert_csv(file_back_path,output_back_path)
    # deduct_path = 'convert_data/jxb_deduct_back.txt'  # 扣除背景数据集
    # deduct_back(output_path,output_back_path,deduct_path)
    file_path = 'PAMS_standard/100ppb.csv'  # 质谱数据集
    output_path = 'convert_data/100ppb.txt'  # 处理后未减去背景数据集
    convert_csv(file_path, output_path)
    file_back_path = 'PAMS_standard/back.txt'  # 背景数据集
    deduct_path = 'convert_data/100ppb_deduct_back.txt'  # 扣除背景数据集
    noise_series = get_noise_profile_from_txt(file_back_path)
    output_back_path=''
    deduct_back(output_path, noise_series,output_back_path, deduct_path)


