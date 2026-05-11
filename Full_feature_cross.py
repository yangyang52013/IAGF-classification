import pandas as pd
import numpy as np
from itertools import combinations
from sklearn.feature_selection import VarianceThreshold


def build_comprehensive_feature_matrix(relative_df, variance_threshold=1e-4):
    """
    根据相对面积矩阵，构建包含“相对面积 + 所有峰比值”的综合特征矩阵，并剔除极度稳定的无用特征。

    :param relative_df: 已经经过频率过滤和 TIC 归一化的相对面积 DataFrame
    :param variance_threshold: 方差剔除阈值 (低于此方差的特征列将被直接删除)
    :return: 最终用于分类训练的终极特征矩阵
    """
    print(">>> 开始构建全维度综合特征矩阵...")

    # 1. 获取所有有效的峰列名
    peak_cols = relative_df.columns.tolist()
    num_peaks = len(peak_cols)
    print(f"[*] 输入的基础特征(有效峰)数量: {num_peaks}")

    # 2. 暴力生成所有两两比值 (Feature Crossing)
    ratio_dict = {}
    eps = 1e-6  # 【关键防御】：防止某个单元格为 0 导致除以 0 报错或生成 Inf

    for peak1, peak2 in combinations(peak_cols, 2):
        # 计算 peak1 / peak2
        ratio_name = f"Ratio_{peak1}_to_{peak2}"
        ratio_dict[ratio_name] = relative_df[peak1] / (relative_df[peak2] + eps)

    # 将字典转化为 DataFrame
    ratio_df = pd.DataFrame(ratio_dict)
    num_ratios = ratio_df.shape[1]
    print(f"[*] 交叉生成的比值特征数量: {num_ratios}")

    # 3. 合并基础特征与比值特征
    combined_df = pd.concat([relative_df, ratio_df], axis=1)
    print(f"[*] 合并后总特征维度 (未过滤): {combined_df.shape[1]}")

    # 4. 【核心降维】：剔除在所有样本中极度稳定（方差极小）的特征
    # 初始化方差阈值选择器
    selector = VarianceThreshold(threshold=variance_threshold)

    # 拟合数据，筛选方差大于 threshold 的列
    # 注意：fit_transform 返回的是 numpy 数组，我们需要将其还原回 DataFrame 并保留原来的列名
    selector.fit(combined_df)

    # 获取保留下来的列名布尔索引
    retained_mask = selector.get_support()
    retained_cols = combined_df.columns[retained_mask]

    # 生成最终的过滤后矩阵
    final_df = combined_df[retained_cols]

    dropped_count = combined_df.shape[1] - final_df.shape[1]
    print(f"[*] 方差阈值过滤完成！(阈值={variance_threshold})")
    print(f"  -> 剔除了 {dropped_count} 个极度稳定的无用特征。")
    print(f">>> 最终进入分类模型的黄金特征维度: {final_df.shape[1]}")

    return final_df

# ================= 使用示例 =================
# 假设 relative_df 是你上一步生成的相对面积矩阵 (比如有 20 行样本，50 列特征)
# final_X_matrix = build_comprehensive_feature_matrix(relative_df, variance_threshold=0.0001)
# print(final_X_matrix.head())