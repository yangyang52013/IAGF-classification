"""
Differential Correlation Network Analysis for Year Classification
===============================================================

基于差异相关性网络的年份分类方法。

核心思想：
  不同年份之间，质谱峰的"关系结构"发生了重组——某些峰对的相关性
  在陈化过程中显著变化。本方法通过比较不同年份的偏相关网络
  (Graphical Lasso)，识别出"年份敏感边"，并将这些边作为分类特征。

方法论参考：
  - Fukushima (2013) DiffCorr, BMC Bioinformatics
  - McKenzie et al. (2016) DGCA, BMC Systems Biology
  - Jahagirdar & Saccenti (2020) "On the Use of Correlation and MI
    to Build Networks: A Roadmap of Current Metabolomics Approaches"
  - Aitchison (1982) "The Statistical Analysis of Compositional Data"

输入：IGAF 输出的棒图文件 (m/z, area)，每个样本一个文件
输出：差异网络图 + 年份分类结果 + 年份敏感峰对列表
"""

import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from itertools import combinations

from scipy.stats import fisher_exact
from scipy.stats import norm as scipy_norm
from sklearn.covariance import GraphicalLassoCV
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from statsmodels.stats.multitest import multipletests

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import networkx as nx

# ============================================================================
# Phase 0: Data Loading & Peak Alignment
# ============================================================================


def load_stick_spectra_from_dir(data_dir, year_map=None):
    """
    从目录加载所有棒图文件，对齐峰位，构建样本 × 峰矩阵。

    Parameters
    ----------
    data_dir : str
        包含棒图文件的目录。每个文件两列 (m/z, area)，制表符或空格分隔。
    year_map : dict, optional
        {filename: year_label}。若为 None，尝试从文件名中推断年份。
        示例: {'sample1.txt': 2015, 'sample2.txt': 2016}

    Returns
    -------
    area_matrix : pd.DataFrame
        行=样本, 列=对齐后的 m/z, 值=峰面积
    year_labels : np.ndarray
    """
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob('*.txt'))

    if not files:
        raise FileNotFoundError(f"在 {data_dir} 下未找到任何 .txt 文件")

    # 收集所有样本的峰
    all_spectra = {}       # filename -> {mz: area}
    all_mz_set = set()

    for fpath in files:
        try:
            df = pd.read_csv(fpath, sep=r'\s+', header=None, names=['mz', 'area'])
            # 四舍五入 m/z 以对齐同位素峰和仪器微小漂移
            df['mz_rounded'] = df['mz'].round(4)
            df = df.groupby('mz_rounded')['area'].sum().reset_index()
            spectrum = dict(zip(df['mz_rounded'], df['area']))
            all_spectra[fpath.name] = spectrum
            all_mz_set.update(spectrum.keys())
        except Exception as e:
            print(f"  [!] 跳过 {fpath.name}: {e}")

    if not all_spectra:
        raise ValueError("未能成功加载任何棒图数据")

    # 对齐：排序所有唯一 m/z，构建矩阵
    sorted_mz = sorted(all_mz_set)
    sample_names = list(all_spectra.keys())
    n_samples = len(sample_names)
    n_peaks = len(sorted_mz)

    area_matrix = np.zeros((n_samples, n_peaks))
    for i, name in enumerate(sample_names):
        for j, mz in enumerate(sorted_mz):
            area_matrix[i, j] = all_spectra[name].get(mz, 0.0)

    # 解析年份标签
    if year_map is not None:
        year_labels = np.array([year_map[name] for name in sample_names])
    else:
        # 尝试从文件名推断：查找 4 位数字
        import re
        year_labels = []
        for name in sample_names:
            match = re.search(r'(20\d{2})', name)
            if match:
                year_labels.append(int(match.group(1)))
            else:
                raise ValueError(
                    f"无法从文件名 '{name}' 推断年份，请提供 year_map")
        year_labels = np.array(year_labels)

    mz_cols = [f'{mz:.4f}' for mz in sorted_mz]
    area_df = pd.DataFrame(area_matrix, index=sample_names, columns=mz_cols)
    area_df.index.name = 'sample'

    print(f"[Phase 0] 加载完成:")
    print(f"  样本数: {n_samples}")
    print(f"  对齐峰数: {n_peaks}")
    print(f"  年份分布: {dict(zip(*np.unique(year_labels, return_counts=True)))}")

    return area_df, year_labels


def load_from_wide_table(filepath, year_labels):
    """
    从已有的宽表加载数据（备选入口）。

    Parameters
    ----------
    filepath : str
        已对齐的矩阵文件，行=样本, 列=m/z
    year_labels : list or np.ndarray
        每个样本的年份标签

    Returns
    -------
    area_df : pd.DataFrame
    year_labels : np.ndarray
    """
    area_df = pd.read_csv(filepath, sep='\t', index_col=0)
    year_labels = np.array(year_labels)
    print(f"[Phase 0] 从宽表加载: {area_df.shape[0]} 样本, {area_df.shape[1]} 峰")
    return area_df, year_labels


# ============================================================================
# Phase 1: Compositional Data Transformation (clr)
# ============================================================================


def clr_transform(X, eps=1.0):
    """
    Centred log-ratio 变换。

    对成分数据 (compositional data)，信息在于相对关系而非绝对值。
    clr 变换后，任意两个特征的差值等于其 log-ratio，实现了
    "峰间关系" 到欧式空间坐标的映射。

    clr(x_i) = ln(x_i / g(x)),  其中 g(x) 是所有非零峰的几何均值。

    Parameters
    ----------
    X : np.ndarray or pd.DataFrame
        原始面积矩阵 (n_samples, n_features)
    eps : float
        对零值的加法平滑量。质谱数据中缺失峰用正值代替以允许取对数。

    Returns
    -------
    X_clr : 与输入同类型
    """
    if isinstance(X, pd.DataFrame):
        X_arr = X.values.copy()
        is_df = True
        index, columns = X.index, X.columns
    else:
        X_arr = X.copy()
        is_df = False

    # 零替换：缺失峰视为痕量
    X_arr[X_arr < eps] = eps

    # 几何均值（仅对 > eps 的值）
    log_X = np.log(X_arr)
    geo_mean = np.exp(log_X.mean(axis=1))

    X_clr = log_X - np.log(geo_mean)[:, np.newaxis]

    if is_df:
        return pd.DataFrame(X_clr, index=index, columns=columns)
    return X_clr


# ============================================================================
# Phase 2: Differential Network Analysis
# ============================================================================


def _fisher_z(r):
    """Fisher Z 变换"""
    r_clipped = np.clip(r, -0.9999, 0.9999)
    return 0.5 * np.log((1 + r_clipped) / (1 - r_clipped))


def _fisher_z_inverse(z):
    """Fisher Z 逆变换"""
    return np.tanh(z)


def estimate_partial_correlation(X, method='auto'):
    """
    估计偏相关矩阵。

    偏相关 = 控制所有其他变量的线性影响后，两个变量之间的净相关。
    这剔除了间接关联，保留的是"直接关系"。

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
    method : str
        'auto': n >= 2*p → pseudo_inverse; 否则 → graphical_lasso
        'graphical_lasso': 稀疏估计 (n_features >> n_samples 时推荐)
        'pseudo_inverse': 经典精度矩阵求逆 (需 n_samples > n_features)

    Returns
    -------
    partial_corr : np.ndarray, shape (n_features, n_features)
    precision : np.ndarray
    """
    n, p = X.shape

    if method == 'auto':
        method = 'pseudo_inverse' if n >= 2 * p else 'graphical_lasso'

    if method == 'graphical_lasso':
        alpha_grid = np.logspace(-1.8, -0.5, 10)
        model = GraphicalLassoCV(
            alphas=alpha_grid,
            cv=min(5, n),
            max_iter=500,
            tol=1e-4,
            assume_centered=False,
            n_jobs=-1
        )
        model.fit(X)
        precision = model.precision_
        print(f"    Graphical Lasso alpha: {model.alpha_:.4f}")
    else:
        cov = np.cov(X, rowvar=False)
        # 岭正则化协方差以确保可逆
        shrinkage = 0.01
        cov_reg = (1 - shrinkage) * cov + shrinkage * np.trace(cov) / p * np.eye(p)
        precision = np.linalg.inv(cov_reg)

    diag = np.sqrt(np.diag(precision))
    diag[diag < 1e-10] = 1e-10
    D_inv = np.diag(1.0 / diag)
    partial_corr = -D_inv @ precision @ D_inv
    np.fill_diagonal(partial_corr, 0)
    partial_corr = np.clip(partial_corr, -0.9999, 0.9999)

    return partial_corr, precision


def differential_edge_test(partial_corr_list, n_list, alpha=0.05):
    """
    Fisher Z 检验：检测每条边在不同年份组之间的偏相关是否有显著差异。

    对每一条边 (i, j)，进行两两年份组的 Fisher Z 检验。
    如果任一对年份组之间差异显著，该边即为"年份敏感边"。

    Parameters
    ----------
    partial_corr_list : list of np.ndarray
        每个年份组的偏相关矩阵
    n_list : list of int
        每个年份组的样本量
    alpha : float
        显著性阈值（多重检验校正前）

    Returns
    -------
    diff_edges : list of tuples
        [(i, j, year_a, year_b, z_stat, p_value, corr_a, corr_b), ...]
        只包含显著的边
    edge_pvalues : dict
        {(i, j): min_pval_across_all_year_pairs}
    """
    unique_years = sorted(set(range(len(partial_corr_list))))
    year_pairs = list(combinations(unique_years, 2))
    n_features = partial_corr_list[0].shape[0]

    results = []
    edge_min_pval = defaultdict(lambda: 1.0)

    # 只测试上三角
    idx_i, idx_j = np.triu_indices(n_features, k=1)

    for i, j in zip(idx_i, idx_j):
        min_pval_for_edge = 1.0
        best_pair = None

        for ya, yb in year_pairs:
            r_a = partial_corr_list[ya][i, j]
            r_b = partial_corr_list[yb][i, j]

            z_a = _fisher_z(r_a)
            z_b = _fisher_z(r_b)

            n_a, n_b = n_list[ya], n_list[yb]

            # Fisher Z 检验统计量
            se = np.sqrt(1.0 / (n_a - 3) + 1.0 / (n_b - 3))
            if se < 1e-10:
                continue

            z_stat = abs(z_a - z_b) / se
            pval = 2.0 * (1.0 - scipy_norm.cdf(abs(z_stat)))

            if pval < min_pval_for_edge:
                min_pval_for_edge = pval
                best_pair = (ya, yb, z_stat, pval, r_a, r_b)

        edge_min_pval[(i, j)] = min_pval_for_edge

        if best_pair is not None and min_pval_for_edge < alpha:
            ya, yb, z_stat, pval, r_a, r_b = best_pair
            results.append((i, j, ya, yb, z_stat, pval, r_a, r_b))

    print(f"[Phase 2] 差异边初步检测: {len(results)} 条 (原始 p < {alpha})")

    return results, dict(edge_min_pval)


def detect_diff_network(X_clr, year_labels, alpha=0.05, correction_method='fdr_bh'):
    """
    完整差异网络检测流水线。

    1. 按年份分组
    2. 每组独立估计偏相关网络 (Graphical Lasso)
    3. Fisher Z 检验所有边，找出跨年显著差异的边
    4. Benjamini-Hochberg 多重检验校正

    Parameters
    ----------
    X_clr : pd.DataFrame
        clr 变换后的数据 (n_samples, n_features)
    year_labels : np.ndarray
        年份标签，shape (n_samples,)
    alpha : float
        校正后的显著性阈值
    correction_method : str
        'fdr_bh' (Benjamini-Hochberg), 'bonferroni', 或 None

    Returns
    -------
    diff_results : dict
        'partial_corr_by_year': {year: ndarray}
        'significant_edges': [(peak_i_name, peak_j_name, year_a, year_b, z, p, r_a, r_b), ...]
        'adjacency_diff': ndarray (n_features, n_features) 差异邻接矩阵
        'n_by_year': {year: int}
    """
    years = np.unique(year_labels)
    year_to_idx = {y: i for i, y in enumerate(years)}

    partial_corr_list = [None] * len(years)
    n_list = [0] * len(years)

    print(f"\n[Phase 2] 按年份构建偏相关网络:")

    for year in years:
        mask = year_labels == year
        X_year = X_clr.values[mask]
        n = X_year.shape[0]
        idx = year_to_idx[year]

        n_list[idx] = n
        print(f"  年份 {year}: {n} 个样本")

        partial_corr_list[idx], _ = estimate_partial_correlation(
            X_year, method='auto')

    # 检测差异边
    raw_results, edge_min_pval = differential_edge_test(
        partial_corr_list, n_list, alpha=1.0)  # 先宽松筛选

    # 多重检验校正
    if raw_results and correction_method is not None:
        pvals = [r[5] for r in raw_results]
        _, corrected_pvals, _, _ = multipletests(
            pvals, alpha=alpha, method=correction_method)
    else:
        corrected_pvals = [r[5] for r in raw_results]

    # 筛选校正后显著的边
    significant_edges = []
    peak_names = X_clr.columns.tolist()

    for (i, j, ya, yb, z_stat, pval_raw, r_a, r_b), pval_corr in zip(
            raw_results, corrected_pvals):

        if correction_method is not None and pval_corr >= alpha:
            continue
        if correction_method is None and pval_raw >= alpha:
            continue

        significant_edges.append({
            'peak_i': peak_names[i],
            'peak_j': peak_names[j],
            'peak_i_idx': i,
            'peak_j_idx': j,
            'year_a': years[ya],
            'year_b': years[yb],
            'z_statistic': round(z_stat, 4),
            'p_value_raw': f'{pval_raw:.2e}',
            'p_value_corrected': f'{pval_corr:.2e}',
            'corr_year_a': round(r_a, 4),
            'corr_year_b': round(r_b, 4),
            'delta_corr': round(r_b - r_a, 4)
        })

    significant_edges.sort(key=lambda e: abs(e['delta_corr']), reverse=True)

    n_sig = len(significant_edges)
    n_total = len(raw_results)
    print(f"\n  多重检验校正 ({correction_method}):")
    print(f"  校正后显著差异边: {n_sig}/{n_total} "
          f"({100*n_sig/max(n_total,1):.1f}%)")

    if n_sig > 0:
        top = significant_edges[:3]
        for e in top:
            print(f"    {e['peak_i']} <->{e['peak_j']}: "
                  f"Year{e['year_a']} r={e['corr_year_a']}, "
                  f"Year{e['year_b']} r={e['corr_year_b']}, "
                  f"Δ={e['delta_corr']}")

    # 构建差异邻接矩阵
    n_peaks = X_clr.shape[1]
    adjacency_diff = np.zeros((n_peaks, n_peaks))
    for e in significant_edges:
        adjacency_diff[e['peak_i_idx'], e['peak_j_idx']] = abs(e['delta_corr'])
        adjacency_diff[e['peak_j_idx'], e['peak_i_idx']] = abs(e['delta_corr'])

    return {
        'partial_corr_by_year': {
            int(y): partial_corr_list[year_to_idx[y]] for y in years
        },
        'significant_edges': significant_edges,
        'adjacency_diff': adjacency_diff,
        'n_by_year': {int(y): n_list[year_to_idx[y]] for y in years},
        'years': years
    }


# ============================================================================
# Phase 3: Feature Construction & Classification
# ============================================================================


def build_logratio_features(X_raw, significant_edges):
    """
    用差异网络的显著边构建对数比值特征。

    对每条显著边 (peak_i, peak_j)，特征 = ln(peak_i / peak_j)。

    这保证了：
    - 每个特征对应一个"有化学意义"的峰关系
    - 特征数量远小于全量比值
    - 每个特征都通过了统计显著性检验

    Parameters
    ----------
    X_raw : pd.DataFrame
        原始面积矩阵
    significant_edges : list of dict
        Phase 2 输出的显著边列表

    Returns
    -------
    features : pd.DataFrame
        列 = log_ratio 特征，行 = 样本
    """
    eps = 1.0
    feature_dict = {}

    for e in significant_edges:
        pi, pj = e['peak_i'], e['peak_j']
        ratio_name = f"log({pi}/{pj})"
        feature_dict[ratio_name] = np.log(
            (X_raw[pi].values + eps) / (X_raw[pj].values + eps)
        )

    features = pd.DataFrame(feature_dict, index=X_raw.index)
    return features


def classify_with_diff_edges(features, year_labels, cv_folds=5, random_state=42):
    """
    用差异网络特征进行交叉验证分类。

    使用随机森林 (n_estimators=200)，特征已自动标准化。
    """
    X = features.values
    y = year_labels

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1
    )

    _, counts = np.unique(y, return_counts=True)
    min_class_size = min(counts)
    n_splits = max(2, min(cv_folds, min_class_size))
    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    scores = cross_val_score(clf, X_scaled, y, cv=skf, scoring='accuracy')
    print(f"\n[Phase 3] 分类结果:")
    print(f"  特征数: {X.shape[1]}")
    print(f"  {cv_folds}-折 CV 准确率: {scores.mean():.4f} ± {scores.std():.4f}")
    print(f"  各折: {np.round(scores, 4)}")

    # 全量训练以输出特征重要性
    clf.fit(X_scaled, y)
    importances = clf.feature_importances_
    top_idx = np.argsort(importances)[::-1]

    print(f"\n  Top 10 最重要的差异边特征:")
    for rank, idx in enumerate(top_idx[:10], 1):
        print(f"    {rank}. {features.columns[idx]} "
              f"(重要性: {importances[idx]:.4f})")

    return {
        'cv_scores': scores,
        'cv_mean': scores.mean(),
        'cv_std': scores.std(),
        'feature_importances': dict(zip(features.columns, importances)),
        'classifier': clf,
        'scaler': scaler
    }


# ============================================================================
# Phase 4: Visualization
# ============================================================================


def plot_differential_network(diff_results, X_clr, year_labels,
                               top_n_edges=50, figsize=(16, 12),
                               save_path=None):
    """
    绘制差异网络图。

    - 节点大小 = 该峰在各年份组中的平均 clr 值差异 (体现年份变化幅度)
    - 边粗细 = |Δr| (偏相关差异的绝对值)
    - 边颜色 = 红 (正偏相关差) / 蓝 (负偏相关差)
    - 节点颜色 = 该峰的 clr 均值

    Parameters
    ----------
    diff_results : dict
        Phase 2 输出
    X_clr : pd.DataFrame
    year_labels : np.ndarray
    top_n_edges : int
        显示的差异边数量（按 |Δr| 排序）
    figsize : tuple
    save_path : str or None
        保存路径
    """
    edges = diff_results['significant_edges']
    if not edges:
        print("[!] 没有显著差异边可绘制")
        return

    # 取 top N 差异边
    edges_sorted = sorted(edges, key=lambda e: abs(e['delta_corr']), reverse=True)
    edges_plot = edges_sorted[:top_n_edges]

    # 收集涉及的节点
    peak_names_set = set()
    for e in edges_plot:
        peak_names_set.add(e['peak_i'])
        peak_names_set.add(e['peak_j'])
    peak_names = sorted(peak_names_set, key=float)
    name_to_idx = {n: i for i, n in enumerate(peak_names)}

    G = nx.Graph()
    G.add_nodes_from(peak_names)

    for e in edges_plot:
        G.add_edge(e['peak_i'], e['peak_j'],
                   weight=abs(e['delta_corr']),
                   delta=e['delta_corr'],
                   year_a=e['year_a'],
                   year_b=e['year_b'])

    pos = nx.spring_layout(G, k=2.5, seed=42, iterations=50)

    # --- 节点属性 ---
    years = np.unique(year_labels)
    node_clr_means = {}
    for name in peak_names:
        if name in X_clr.columns:
            vals = X_clr[name].values
            node_clr_means[name] = np.mean(vals)
        else:
            node_clr_means[name] = 0.0

    node_sizes = {}
    for name in peak_names:
        if name in X_clr.columns:
            vals_by_year = [X_clr.loc[year_labels == y, name].mean()
                            for y in years]
            node_sizes[name] = max(np.std(vals_by_year) * 80, 400)
        else:
            node_sizes[name] = 400

    clr_vals = [node_clr_means[n] for n in G.nodes()]
    vmin_val = min(clr_vals)
    vmax_val = max(clr_vals)
    vcenter = 0

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor('#f8f8f5')

    # 边
    edge_widths = [G[u][v]['weight'] * 8 for u, v in G.edges()]
    edge_colors = []
    for u, v in G.edges():
        delta = G[u][v]['delta']
        edge_colors.append('#c0392b' if delta > 0 else '#2980b9')

    nx.draw_networkx_edges(
        G, pos, ax=ax,
        width=edge_widths,
        edge_color=edge_colors,
        alpha=0.65,
        style='solid'
    )

    # 节点 (手动映射颜色以兼容旧版 networkx)
    node_colors = []
    for v in clr_vals:
        if v >= vcenter:
            t = min((v - vcenter) / max(vmax_val - vcenter, 0.01), 1.0)
            node_colors.append(plt.cm.RdBu_r(0.5 + 0.5 * t))
        else:
            t = min((vcenter - v) / max(vcenter - vmin_val, 0.01), 1.0)
            node_colors.append(plt.cm.RdBu_r(0.5 - 0.5 * t))

    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_size=[node_sizes[n] for n in G.nodes()],
        node_color=node_colors,
        edgecolors='#333333',
        linewidths=0.8,
        alpha=0.9
    )

    # 标签
    label_pos = {k: (v[0], v[1] + 0.04) for k, v in pos.items()}
    nx.draw_networkx_labels(
        G, label_pos, ax=ax,
        font_size=7,
        font_family='sans-serif',
        font_color='#2c3e50'
    )

    # 颜色条
    norm = mcolors.Normalize(vmin=vmin_val, vmax=vmax_val)
    sm = plt.cm.ScalarMappable(cmap=plt.cm.RdBu_r, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.7, pad=0.02)
    cbar.set_label('Mean clr Value', fontsize=11)

    # 图例
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='#c0392b', lw=2.5,
               label='delta_r > 0 (corr strengthens with year)'),
        Line2D([0], [0], color='#2980b9', lw=2.5,
               label='delta_r < 0 (corr weakens with year)'),
    ]
    ax.legend(handles=legend_elements, loc='upper left',
              fontsize=9, framealpha=0.9)

    ax.set_title(
        f'Differential Correlation Network\n'
        f'{len(edges_plot)} significant edges (|Δr| ranked, top {top_n_edges})',
        fontsize=14, fontweight='bold', pad=20
    )
    ax.axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
        print(f"[Phase 4] 差异网络图已保存至: {save_path}")

    try:
        plt.show(block=False)
        plt.pause(0.1)
    except Exception:
        pass
    return fig


def plot_edge_heatmap(diff_results, X_clr, top_n=30, figsize=(10, 10),
                       save_path=None):
    """
    差异边的热力图：展示每条显著边在各年份组的偏相关值。
    """
    edges = diff_results['significant_edges']
    if not edges:
        print("[!] 没有显著差异边")
        return

    edges_sorted = sorted(edges, key=lambda e: abs(e['delta_corr']), reverse=True)
    edges_plot = edges_sorted[:top_n]

    years = sorted(diff_results['n_by_year'].keys())
    n_edges = len(edges_plot)

    heatmap = np.zeros((n_edges, len(years)))
    edge_labels = []

    for i, e in enumerate(edges_plot):
        pi, pj = e['peak_i'], e['peak_j']
        edge_labels.append(f'{pi}↔{pj}')

        pcorr_map = diff_results['partial_corr_by_year']
        idx_i = X_clr.columns.get_loc(pi)
        idx_j = X_clr.columns.get_loc(pj)

        for j, y in enumerate(years):
            heatmap[i, j] = pcorr_map[y][idx_i, idx_j]

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(heatmap, cmap='RdBu_r', aspect='auto',
                    vmin=-1, vmax=1, interpolation='nearest')

    ax.set_xticks(range(len(years)))
    ax.set_xticklabels([str(y) for y in years], fontsize=10)
    ax.set_yticks(range(n_edges))
    ax.set_yticklabels(edge_labels, fontsize=7)

    ax.set_title(
        f'Partial Correlation of Differential Edges Across Years\n'
        f'(Top {top_n} edges by |Δr|)',
        fontsize=13, fontweight='bold'
    )

    plt.colorbar(im, ax=ax, shrink=0.8, label='Partial Correlation')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"[Phase 4] 热力图已保存至: {save_path}")

    try:
        plt.show(block=False)
        plt.pause(0.1)
    except Exception:
        pass
    return fig


def plot_network_by_year(diff_results, X_clr, year_labels, edge_threshold=0.25,
                          figsize=(18, 6), save_path=None):
    """
    并排展示各年份的偏相关网络对比。
    """
    years = sorted(diff_results['n_by_year'].keys())
    n_years = len(years)

    fig, axes = plt.subplots(1, n_years, figsize=figsize)
    if n_years == 1:
        axes = [axes]

    peak_names = X_clr.columns.tolist()
    n_peaks = len(peak_names)

    for ax_idx, year in enumerate(years):
        pcorr = diff_results['partial_corr_by_year'][year]
        n = diff_results['n_by_year'][year]

        G = nx.Graph()
        G.add_nodes_from(peak_names)

        for i, j in combinations(range(n_peaks), 2):
            r = pcorr[i, j]
            if abs(r) >= edge_threshold:
                G.add_edge(peak_names[i], peak_names[j], weight=abs(r), corr=r)

        node_sizes = []
        for name in peak_names:
            vals = X_clr.loc[year_labels == year, name].values
            node_sizes.append(max(np.mean(vals) * 40 + 300, 200))

        pos = nx.spring_layout(G, k=2.0, seed=42, iterations=50)

        edge_colors = ['#c0392b' if G[u][v]['corr'] > 0 else '#2980b9'
                       for u, v in G.edges()]
        edge_widths = [G[u][v]['weight'] * 5 for u, v in G.edges()]

        nx.draw_networkx_nodes(G, pos, ax=axes[ax_idx],
                               node_size=node_sizes,
                               node_color='#ecf0f1',
                               edgecolors='#333',
                               linewidths=0.6)
        nx.draw_networkx_edges(G, pos, ax=axes[ax_idx],
                               width=edge_widths,
                               edge_color=edge_colors,
                               alpha=0.6)
        nx.draw_networkx_labels(G, pos, ax=axes[ax_idx],
                                font_size=6, font_color='#2c3e50')

        axes[ax_idx].set_title(f'Year {year} (n={n})', fontsize=12,
                               fontweight='bold')
        axes[ax_idx].axis('off')

    fig.suptitle('Partial Correlation Networks by Year\n'
                 f'(|r| ≥ {edge_threshold})',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"[Phase 4] 分年网络图已保存至: {save_path}")

    try:
        plt.show(block=False)
        plt.pause(0.1)
    except Exception:
        pass
    return fig


# ============================================================================
# 主入口: 一键运行
# ============================================================================


def run_full_pipeline(data_dir=None, wide_table_path=None, year_labels=None,
                       year_map=None, correction_method='fdr_bh', alpha=0.05,
                       save_dir=None, skip_plots=False):
    """
    差异网络年份分类全流程。

    Parameters
    ----------
    data_dir : str or None
        棒图文件目录
    wide_table_path : str or None
        备选：已对齐的宽表路径
    year_labels : list or None
        宽表模式下的年份标签
    year_map : dict or None
        棒图模式下的 {filename: year}
    correction_method : str
        'fdr_bh', 'bonferroni', 或 None (不做校正)
    alpha : float
        显著性阈值
    save_dir : str or None
        图片保存目录
    skip_plots : bool
        是否跳过绘图

    Returns
    -------
    results : dict
        包含所有阶段输出的字典
    """
    results = {}

    # ---- Phase 0: 加载 ----
    if data_dir is not None:
        X_raw, y_labels = load_stick_spectra_from_dir(data_dir, year_map)
    elif wide_table_path is not None and year_labels is not None:
        X_raw, y_labels = load_from_wide_table(wide_table_path, year_labels)
    else:
        raise ValueError("请提供 data_dir 或 (wide_table_path + year_labels)")

    results['X_raw'] = X_raw
    results['year_labels'] = y_labels

    # ---- Phase 1: clr 变换 ----
    print("\n[Phase 1] clr 变换...")
    X_clr = clr_transform(X_raw)
    print(f"  clr 矩阵: {X_clr.shape}")
    results['X_clr'] = X_clr

    # ---- Phase 2: 差异网络检测 ----
    print(f"\n{'='*60}")
    print("Phase 2: 差异网络分析")
    print(f"{'='*60}")
    diff_results = detect_diff_network(
        X_clr, y_labels, alpha=alpha, correction_method=correction_method)
    results['diff_results'] = diff_results

    # ---- Phase 3: 分类 ----
    if diff_results['significant_edges']:
        print(f"\n{'='*60}")
        print("Phase 3: 基于差异边的分类")
        print(f"{'='*60}")
        features = build_logratio_features(
            X_raw, diff_results['significant_edges'])
        results['features'] = features

        class_results = classify_with_diff_edges(features, y_labels)
        results['class_results'] = class_results

        # 输出显著边到文件
        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            edge_df = pd.DataFrame(diff_results['significant_edges'])
            edge_path = save_dir / 'significant_edges.csv'
            edge_df.to_csv(edge_path, index=False, encoding='utf-8-sig')
            print(f"\n  显著边列表已保存至: {edge_path}")
    else:
        print("\n[Phase 3] 跳过: 未检测到显著差异边")

    # ---- Phase 4: 可视化 ----
    if not skip_plots and diff_results['significant_edges']:
        print(f"\n{'='*60}")
        print("Phase 4: 可视化")
        print(f"{'='*60}")

        save_kwargs = {}
        if save_dir:
            save_dir = Path(save_dir) if not isinstance(save_dir, Path) else save_dir
            save_dir.mkdir(parents=True, exist_ok=True)

        plot_differential_network(
            diff_results, X_clr, y_labels,
            top_n_edges=min(50, len(diff_results['significant_edges'])),
            save_path=str(save_dir / 'diff_network.png') if save_dir else None
        )

        if len(diff_results['significant_edges']) >= 3:
            plot_edge_heatmap(
                diff_results, X_clr,
                top_n=min(30, len(diff_results['significant_edges'])),
                save_path=str(save_dir / 'edge_heatmap.png') if save_dir else None
            )

        if len(diff_results['years']) <= 4:
            plot_network_by_year(
                diff_results, X_clr, y_labels,
                edge_threshold=0.2,
                save_path=str(save_dir / 'networks_by_year.png') if save_dir else None
            )

    print(f"\n{'='*60}")
    print("全流程完成!")
    print(f"{'='*60}")

    return results


# ============================================================================
# 示例：模拟数据和演示用法
# ============================================================================


def demo_with_synthetic_data():
    """
    用模拟数据演示完整管线。

    模拟 3 个年份的陈化过程，数据由一个共同的基础精度矩阵生成，
    每年在特定边上施加偏相关扰动。样本量大 (n=120/年) 以保证
    差异网络检验有足够统计功效。

    化学场景:
    - Year 2020: 基准年 (新酒)
    - Year 2023: 陈化 3 年, 3 条跨簇边关系漂移
    - Year 2026: 陈化 6 年, 5 条边关系重塑 (包含簇内解耦)
    """
    np.random.seed(42)
    n_samples_per_year = 150
    n_peaks = 6  # 减少峰数以降低多重检验负担 (6→15 edges)
    years = [2020, 2023, 2026]

    mz_values = [56.0, 70.1, 92.1, 104.0, 120.1, 170.1]
    mz_cols = [f'{mz:.1f}' for mz in mz_values]

    clusters = {
        'esters':   [0, 1],       # 56, 70
        'aromatics': [2, 3],      # 92, 104
        'acids':    [4, 5],        # 120, 170
    }

    # ---- 直接构建逐年精度矩阵 (满秩) ----
    # 不使用 clr 投影, 生成后在 Phase 1 中自然会做 clr 变换
    year_precisions = {}
    year_pcorrs = {}

    for year in years:
        # 基础精度矩阵
        theta = np.eye(n_peaks) * 1.2

        # 簇内正偏相关 (强关联)
        theta[0, 1] = theta[1, 0] = -0.55  # esters 内部
        theta[2, 3] = theta[3, 2] = -0.50  # aromatics 内部
        theta[4, 5] = theta[5, 4] = -0.45  # acids 内部

        # 跨簇边 (表示反应路径)
        theta[1, 2] = theta[2, 1] = 0.25   # ester↔aromatic
        theta[1, 4] = theta[4, 1] = 0.20   # ester↔acid
        theta[3, 5] = theta[5, 3] = 0.22   # aromatic↔acid

        if year == 2023:
            theta[1, 2] = theta[2, 1] = -0.35  # pcorr 翻转: +0.25→-0.35
            theta[1, 4] = theta[4, 1] = -0.40  # pcorr 翻转: +0.20→-0.40
            theta[3, 5] = theta[5, 3] = -0.38  # pcorr 翻转: +0.22→-0.38
        elif year == 2026:
            theta[1, 2] = theta[2, 1] = -0.50  # 更极端的翻转
            theta[1, 4] = theta[4, 1] = -0.55
            theta[3, 5] = theta[5, 3] = -0.52
            theta[0, 1] = theta[1, 0] = -0.25  # ester 内部解耦
            theta[4, 5] = theta[5, 4] = -0.65  # acid 内部增强

        # 确保正定
        eigvals = np.linalg.eigvalsh(theta)
        if np.min(eigvals) <= 0.01:
            theta += np.eye(n_peaks) * (abs(np.min(eigvals)) + 0.1)

        year_precisions[year] = theta
        # 计算理论偏相关
        diag = np.sqrt(np.diag(theta))
        Dinv = np.diag(1.0 / diag)
        pcorr = -Dinv @ theta @ Dinv
        np.fill_diagonal(pcorr, 0)
        year_pcorrs[year] = np.clip(pcorr, -0.999, 0.999)

    # ---- 采样: 直接用精度矩阵, exp → clr → 精度估计 ----
    all_data = []
    all_labels = []

    for year in years:
        theta = year_precisions[year]
        cov = np.linalg.inv(theta)
        cov = 0.5 * (cov + cov.T)

        X = np.random.multivariate_normal(
            mean=np.zeros(n_peaks),
            cov=cov,
            size=n_samples_per_year
        )
        all_data.append(X)
        all_labels.extend([year] * n_samples_per_year)

    X_sim = np.vstack(all_data)
    y_sim = np.array(all_labels)

    # 模拟"原始面积" (从 MVN 映射到正值)
    X_raw = pd.DataFrame(
        np.exp(X_sim) * 100,
        columns=mz_cols,
        index=[f's{i}' for i in range(len(y_sim))]
    )

    # 演示模式: 直接用 MVN 数据 (模拟已做完 clr 变换的状态)
    # 不 row-center, 保持满秩精度矩阵
    X_clr_df = pd.DataFrame(X_sim, index=X_raw.index, columns=X_raw.columns)

    # 地面上真实被扰动的边
    true_perturbed = {(1, 2), (1, 4), (3, 5), (0, 1), (4, 5)}

    print("=" * 60)
    print("Differential Correlation Network - Synthetic Demo")
    print(f"  Samples: {len(y_sim)}, Peaks: {n_peaks}, Years: {years}")
    print(f"  Ground-truth perturbed edges: {len(true_perturbed)}")
    print(f"  Total edge tests: {n_peaks*(n_peaks-1)//2}")
    print("  Clusters:", {k: [mz_cols[i] for i in v]
                          for k, v in clusters.items()})
    print("=" * 60)

    # 打印真实偏相关值
    print("\n  Ground-truth partial correlations:")
    for i, j in sorted(true_perturbed):
        vals = [f'{year_pcorrs[y][i, j]:+.3f}' for y in years]
        print(f"    {mz_cols[i]} <->{mz_cols[j]}:  "
              f"{' | '.join(f'Y{y}={v}' for y, v in zip(years, vals))}")

    print(f"\n[Phase 1] clr matrix: {X_clr_df.shape}")

    # Phase 2
    diff_results = detect_diff_network(
        X_clr_df, y_sim, alpha=0.05, correction_method='fdr_bh')

    # Phase 3
    if diff_results['significant_edges']:
        features = build_logratio_features(
            X_raw, diff_results['significant_edges'])
        class_results = classify_with_diff_edges(features, y_sim)

        detected_pairs = set()
        for e in diff_results['significant_edges']:
            detected_pairs.add((min(e['peak_i_idx'], e['peak_j_idx']),
                                max(e['peak_i_idx'], e['peak_j_idx'])))
        n_found = len(true_perturbed & detected_pairs)
        print(f"\n  Edge recovery: {n_found}/{len(true_perturbed)} "
              f"(recall={n_found/max(len(true_perturbed),1):.2f})")
        extra = detected_pairs - true_perturbed
        if extra:
            print(f"  Additional edges: {len(extra)} "
                  f"(potential indirect effects)")

        # Phase 4
        plot_differential_network(
            diff_results, X_clr_df, y_sim, top_n_edges=30,
            figsize=(14, 10)
        )
        plot_edge_heatmap(
            diff_results, X_clr_df, top_n=30, figsize=(8, 8)
        )
        plot_network_by_year(
            diff_results, X_clr_df, y_sim, edge_threshold=0.15,
            figsize=(16, 5)
        )
    else:
        print("\n  [!] No significant differential edges found.")
        print("  This can occur when: sample sizes are too small,")
        print("  effect sizes are too weak, or FDR threshold is too strict.")
        print("  Consider: (1) increasing sample size,")
        print("  (2) relaxing alpha, or (3) ranking by raw p-value.")

    return {
        'X_raw': X_raw,
        'X_clr': X_clr_df,
        'year_labels': y_sim,
        'diff_results': diff_results,
        'clusters': clusters,
        'mz_cols': mz_cols,
    }


# ============================================================================
# 真实数据专项入口
# ============================================================================


def run_on_real_data(data_dir, year_map, output_dir=None, **kwargs):
    """
    在真实数据上运行完整管线。

    使用示例:
    --------
    year_map = {
        'FreshData_2026-01-30.txt': 2026,
        'gu16pu.txt': 2016,
        'gu5pu.txt': 2015,
    }

    results = run_on_real_data(
        data_dir='spectrometry_bar_data/',
        year_map=year_map,
        output_dir='results/'
    )
    """
    if output_dir is None:
        output_dir = 'diff_network_results'
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    return run_full_pipeline(
        data_dir=data_dir,
        year_map=year_map,
        save_dir=output_dir,
        **kwargs
    )


if __name__ == '__main__':
    # 运行模拟数据演示
    demo_results = demo_with_synthetic_data()

    # ============================================================
    # 真实数据使用方式（取消注释并修改路径）:
    # ============================================================
    #
    # year_map = {
    #     'test_1ppb.txt': 2015,
    #     'test_10ppb.txt': 2019,
    #     'test_100ppb.txt': 2023,
    # }
    #
    # results = run_on_real_data(
    #     data_dir='spectrometry_bar_data/',
    #     year_map=year_map,
    #     output_dir='diff_network_results/',
    #     correction_method='fdr_bh',
    #     alpha=0.05
    # )
    #
    # ============================================================
    # 或使用宽表格式:
    # ============================================================
    #
    # results = run_full_pipeline(
    #     wide_table_path='convert_data/1ppb_deduct_back.txt',
    #     year_labels=[2015, 2015, 2015, 2015, 2015,
    #                   2019, 2019, 2019, 2019, 2019],
    #     save_dir='diff_network_results/'
    # )
