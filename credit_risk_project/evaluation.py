"""
模型评估与可视化模块
包含：AUC / KS / Gini / PSI / ROC / PR / KS / Lift / Gain 曲线
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve,
    confusion_matrix, classification_report,
    accuracy_score, precision_score, recall_score, f1_score,
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
import logging

logger = logging.getLogger(__name__)

OUTPUTS_DIR = Path(__file__).parent / 'outputs'
REPORTS_DIR = Path(__file__).parent / 'reports'
MODELS_DIR  = Path(__file__).parent / 'models'


# ─────────────────────────────────────────────
# 基础指标函数
# ─────────────────────────────────────────────

def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def gini_coefficient(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(2 * auc(fpr, tpr) - 1)


def psi_score(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """PSI = Σ (Actual% - Expected%) × ln(Actual% / Expected%)"""
    def _safe_pct(arr, bins):
        counts, _ = np.histogram(arr, bins=bins)
        pct = counts / counts.sum()
        pct = np.where(pct == 0, 1e-6, pct)
        return pct

    bins = np.percentile(expected, np.linspace(0, 100, n_bins + 1))
    bins = np.unique(bins)
    if len(bins) < 2:
        return 0.0
    e_pct = _safe_pct(expected, bins)
    a_pct = _safe_pct(actual,   bins)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


# ─────────────────────────────────────────────
# 单模型评估
# ─────────────────────────────────────────────

def evaluate_model(
    y_true: np.ndarray,
    y_score: np.ndarray,
    model_name: str = 'model',
) -> dict:
    """计算完整评估指标，不绘图（由 plot_all_curves 统一绘图）"""
    threshold = 0.5
    y_pred = (y_score >= threshold).astype(int)

    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc_score   = auc(fpr, tpr)
    ks          = float(np.max(tpr - fpr))
    gini        = 2 * auc_score - 1

    return {
        'model':    model_name,
        'accuracy': accuracy_score(y_true, y_pred),
        'precision':precision_score(y_true, y_pred, zero_division=0),
        'recall':   recall_score(y_true, y_pred, zero_division=0),
        'f1':       f1_score(y_true, y_pred, zero_division=0),
        'auc':      auc_score,
        'ks':       ks,
        'gini':     gini,
        'fpr':      fpr,
        'tpr':      tpr,
    }


# ─────────────────────────────────────────────
# 批量绘图（ROC / PR / KS / Lift / Gain）
# ─────────────────────────────────────────────

def _lift_gain_data(y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 20):
    """计算 Lift / Gain 曲线数据"""
    df = pd.DataFrame({'score': y_score, 'target': y_true})
    df.sort_values('score', ascending=False, inplace=True)
    df['cum_target'] = df['target'].cumsum()
    total   = len(df)
    pos_tot = df['target'].sum()
    df['pct_pop']   = np.arange(1, total + 1) / total
    df['pct_pos']   = df['cum_target'] / pos_tot
    df['random_pct']= df['pct_pop']
    df['lift']      = df['pct_pos'] / (df['pct_pop'] + 1e-9)
    # 降采样以加速绘图
    step = max(1, total // n_bins)
    return df.iloc[::step].reset_index(drop=True)


def plot_all_curves(
    results: list,                  # list of dicts from evaluate_model
    scores_dict: dict,              # {model_name: y_score}
    y_true: np.ndarray,
    save_dir: Path = None,
) -> None:
    """一次性绘制并保存所有曲线"""
    if save_dir is None:
        save_dir = OUTPUTS_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    # ── ROC ──
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, res in enumerate(results):
        ax.plot(res['fpr'], res['tpr'],
                color=colors[i % len(colors)],
                label=f"{res['model']} (AUC={res['auc']:.4f})")
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set(xlabel='False Positive Rate', ylabel='True Positive Rate',
           title='ROC 曲线')
    ax.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(save_dir / 'roc_curve.png', dpi=120)
    plt.close()

    # ── PR ──
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, (name, score) in enumerate(scores_dict.items()):
        prec, rec, _ = precision_recall_curve(y_true, score)
        pr_auc = auc(rec, prec)
        ax.plot(rec, prec, color=colors[i % len(colors)],
                label=f"{name} (AUC={pr_auc:.4f})")
    ax.set(xlabel='Recall', ylabel='Precision', title='PR 曲线')
    ax.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(save_dir / 'pr_curve.png', dpi=120)
    plt.close()

    # ── KS ──
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, (name, score) in enumerate(scores_dict.items()):
        fpr, tpr, thr = roc_curve(y_true, score)
        ks_val  = np.max(tpr - fpr)
        ks_idx  = np.argmax(tpr - fpr)
        thr_arr = np.linspace(0, 1, len(fpr))
        ax.plot(thr_arr, tpr, color=colors[i % len(colors)], label=f"{name} TPR")
        ax.plot(thr_arr, fpr, color=colors[i % len(colors)], linestyle='--',
                label=f"{name} FPR")
        ax.axvline(x=thr_arr[ks_idx], color=colors[i % len(colors)],
                   linestyle=':', alpha=0.5, label=f"KS={ks_val:.4f}")
    ax.set(xlabel='阈值分位', ylabel='比率', title='KS 曲线')
    ax.legend(loc='upper right', fontsize=8)
    plt.tight_layout()
    plt.savefig(save_dir / 'ks_curve.png', dpi=120)
    plt.close()

    # ── Lift ──
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.axhline(y=1.0, color='black', linestyle='--', lw=1, label='Random')
    for i, (name, score) in enumerate(scores_dict.items()):
        ld = _lift_gain_data(y_true, score)
        ax.plot(ld['pct_pop'], ld['lift'],
                color=colors[i % len(colors)], label=name)
    ax.set(xlabel='触达人群比例', ylabel='Lift', title='Lift 曲线')
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_dir / 'lift_curve.png', dpi=120)
    plt.close()

    # ── Gain ──
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
    for i, (name, score) in enumerate(scores_dict.items()):
        ld = _lift_gain_data(y_true, score)
        ax.plot(ld['pct_pop'], ld['pct_pos'],
                color=colors[i % len(colors)], label=name)
    ax.set(xlabel='触达人群比例', ylabel='累计违约捕获率', title='Gain 曲线')
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_dir / 'gain_curve.png', dpi=120)
    plt.close()

    logger.info(f"所有曲线已保存至: {save_dir}")


# ─────────────────────────────────────────────
# 汇总入口
# ─────────────────────────────────────────────

def run_full_evaluation() -> pd.DataFrame:
    """加载所有模型，统一评估并保存结果"""

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    feature_df = pd.read_parquet(OUTPUTS_DIR / 'model_features.parquet')
    X = feature_df.drop(columns=['SK_ID_CURR', 'TARGET'], errors='ignore')
    y = feature_df['TARGET'].astype(int).values

    model_files = {
        'Logistic Regression': 'logistic_regression_model.joblib',
        'XGBoost':             'xgboost_model.joblib',
        'LightGBM':            'lightgbm_model.joblib',
    }

    results    = []
    scores_dict = {}

    for name, fname in model_files.items():
        model_path = MODELS_DIR / fname
        if not model_path.exists():
            logger.warning(f"模型文件未找到，跳过: {model_path}")
            continue
        logger.info(f"评估 {name}...")
        pipeline = joblib.load(model_path)
        y_score  = pipeline.predict_proba(X)[:, 1]
        res      = evaluate_model(y, y_score, name)
        results.append(res)
        scores_dict[name] = y_score
        logger.info(f"  AUC={res['auc']:.4f}  KS={res['ks']:.4f}  Gini={res['gini']:.4f}")

    if not results:
        logger.error("没有可用模型，请先运行训练脚本")
        return pd.DataFrame()

    # PSI（以第一个模型的预测分为 expected）
    base_score = list(scores_dict.values())[0]
    for name, score in scores_dict.items():
        p = psi_score(base_score, score)
        logger.info(f"  {name} PSI vs baseline: {p:.4f}")

    # 绘制所有曲线
    plot_all_curves(results, scores_dict, y)

    # 汇总表（去掉数组列）
    summary_cols = ['model', 'accuracy', 'precision', 'recall', 'f1', 'auc', 'ks', 'gini']
    df_results = pd.DataFrame([{k: v for k, v in r.items() if k in summary_cols}
                                for r in results])
    df_results.to_csv(REPORTS_DIR / 'model_comparison.csv', index=False)
    logger.info(f"模型对比结果已保存: {REPORTS_DIR / 'model_comparison.csv'}")

    return df_results
