"""
SHAP 模型解释模块（兼容 SHAP 0.52 + Pipeline 模型）
"""
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import logging
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

OUTPUTS_DIR = Path(__file__).parent / 'outputs'
MODELS_DIR  = Path(__file__).parent / 'models'
REPORTS_DIR = Path(__file__).parent / 'reports'


def explain_model(model_name: str = 'lightgbm', n_samples: int = 3000) -> pd.DataFrame:
    """
    使用 SHAP TreeExplainer 解释模型。
    支持 Pipeline（自动提取 imputer + tree model）。
    """
    import shap
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── 加载 Pipeline ──
    step_map = {
        'lightgbm':          ('lgbm',  'lightgbm_model.joblib'),
        'xgboost':           ('xgb',   'xgboost_model.joblib'),
        'logistic_regression':('logreg','logistic_regression_model.joblib'),
    }
    if model_name not in step_map:
        raise ValueError(f"不支持的模型名: {model_name}")

    step_name, fname = step_map[model_name]
    pipeline = joblib.load(MODELS_DIR / fname)

    # ── 准备数据 ──
    feature_df = pd.read_parquet(OUTPUTS_DIR / 'model_features.parquet')
    X = feature_df.drop(columns=['SK_ID_CURR', 'TARGET'], errors='ignore')
    feature_names = list(X.columns)

    # 抽样加速 SHAP 计算
    idx = np.random.RandomState(42).choice(len(X), min(n_samples, len(X)), replace=False)
    X_sample = X.iloc[idx]

    # ── 提取 imputer + tree model ──
    tree_model = pipeline.named_steps[step_name]

    # 对 X_sample 做 imputation（LR 有 scaler，tree model 不需要 scaler）
    imputer = pipeline.named_steps['imputer']
    X_imp   = imputer.transform(X_sample)
    X_imp_df = pd.DataFrame(X_imp, columns=feature_names)

    logger.info(f"计算 {model_name} 的 SHAP 值（样本数={len(X_imp_df)}）...")

    # ── SHAP 计算 ──
    if model_name == 'logistic_regression':
        # 线性模型用 LinearExplainer
        explainer  = shap.LinearExplainer(tree_model, X_imp_df)
        shap_vals  = explainer.shap_values(X_imp_df)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
    else:
        explainer = shap.TreeExplainer(tree_model)
        shap_raw  = explainer.shap_values(X_imp_df)
        # 处理不同 SHAP 版本的返回格式
        if isinstance(shap_raw, list):
            # 旧 API: [neg_class, pos_class]
            shap_vals = shap_raw[1] if len(shap_raw) == 2 else shap_raw[0]
        elif isinstance(shap_raw, np.ndarray) and shap_raw.ndim == 3:
            # 某些版本返回 (n, features, classes)
            shap_vals = shap_raw[:, :, 1]
        else:
            shap_vals = shap_raw

    logger.info(f"SHAP 值形状: {shap_vals.shape}")

    # ── Summary Plot（蜂群图）──
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_vals, X_imp_df, show=False, max_display=20)
    plt.title(f'SHAP Summary - {model_name}', fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / f'shap_summary_{model_name}.png', dpi=120, bbox_inches='tight')
    plt.close()
    logger.info("SHAP 蜂群图已保存")

    # ── Bar Plot（特征重要性）──
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_vals, X_imp_df, plot_type='bar', show=False, max_display=20)
    plt.title(f'SHAP Feature Importance - {model_name}', fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / f'shap_importance_{model_name}.png', dpi=120, bbox_inches='tight')
    plt.close()

    # ── Top 特征 Dependence Plot（前 3）──
    mean_abs = np.abs(shap_vals).mean(axis=0)
    top_features = [feature_names[i] for i in np.argsort(-mean_abs)[:3]]
    for feat in top_features:
        try:
            plt.figure(figsize=(8, 5))
            shap.dependence_plot(feat, shap_vals, X_imp_df, show=False)
            plt.title(f'SHAP Dependence: {feat}', fontsize=13)
            plt.tight_layout()
            safe_name = feat.replace('/', '_').replace(' ', '_')[:50]
            plt.savefig(OUTPUTS_DIR / f'shap_dep_{safe_name}.png', dpi=100, bbox_inches='tight')
            plt.close()
        except Exception as e:
            logger.warning(f"Dependence plot failed for {feat}: {e}")

    # ── 特征重要性 CSV ──
    importance_df = pd.DataFrame({
        'feature':      feature_names,
        'mean_abs_shap': mean_abs,
    }).sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)

    importance_df.to_csv(
        REPORTS_DIR / f'shap_feature_importance_{model_name}.csv', index=False
    )
    logger.info(f"特征重要性已保存: REPORTS_DIR/shap_feature_importance_{model_name}.csv")

    logger.info(f"\nTop 10 重要特征 ({model_name}):")
    for _, row in importance_df.head(10).iterrows():
        logger.info(f"  {row['feature']:40s}: {row['mean_abs_shap']:.5f}")

    return importance_df
