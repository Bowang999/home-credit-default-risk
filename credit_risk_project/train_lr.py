"""
Logistic Regression 评分卡模型训练
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score
import joblib
import logging

logger = logging.getLogger(__name__)

OUTPUTS_DIR = Path(__file__).parent / 'outputs'
MODELS_DIR  = Path(__file__).parent / 'models'
REPORTS_DIR = Path(__file__).parent / 'reports'


def train_logistic_regression():
    """训练 Logistic Regression 模型（5-Fold CV + 全量训练）"""

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    feature_df = pd.read_parquet(OUTPUTS_DIR / 'model_features.parquet')
    X = feature_df.drop(columns=['SK_ID_CURR', 'TARGET'], errors='ignore')
    y = feature_df['TARGET'].astype(int)

    logger.info(f"特征矩阵: {X.shape}  正样本率: {y.mean():.3f}")

    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler',  StandardScaler()),
        ('logreg',  LogisticRegression(
            solver='saga', max_iter=1000, tol=1e-3,
            C=0.1, class_weight='balanced',
            random_state=42, n_jobs=1
        )),
    ])

    # ── 5-Fold 交叉验证 ──
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        pipeline, X, y, cv=skf,
        scoring='roc_auc', n_jobs=-1
    )

    logger.info(f"CV AUC: {cv_scores}  均值: {cv_scores.mean():.4f}")

    # 保存 CV 结果（fold_auc + mean_auc 格式方便 notebook 读取）
    cv_results = pd.DataFrame({
        'fold':     range(1, len(cv_scores) + 1),
        'fold_auc': cv_scores,
        'mean_auc': cv_scores.mean(),
    })
    cv_results.to_csv(REPORTS_DIR / 'logistic_regression_cv_results.csv', index=False)

    # ── 全量训练 ──
    pipeline.fit(X, y)
    joblib.dump(pipeline, MODELS_DIR / 'logistic_regression_model.joblib')
    logger.info(f"模型已保存: {MODELS_DIR / 'logistic_regression_model.joblib'}")

    return pipeline, cv_scores
