"""
LightGBM 模型训练（兼容 LightGBM 4.x）
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import joblib
import logging

logger = logging.getLogger(__name__)

OUTPUTS_DIR = Path(__file__).parent / 'outputs'
MODELS_DIR  = Path(__file__).parent / 'models'
REPORTS_DIR = Path(__file__).parent / 'reports'


def train_lightgbm():
    """训练 LightGBM 模型（早停 + 5-Fold OOF 评估）"""

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    feature_df = pd.read_parquet(OUTPUTS_DIR / 'model_features.parquet')
    X = feature_df.drop(columns=['SK_ID_CURR', 'TARGET'], errors='ignore')
    y = feature_df['TARGET'].astype(int)

    logger.info(f"特征矩阵: {X.shape}  正样本率: {y.mean():.3f}")

    # ── 先用固定 holdout 做早停，确定最优轮次 ──
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    imputer = SimpleImputer(strategy='median')
    X_tr_imp  = imputer.fit_transform(X_tr)
    X_val_imp = imputer.transform(X_val)

    model_es = lgb.LGBMClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        reg_alpha=0.1,
        reg_lambda=1.0,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    # LightGBM 4.x: 使用 callbacks 方式设置早停
    model_es.fit(
        X_tr_imp, y_tr,
        eval_set=[(X_val_imp, y_val)],
        callbacks=[
            lgb.early_stopping(stopping_rounds=30),
            lgb.log_evaluation(period=0),
        ],
    )
    best_n = model_es.best_iteration_
    logger.info(f"最优轮次 (早停): {best_n}")

    # ── 5-Fold OOF 评估 ──
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(y))
    cv_scores = []

    X_arr = imputer.fit_transform(X)       # 全量 impute（仅用于 OOF）
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_arr, y)):
        Xf_tr,  Xf_val  = X_arr[tr_idx], X_arr[val_idx]
        yf_tr,  yf_val  = y.iloc[tr_idx], y.iloc[val_idx]

        m = lgb.LGBMClassifier(
            n_estimators=best_n,
            max_depth=5,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=20,
            reg_alpha=0.1,
            reg_lambda=1.0,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        m.fit(
            Xf_tr, yf_tr,
            callbacks=[lgb.log_evaluation(period=0)],
        )
        oof_preds[val_idx] = m.predict_proba(Xf_val)[:, 1]
        fold_auc = roc_auc_score(yf_val, oof_preds[val_idx])
        cv_scores.append(fold_auc)
        logger.info(f"  Fold {fold+1}: AUC = {fold_auc:.4f}")

    oof_auc = roc_auc_score(y, oof_preds)
    logger.info(f"OOF AUC: {oof_auc:.4f}  CV 均值: {np.mean(cv_scores):.4f}")

    pd.DataFrame({
        'fold':     range(1, 6),
        'fold_auc': cv_scores,
        'mean_auc': np.mean(cv_scores),
    }).to_csv(REPORTS_DIR / 'lightgbm_cv_results.csv', index=False)

    # ── 全量训练，封装成 Pipeline ──
    final_imputer = SimpleImputer(strategy='median')
    X_all = final_imputer.fit_transform(X)
    final_model = lgb.LGBMClassifier(
        n_estimators=best_n,
        max_depth=5,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        reg_alpha=0.1,
        reg_lambda=1.0,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    final_model.fit(X_all, y, callbacks=[lgb.log_evaluation(period=0)])

    pipeline = Pipeline([
        ('imputer', final_imputer),
        ('lgbm',    final_model),
    ])
    joblib.dump(pipeline, MODELS_DIR / 'lightgbm_model.joblib')
    logger.info(f"模型已保存: {MODELS_DIR / 'lightgbm_model.joblib'}")

    return pipeline
