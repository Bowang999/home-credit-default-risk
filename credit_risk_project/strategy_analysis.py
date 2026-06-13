"""
风险策略设计模块
模拟真实消费金融五档风险分层：A / B / C / D / E
包含：通过率、违约率、预期收益/损失分析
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

# ── 五档风险阈值（违约概率上界）──
RISK_TIERS = [
    {'tier': 'A', 'label': 'A 级 (极优)',  'score_min': 0.00, 'score_max': 0.10,
     'decision': '直接通过', 'rate_adj': '-1.5%', 'lgd': 0.45},
    {'tier': 'B', 'label': 'B 级 (优质)',  'score_min': 0.10, 'score_max': 0.20,
     'decision': '直接通过', 'rate_adj': '-0.5%', 'lgd': 0.45},
    {'tier': 'C', 'label': 'C 级 (中等)',  'score_min': 0.20, 'score_max': 0.40,
     'decision': '人工审核', 'rate_adj': '基准',  'lgd': 0.50},
    {'tier': 'D', 'label': 'D 级 (高风险)','score_min': 0.40, 'score_max': 0.60,
     'decision': '人工审核', 'rate_adj': '+2.0%', 'lgd': 0.55},
    {'tier': 'E', 'label': 'E 级 (拒绝)',  'score_min': 0.60, 'score_max': 1.01,
     'decision': '直接拒绝', 'rate_adj': 'N/A',   'lgd': 0.60},
]

BASE_INTEREST_RATE = 0.12    # 基准年利率 12%
BASE_LOAN_AMOUNT   = 100_000 # 假设平均贷款额 10 万
LOAN_TERM_YEARS    = 2       # 平均贷款期限 2 年


def _compute_expected_financials(
    count: int, default_rate: float,
    rate_adj_str: str, lgd: float,
) -> dict:
    """计算预期收益与损失"""
    adj = 0.0
    if rate_adj_str not in ('基准', 'N/A', ''):
        try:
            adj = float(rate_adj_str.replace('%', '')) / 100
        except ValueError:
            pass

    rate = BASE_INTEREST_RATE + adj
    expected_revenue = count * BASE_LOAN_AMOUNT * rate * LOAN_TERM_YEARS * (1 - default_rate)
    expected_loss    = count * BASE_LOAN_AMOUNT * default_rate * lgd
    net_profit       = expected_revenue - expected_loss

    return {
        'interest_rate':    round(rate * 100, 2),
        'expected_revenue': round(expected_revenue, 0),
        'expected_loss':    round(expected_loss, 0),
        'net_profit':       round(net_profit, 0),
    }


def run_strategy_analysis(model_name: str = 'lightgbm') -> pd.DataFrame:
    """执行五档风险策略分析"""

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── 加载模型与特征 ──
    fname_map = {
        'lightgbm':  'lightgbm_model.joblib',
        'xgboost':   'xgboost_model.joblib',
        'logistic_regression': 'logistic_regression_model.joblib',
    }
    if model_name not in fname_map:
        raise ValueError(f"未知模型: {model_name}")

    pipeline   = joblib.load(MODELS_DIR / fname_map[model_name])
    feature_df = pd.read_parquet(OUTPUTS_DIR / 'model_features.parquet')
    X = feature_df.drop(columns=['SK_ID_CURR', 'TARGET'], errors='ignore')
    y = feature_df['TARGET'].astype(int)

    y_score = pipeline.predict_proba(X)[:, 1]
    total   = len(y)

    rows = []
    for t in RISK_TIERS:
        mask   = (y_score >= t['score_min']) & (y_score < t['score_max'])
        count  = int(mask.sum())
        if count == 0:
            dr = 0.0
        else:
            dr = float(y[mask].mean())

        fin = _compute_expected_financials(count, dr, t['rate_adj'], t['lgd'])

        rows.append({
            'tier':            t['tier'],
            'tier_label':      t['label'],
            'score_min':       t['score_min'],
            'score_max':       t['score_max'],
            'customer_count':  count,
            'customer_pct':    round(count / total * 100, 2),
            'default_rate':    round(dr * 100, 2),
            'decision':        t['decision'],
            'rate_adj':        t['rate_adj'],
            'interest_rate':   fin['interest_rate'],
            'expected_revenue':fin['expected_revenue'],
            'expected_loss':   fin['expected_loss'],
            'net_profit':      fin['net_profit'],
        })

    strategy_df = pd.DataFrame(rows)
    strategy_df.to_csv(REPORTS_DIR / 'risk_strategy_summary.csv', index=False)
    logger.info(f"风险策略表已保存: {REPORTS_DIR / 'risk_strategy_summary.csv'}")

    # ── 不同通过率阈值分析 ──
    thresholds  = np.arange(0.05, 0.96, 0.05)
    thr_rows    = []
    for thr in thresholds:
        approved = y_score < thr
        thr_rows.append({
            'threshold':     round(thr, 2),
            'approval_rate': round(approved.mean() * 100, 2),
            'default_rate':  round(y[approved].mean() * 100, 2) if approved.sum() > 0 else 0.0,
            'approved_cnt':  int(approved.sum()),
        })
    thr_df = pd.DataFrame(thr_rows)
    thr_df.to_csv(REPORTS_DIR / 'threshold_analysis.csv', index=False)
    logger.info(f"阈值分析表已保存: {REPORTS_DIR / 'threshold_analysis.csv'}")

    return strategy_df


# 保持向后兼容的别名
def main():
    return run_strategy_analysis()


if __name__ == '__main__':
    main()
