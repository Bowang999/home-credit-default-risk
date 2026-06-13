"""
完整风控特征工程模块 — 生成 200+ 特征
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
import logging
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

DATA_DIR    = Path(__file__).parent / 'data'
OUTPUTS_DIR = Path(__file__).parent / 'outputs'
REPORTS_DIR = Path(__file__).parent / 'reports'

# DAYS_EMPLOYED = 365243 是"退休/无业"占位符
_DAYS_EMPLOYED_SENTINEL = 365243


# ─────────────────────────────────────────────
# 内部工具函数
# ─────────────────────────────────────────────

def _load_data():
    """加载全部原始 CSV"""
    files = {
        'application_train':    'application_train.csv',
        'bureau':               'bureau.csv',
        'bureau_balance':       'bureau_balance.csv',
        'previous_application': 'previous_application.csv',
        'POS_CASH_balance':     'POS_CASH_balance.csv',
        'installments_payments':'installments_payments.csv',
        'credit_card_balance':  'credit_card_balance.csv',
    }
    tables = {}
    for name, fname in files.items():
        p = DATA_DIR / fname
        if p.exists():
            tables[name] = pd.read_csv(p)
        else:
            logger.warning(f"未找到: {p}")
    return tables


def _aggregate_bureau(bureau: pd.DataFrame, bureau_balance: pd.DataFrame) -> pd.DataFrame:
    """征信局特征聚合"""

    # ── bureau_balance → 每条 SK_ID_BUREAU 的逾期统计 ──
    bb_num = bureau_balance.groupby('SK_ID_BUREAU').agg(
        BB_MONTHS_COUNT     = ('MONTHS_BALANCE', 'count'),
        BB_DPD_MEAN         = ('SK_DPD',         'mean'),
        BB_DPD_MAX          = ('SK_DPD',         'max'),
        BB_DPD_SUM          = ('SK_DPD',         'sum'),
        BB_DPD_DEF_MEAN     = ('SK_DPD_DEF',     'mean'),
        BB_DPD_DEF_MAX      = ('SK_DPD_DEF',     'max'),
    ).reset_index()

    # STATUS 分布（C=正常, X=未知, 0..5=逾期）
    status_pivot = bureau_balance.pivot_table(
        index='SK_ID_BUREAU', columns='STATUS',
        values='MONTHS_BALANCE', aggfunc='count', fill_value=0
    ).reset_index()
    status_pivot.columns = ['SK_ID_BUREAU'] + [
        f'BB_STATUS_{c}' for c in status_pivot.columns[1:]
    ]

    bur = bureau.merge(bb_num,      on='SK_ID_BUREAU', how='left')
    bur = bur.merge(status_pivot,   on='SK_ID_BUREAU', how='left')

    # ── 数值聚合 ──
    # CREDIT_ACTIVE 二值化
    bur['IS_ACTIVE'] = (bur['CREDIT_ACTIVE'] == 'Active').astype(int)
    bur['IS_CLOSED'] = (bur['CREDIT_ACTIVE'] == 'Closed').astype(int)

    num_cols = {
        'SK_ID_BUREAU':           'count',
        'DAYS_CREDIT':            ['mean', 'min', 'max', 'std'],
        'CREDIT_DAY_OVERDUE':     ['mean', 'max'],
        'DAYS_CREDIT_ENDDATE':    ['mean', 'max'],
        'DAYS_ENDDATE_FACT':      'mean',
        'AMT_CREDIT_MAX_OVERDUE': ['mean', 'max'],
        'CNT_CREDIT_PROLONG':     'sum',
        'AMT_CREDIT_SUM':         ['mean', 'max', 'min', 'sum'],
        'AMT_CREDIT_SUM_DEBT':    ['mean', 'max', 'sum'],
        'AMT_CREDIT_SUM_LIMIT':   ['mean', 'sum'],
        'AMT_CREDIT_SUM_OVERDUE': ['mean', 'sum'],
        'AMT_ANNUITY':            ['mean', 'max'],
        'IS_ACTIVE':              'sum',
        'IS_CLOSED':              'sum',
        'BB_MONTHS_COUNT':        'mean',
        'BB_DPD_MEAN':            'mean',
        'BB_DPD_MAX':             'max',
        'BB_DPD_SUM':             'sum',
        'BB_DPD_DEF_MEAN':        'mean',
    }

    agg = bur.groupby('SK_ID_CURR').agg(num_cols)
    agg.columns = [
        'BUREAU_' + ('_'.join(c) if isinstance(c, tuple) else c).upper()
        for c in agg.columns
    ]
    agg.rename(columns={
        'BUREAU_SK_ID_BUREAU_COUNT': 'BUREAU_LOAN_COUNT',
        'BUREAU_IS_ACTIVE_SUM':      'BUREAU_ACTIVE_LOAN_COUNT',
        'BUREAU_IS_CLOSED_SUM':      'BUREAU_CLOSED_LOAN_COUNT',
    }, inplace=True)

    agg = agg.reset_index()

    # 派生特征
    agg['BUREAU_DEFAULT_RATIO'] = (
        agg['BUREAU_ACTIVE_LOAN_COUNT'] /
        (agg['BUREAU_LOAN_COUNT'] + 1e-9)
    )
    agg['BUREAU_CREDIT_DEBT_RATIO'] = (
        agg.get('BUREAU_AMT_CREDIT_SUM_DEBT_SUM', 0) /
        (agg.get('BUREAU_AMT_CREDIT_SUM_SUM', 0) + 1e-9)
    )

    return agg


def _aggregate_previous_application(prev: pd.DataFrame) -> pd.DataFrame:
    """历史申请特征聚合"""
    prev = prev.copy()

    # 状态标志
    prev['IS_APPROVED'] = (prev['NAME_CONTRACT_STATUS'] == 'Approved').astype(int)
    prev['IS_REFUSED']  = (prev['NAME_CONTRACT_STATUS'] == 'Refused').astype(int)
    prev['IS_CANCELED'] = (prev['NAME_CONTRACT_STATUS'] == 'Canceled').astype(int)

    agg = prev.groupby('SK_ID_CURR').agg(
        PREV_APP_COUNT              = ('SK_ID_PREV',           'count'),
        PREV_APPROVED_COUNT         = ('IS_APPROVED',          'sum'),
        PREV_REFUSED_COUNT          = ('IS_REFUSED',           'sum'),
        PREV_CANCELED_COUNT         = ('IS_CANCELED',          'sum'),
        PREV_AMT_CREDIT_MEAN        = ('AMT_CREDIT',           'mean'),
        PREV_AMT_CREDIT_MAX         = ('AMT_CREDIT',           'max'),
        PREV_AMT_CREDIT_MIN         = ('AMT_CREDIT',           'min'),
        PREV_AMT_CREDIT_SUM         = ('AMT_CREDIT',           'sum'),
        PREV_AMT_ANNUITY_MEAN       = ('AMT_ANNUITY',          'mean'),
        PREV_AMT_ANNUITY_MAX        = ('AMT_ANNUITY',          'max'),
        PREV_AMT_APPLICATION_MEAN   = ('AMT_APPLICATION',      'mean'),
        PREV_AMT_DOWN_PAYMENT_MEAN  = ('AMT_DOWN_PAYMENT',     'mean'),
        PREV_DAYS_DECISION_MEAN     = ('DAYS_DECISION',        'mean'),
        PREV_DAYS_DECISION_MIN      = ('DAYS_DECISION',        'min'),
        PREV_CNT_PAYMENT_MEAN       = ('CNT_PAYMENT',          'mean'),
        PREV_CNT_PAYMENT_SUM        = ('CNT_PAYMENT',          'sum'),
        PREV_RATE_DOWN_PAYMENT_MEAN = ('RATE_DOWN_PAYMENT',    'mean'),
        PREV_DAYS_LAST_DUE_MEAN     = ('DAYS_LAST_DUE',        'mean'),
        PREV_DAYS_TERMINATION_MEAN  = ('DAYS_TERMINATION',     'mean'),
    ).reset_index()

    agg['PREV_APPROVAL_RATE'] = (
        agg['PREV_APPROVED_COUNT'] / (agg['PREV_APP_COUNT'] + 1e-9)
    )
    agg['PREV_REFUSAL_RATE'] = (
        agg['PREV_REFUSED_COUNT'] / (agg['PREV_APP_COUNT'] + 1e-9)
    )
    agg['PREV_CREDIT_RATIO'] = (
        agg['PREV_AMT_CREDIT_MEAN'] / (agg['PREV_AMT_APPLICATION_MEAN'] + 1e-9)
    )

    return agg


def _aggregate_pos_cash(pos: pd.DataFrame) -> pd.DataFrame:
    """POS 现金贷款特征聚合"""
    agg = pos.groupby('SK_ID_CURR').agg(
        POS_COUNT                   = ('SK_ID_PREV',          'count'),
        POS_MONTHS_BALANCE_MEAN     = ('MONTHS_BALANCE',      'mean'),
        POS_MONTHS_BALANCE_MIN      = ('MONTHS_BALANCE',      'min'),
        POS_CNT_INSTALMENT_MEAN     = ('CNT_INSTALMENT',      'mean'),
        POS_CNT_INSTALMENT_MAX      = ('CNT_INSTALMENT',      'max'),
        POS_CNT_INSTALMENT_FUTURE_MEAN = ('CNT_INSTALMENT_FUTURE', 'mean'),
        POS_SK_DPD_MEAN             = ('SK_DPD',              'mean'),
        POS_SK_DPD_MAX              = ('SK_DPD',              'max'),
        POS_SK_DPD_SUM              = ('SK_DPD',              'sum'),
        POS_SK_DPD_DEF_MEAN         = ('SK_DPD_DEF',          'mean'),
        POS_SK_DPD_DEF_MAX          = ('SK_DPD_DEF',          'max'),
        POS_SK_DPD_DEF_SUM          = ('SK_DPD_DEF',          'sum'),
    ).reset_index()

    agg['POS_DPD_RATIO'] = agg['POS_SK_DPD_SUM'] / (agg['POS_COUNT'] + 1e-9)

    return agg


def _aggregate_installments(ins: pd.DataFrame) -> pd.DataFrame:
    """分期还款特征聚合"""
    ins = ins.copy()
    ins['PAYMENT_DIFF']  = ins['AMT_PAYMENT'] - ins['AMT_INSTALMENT']
    ins['DAYS_LATE']     = (ins['DAYS_ENTRY_PAYMENT'] - ins['DAYS_INSTALMENT']).clip(lower=0)
    ins['PAYMENT_RATIO'] = ins['AMT_PAYMENT'] / (ins['AMT_INSTALMENT'] + 1e-9)
    ins['IS_LATE']       = (ins['DAYS_LATE'] > 0).astype(int)

    agg = ins.groupby('SK_ID_CURR').agg(
        INS_COUNT                = ('SK_ID_PREV',        'count'),
        INS_NUM_INSTALMENT_MEAN  = ('NUM_INSTALMENT_NUMBER', 'mean'),
        INS_AMT_INSTALMENT_MEAN  = ('AMT_INSTALMENT',    'mean'),
        INS_AMT_INSTALMENT_MAX   = ('AMT_INSTALMENT',    'max'),
        INS_AMT_INSTALMENT_SUM   = ('AMT_INSTALMENT',    'sum'),
        INS_AMT_PAYMENT_MEAN     = ('AMT_PAYMENT',       'mean'),
        INS_AMT_PAYMENT_MAX      = ('AMT_PAYMENT',       'max'),
        INS_AMT_PAYMENT_SUM      = ('AMT_PAYMENT',       'sum'),
        INS_PAYMENT_DIFF_MEAN    = ('PAYMENT_DIFF',      'mean'),
        INS_PAYMENT_DIFF_MIN     = ('PAYMENT_DIFF',      'min'),
        INS_PAYMENT_RATIO_MEAN   = ('PAYMENT_RATIO',     'mean'),
        INS_PAYMENT_RATIO_MIN    = ('PAYMENT_RATIO',     'min'),
        INS_DAYS_LATE_MEAN       = ('DAYS_LATE',         'mean'),
        INS_DAYS_LATE_MAX        = ('DAYS_LATE',         'max'),
        INS_DAYS_LATE_SUM        = ('DAYS_LATE',         'sum'),
        INS_DPD_COUNT            = ('IS_LATE',           'sum'),
    ).reset_index()

    agg['INS_DPD_RATIO'] = agg['INS_DPD_COUNT'] / (agg['INS_COUNT'] + 1e-9)

    return agg


def _aggregate_credit_card(cc: pd.DataFrame) -> pd.DataFrame:
    """信用卡特征聚合"""
    cc = cc.copy()
    cc['UTILIZATION_RATIO'] = cc['AMT_BALANCE'] / (cc['AMT_CREDIT_LIMIT_ACTUAL'] + 1e-9)

    agg = cc.groupby('SK_ID_CURR').agg(
        CC_COUNT                        = ('SK_ID_PREV',                    'count'),
        CC_MONTHS_BALANCE_MEAN          = ('MONTHS_BALANCE',                'mean'),
        CC_AMT_BALANCE_MEAN             = ('AMT_BALANCE',                   'mean'),
        CC_AMT_BALANCE_MAX              = ('AMT_BALANCE',                   'max'),
        CC_AMT_BALANCE_SUM              = ('AMT_BALANCE',                   'sum'),
        CC_AMT_CREDIT_LIMIT_MEAN        = ('AMT_CREDIT_LIMIT_ACTUAL',       'mean'),
        CC_AMT_CREDIT_LIMIT_MAX         = ('AMT_CREDIT_LIMIT_ACTUAL',       'max'),
        CC_AMT_DRAWINGS_ATM_MEAN        = ('AMT_DRAWINGS_ATM_CURRENT',      'mean'),
        CC_AMT_DRAWINGS_ATM_SUM         = ('AMT_DRAWINGS_ATM_CURRENT',      'sum'),
        CC_AMT_DRAWINGS_TOTAL_MEAN      = ('AMT_DRAWINGS_CURRENT',          'mean'),
        CC_AMT_DRAWINGS_TOTAL_SUM       = ('AMT_DRAWINGS_CURRENT',          'sum'),
        CC_CNT_DRAWINGS_TOTAL_MEAN      = ('CNT_DRAWINGS_CURRENT',          'mean'),
        CC_CNT_DRAWINGS_TOTAL_MAX       = ('CNT_DRAWINGS_CURRENT',          'max'),
        CC_AMT_PAYMENT_CURRENT_MEAN     = ('AMT_PAYMENT_CURRENT',           'mean'),
        CC_AMT_RECEIVABLE_PRINCIPAL_MEAN= ('AMT_RECEIVABLE_PRINCIPAL',      'mean'),
        CC_SK_DPD_MEAN                  = ('SK_DPD',                        'mean'),
        CC_SK_DPD_MAX                   = ('SK_DPD',                        'max'),
        CC_SK_DPD_SUM                   = ('SK_DPD',                        'sum'),
        CC_SK_DPD_DEF_MEAN              = ('SK_DPD_DEF',                    'mean'),
        CC_UTILIZATION_RATIO_MEAN       = ('UTILIZATION_RATIO',             'mean'),
        CC_UTILIZATION_RATIO_MAX        = ('UTILIZATION_RATIO',             'max'),
    ).reset_index()

    return agg


# ─────────────────────────────────────────────
# 公共接口
# ─────────────────────────────────────────────

def build_feature_matrix() -> pd.DataFrame:
    """构建完整特征矩阵（200+ 特征），保存 parquet 并返回 DataFrame。

    加载优先级：
    1. outputs/customer_feature_table.parquet（notebook 01 的 SQL 预处理结果）
       ── 已包含 application_train 全部列 + bureau/prev_app SQL 聚合特征
    2. data/application_train.csv（直接从原始文件加载）

    无论走哪条路，后续所有聚合特征（POS / installments / credit_card /
    详细 bureau / 详细 prev_app）都会在此基础上继续叠加。
    """

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("开始加载原始数据...")
    tables = _load_data()

    # ── 加载优先级：nb02 清洗后 → nb01 SQL预处理 → 原始CSV ──
    cleaned_path = OUTPUTS_DIR / 'cleaned_application.parquet'
    cft_path     = OUTPUTS_DIR / 'customer_feature_table.parquet'

    if cleaned_path.exists():
        logger.info("检测到 notebook 02 输出，从 cleaned_application.parquet 加载（已清洗）...")
        app = pd.read_parquet(cleaned_path)
        logger.info(f"  形状: {app.shape}（已含 SQL 特征 + 数据清洗）")
    elif cft_path.exists():
        logger.info("检测到 notebook 01 输出，从 customer_feature_table.parquet 加载...")
        logger.info("  提示：运行 notebook 02 可获得清洗后数据")
        app = pd.read_parquet(cft_path)
        logger.info(f"  形状: {app.shape}（含 SQL 聚合特征）")
    else:
        logger.info("直接从 application_train.csv 加载（建议先运行 notebook 01 和 02）")
        app = tables.get('application_train')
        if app is None:
            raise FileNotFoundError(f"application_train.csv 未找到: {DATA_DIR}")

    logger.info(f"application_train 形状: {app.shape}")
    df = app.copy()

    # ── 1. 时间特征 ──
    df['DAYS_EMPLOYED'].replace(_DAYS_EMPLOYED_SENTINEL, np.nan, inplace=True)
    df['AGE_YEARS']              = (df['DAYS_BIRTH']             / -365).round(1)
    df['EMPLOYMENT_YEARS']       = (df['DAYS_EMPLOYED']          / -365).round(1)
    df['REGISTRATION_YEARS']     = (df['DAYS_REGISTRATION']      / -365).round(1)
    df['ID_PUBLISH_YEARS']       = (df['DAYS_ID_PUBLISH']        / -365).round(1)
    df['LAST_PHONE_CHANGE_YEARS']= (df['DAYS_LAST_PHONE_CHANGE'] / -365).round(1)

    # ── 2. 比例特征 ──
    df['CREDIT_INCOME_RATIO']   = df['AMT_CREDIT']          / (df['AMT_INCOME_TOTAL'] + 1)
    df['ANNUITY_INCOME_RATIO']  = df['AMT_ANNUITY']         / (df['AMT_INCOME_TOTAL'] + 1)
    df['CREDIT_ANNUITY_RATIO']  = df['AMT_CREDIT']          / (df['AMT_ANNUITY']       + 1)
    df['CREDIT_GOODS_RATIO']    = df['AMT_CREDIT']          / (df['AMT_GOODS_PRICE']   + 1)
    df['PAYMENT_RATE']          = df['AMT_ANNUITY']         / (df['AMT_CREDIT']        + 1)
    df['INCOME_PER_PERSON']     = df['AMT_INCOME_TOTAL']    / (df['CNT_FAM_MEMBERS']   + 1)
    df['INCOME_PER_CHILD']      = df['AMT_INCOME_TOTAL']    / (df['CNT_CHILDREN']      + 1)
    df['ANNUITY_PER_PERSON']    = df['AMT_ANNUITY']         / (df['CNT_FAM_MEMBERS']   + 1)
    df['CREDIT_PER_PERSON']     = df['AMT_CREDIT']          / (df['CNT_FAM_MEMBERS']   + 1)
    df['GOODS_CREDIT_DIFF']     = df['AMT_GOODS_PRICE']     - df['AMT_CREDIT']
    df['CNT_NON_CHILD']         = df['CNT_FAM_MEMBERS']     - df['CNT_CHILDREN']
    df['CHILD_TO_FAM_RATIO']    = df['CNT_CHILDREN']        / (df['CNT_FAM_MEMBERS']   + 1)
    df['EMPLOYED_TO_AGE_RATIO'] = df['DAYS_EMPLOYED'].fillna(0) / (np.abs(df['DAYS_BIRTH']) + 1)

    # ── 3. EXT_SOURCE 交互 ──
    ext_cols = [c for c in ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3'] if c in df.columns]
    if ext_cols:
        df['EXT_SOURCE_MEAN']     = df[ext_cols].mean(axis=1)
        df['EXT_SOURCE_MAX']      = df[ext_cols].max(axis=1)
        df['EXT_SOURCE_MIN']      = df[ext_cols].min(axis=1)
        df['EXT_SOURCE_STD']      = df[ext_cols].std(axis=1).fillna(0)
        df['EXT_SOURCE_SUM']      = df[ext_cols].sum(axis=1)
        df['EXT_SOURCE_NAN_CNT']  = df[ext_cols].isnull().sum(axis=1)
        if 'EXT_SOURCE_1' in df.columns and 'EXT_SOURCE_2' in df.columns:
            df['EXT_SOURCE_1_2_DIFF'] = df['EXT_SOURCE_1'] - df['EXT_SOURCE_2']
        if len(ext_cols) == 3:
            df['EXT_SOURCE_PROD'] = df['EXT_SOURCE_1'].fillna(0) * \
                                    df['EXT_SOURCE_2'].fillna(0) * \
                                    df['EXT_SOURCE_3'].fillna(0)
        # 信用额度调整特征
        if 'EXT_SOURCE_2' in df.columns:
            df['CREDIT_EXT2_RATIO'] = df['AMT_CREDIT'] / (df['EXT_SOURCE_2'] + 1e-9)

    # ── 4. 文件标志汇总 ──
    flag_doc_cols = [c for c in df.columns if c.startswith('FLAG_DOCUMENT_')]
    if flag_doc_cols:
        df['FLAG_DOCS_SUM']  = df[flag_doc_cols].sum(axis=1)
        df['FLAG_DOCS_MEAN'] = df[flag_doc_cols].mean(axis=1)

    contact_cols = ['FLAG_MOBIL', 'FLAG_EMP_PHONE', 'FLAG_WORK_PHONE',
                    'FLAG_CONT_MOBILE', 'FLAG_PHONE', 'FLAG_EMAIL']
    avail_contact = [c for c in contact_cols if c in df.columns]
    if avail_contact:
        df['FLAG_CONTACTS_SUM'] = df[avail_contact].sum(axis=1)

    # ── 5. 类别变量编码（Label + Frequency Encoding）──
    cat_cols = df.select_dtypes(include='object').columns.tolist()
    for col in cat_cols:
        # Label Encoding
        le = LabelEncoder()
        df[col + '_LE']   = le.fit_transform(df[col].astype(str))
        # Frequency Encoding
        freq = df[col].value_counts(normalize=True)
        df[col + '_FREQ'] = df[col].map(freq).fillna(0)

    df.drop(columns=cat_cols, inplace=True)

    # ── 6. bureau 特征 ──
    if 'bureau' in tables and 'bureau_balance' in tables:
        logger.info("聚合 bureau 特征...")
        try:
            bureau_agg = _aggregate_bureau(tables['bureau'], tables['bureau_balance'])
            df = df.merge(bureau_agg, on='SK_ID_CURR', how='left')
            logger.info(f"  已合并 {len(bureau_agg.columns)-1} 列 bureau 特征")
        except Exception as exc:
            logger.error(f"bureau 聚合失败: {exc}")

    # ── 7. previous_application 特征 ──
    if 'previous_application' in tables:
        logger.info("聚合 previous_application 特征...")
        try:
            prev_agg = _aggregate_previous_application(tables['previous_application'])
            df = df.merge(prev_agg, on='SK_ID_CURR', how='left')
            logger.info(f"  已合并 {len(prev_agg.columns)-1} 列历史申请特征")
        except Exception as exc:
            logger.error(f"previous_application 聚合失败: {exc}")

    # ── 8. POS_CASH_balance 特征 ──
    if 'POS_CASH_balance' in tables:
        logger.info("聚合 POS_CASH_balance 特征...")
        try:
            pos_agg = _aggregate_pos_cash(tables['POS_CASH_balance'])
            df = df.merge(pos_agg, on='SK_ID_CURR', how='left')
            logger.info(f"  已合并 {len(pos_agg.columns)-1} 列 POS 特征")
        except Exception as exc:
            logger.error(f"POS_CASH_balance 聚合失败: {exc}")

    # ── 9. installments_payments 特征 ──
    if 'installments_payments' in tables:
        logger.info("聚合 installments_payments 特征...")
        try:
            ins_agg = _aggregate_installments(tables['installments_payments'])
            df = df.merge(ins_agg, on='SK_ID_CURR', how='left')
            logger.info(f"  已合并 {len(ins_agg.columns)-1} 列分期特征")
        except Exception as exc:
            logger.error(f"installments_payments 聚合失败: {exc}")

    # ── 10. credit_card_balance 特征 ──
    if 'credit_card_balance' in tables:
        logger.info("聚合 credit_card_balance 特征...")
        try:
            cc_agg = _aggregate_credit_card(tables['credit_card_balance'])
            df = df.merge(cc_agg, on='SK_ID_CURR', how='left')
            logger.info(f"  已合并 {len(cc_agg.columns)-1} 列信用卡特征")
        except Exception as exc:
            logger.error(f"credit_card_balance 聚合失败: {exc}")

    # ── 清理 ──
    df.drop(columns=['Unnamed: 0'], errors='ignore', inplace=True)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    assert 'TARGET' in df.columns,       "TARGET 列缺失"
    assert 'SK_ID_CURR' in df.columns,   "SK_ID_CURR 列缺失"

    feature_cols = [c for c in df.columns if c not in ('SK_ID_CURR', 'TARGET')]

    # 保存特征列表
    pd.Series(feature_cols).to_csv(
        REPORTS_DIR / 'feature_columns.txt', index=False, header=False
    )

    # 保存特征矩阵
    df.to_parquet(OUTPUTS_DIR / 'model_features.parquet', index=False)

    logger.info(f"✓ 特征工程完成 | 特征数: {len(feature_cols)} | 样本数: {len(df):,}")
    return df
