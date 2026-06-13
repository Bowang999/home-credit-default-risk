"""
数据加载与质量分析模块
"""
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent / 'data'
REPORTS_DIR = Path(__file__).parent / 'reports'
OUTPUTS_DIR = Path(__file__).parent / 'outputs'


def load_all_tables():
    """加载所有 CSV 数据表"""
    csv_files = {
        'application_train': 'application_train.csv',
        'application_test': 'application_test.csv',
        'bureau': 'bureau.csv',
        'bureau_balance': 'bureau_balance.csv',
        'previous_application': 'previous_application.csv',
        'POS_CASH_balance': 'POS_CASH_balance.csv',
        'installments_payments': 'installments_payments.csv',
        'credit_card_balance': 'credit_card_balance.csv',
    }

    tables = {}
    for table_name, csv_file in csv_files.items():
        csv_path = DATA_DIR / csv_file
        if csv_path.exists():
            logger.info(f"加载 {csv_file}...")
            tables[table_name] = pd.read_csv(csv_path)
            logger.info(f"  形状: {tables[table_name].shape}")
        else:
            logger.warning(f"文件未找到: {csv_path}")

    return tables


def generate_data_quality_report(tables, reports_dir=None):
    """生成并保存完整数据质量报告"""
    if reports_dir is None:
        reports_dir = REPORTS_DIR
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_rows = []

    for table_name, df in tables.items():
        missing_count = int(df.isnull().sum().sum())
        total_cells = df.shape[0] * df.shape[1]
        missing_pct = round(missing_count / total_cells * 100, 2) if total_cells > 0 else 0.0

        report_rows.append({
            'table_name': table_name,
            'row_count': df.shape[0],
            'column_count': df.shape[1],
            'missing_count': missing_count,
            'missing_pct': missing_pct,
            'duplicate_count': int(df.duplicated().sum()),
            'memory_mb': round(df.memory_usage(deep=True).sum() / 1024 ** 2, 2),
        })

        # 每表缺失值明细
        missing_df = pd.DataFrame({
            'column': df.columns,
            'missing_count': df.isnull().sum().values,
            'missing_pct': (df.isnull().sum() / len(df) * 100).round(2).values,
            'dtype': df.dtypes.values.astype(str),
        }).sort_values('missing_pct', ascending=False)
        missing_df.to_csv(reports_dir / f'missing_{table_name}.csv', index=False)

        # 每表统计信息
        try:
            stats_df = df.describe(include='all').T.reset_index()
            stats_df.columns = ['column'] + list(stats_df.columns[1:])
            stats_df.to_csv(reports_dir / f'stats_{table_name}.csv', index=False)
        except Exception as e:
            logger.warning(f"无法生成 {table_name} 统计信息: {e}")

    quality_report = pd.DataFrame(report_rows)
    quality_report.to_csv(reports_dir / 'data_quality_summary.csv', index=False)
    logger.info(f"数据质量报告已保存至: {reports_dir}")

    return quality_report
