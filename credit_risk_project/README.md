# Internet Consumer Credit Risk Modeling Project

本项目基于 Home Credit Default Risk 数据集，模拟真实互联网金融风控建模流程，覆盖 SQL 数据处理、Python 数据清洗、特征工程、传统评分卡与机器学习建模、模型评估、SHAP 解释和风险策略设计。

## 项目结构

```
credit_risk_project/
├── data/
├── sql/
├── notebooks/
├── outputs/
├── models/
├── reports/
├── src/
├── data_processing.py
├── feature_engineering.py
├── train_lr.py
├── train_xgb.py
├── train_lgbm.py
├── evaluation.py
├── shap_analysis.py
├── strategy_analysis.py
├── README.md
└── requirements.txt
```

## 主要功能

- SQL 建表、导入、关联、特征聚合
- Python 数据清洗与数据质量报告
- 特征工程：数值聚合、比例、行为、时间特征、类别编码
- 传统评分卡：WOE/IV、Logistic Regression
- 机器学习模型：Logistic Regression、XGBoost、LightGBM
- 模型评估：AUC、KS、Gini、Lift、Gain、PSI、ROC、PR 曲线
- SHAP 解释与业务解读
- 风险策略设计：客户分级、通过率、违约率、预期收益与损失

## 使用说明

1. 将 Home Credit 数据集 CSV 文件放入 workspace 根目录。
2. 安装依赖：
   ```bash
   pip install -r requirements.txt
   ```
3. 运行 SQL 建表脚本（MySQL 8+）。
4. 使用 Python 脚本执行数据处理、特征工程、建模与报告生成。

## 数据源

- `application_train.csv`
- `application_test.csv`
- `bureau.csv`
- `bureau_balance.csv`
- `previous_application.csv`
- `POS_CASH_balance.csv`
- `installments_payments.csv`
- `credit_card_balance.csv`

## 输出目录

- `models/`：保存训练好的模型文件
- `reports/`：保存数据质量报告、评估报告、策略分析、项目总结
- `outputs/`：保存图表与中间结果
