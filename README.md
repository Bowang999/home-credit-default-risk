# 消费金融违约预测与风险策略优化系统

模拟蚂蚁集团、京东科技等消费金融公司的端到端风控建模全流程。  
基于 [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data) 数据集独立完成，覆盖数据处理、特征工程、模型训练、可解释性分析与风险策略设计。

---

## 项目结构

```
credit_risk_project/
├── notebooks/
│   ├── 01_sql_data_processing.ipynb     # SQL 多表聚合与 JOIN
│   ├── 02_data_cleaning.ipynb           # 数据清洗
│   ├── 03_feature_engineering.ipynb     # 200+ 特征工程
│   ├── 04_traditional_scorecard.ipynb   # 逻辑回归评分卡
│   ├── 05_machine_learning_models.ipynb # XGBoost / LightGBM
│   ├── 06_model_evaluation.ipynb        # AUC / KS / ROC / Lift 等曲线
│   ├── 07_shap_explanation.ipynb        # SHAP 可解释性
│   ├── 08_risk_strategy_design.ipynb    # 五档风险分层策略
│   └── 09_project_report.ipynb         # 自动化项目报告
├── data/                                # 原始数据（见下方说明）
├── outputs/                             # 图表输出
├── reports/                             # 评估报告 CSV
├── models/                              # 训练好的模型
├── sql/                                 # SQL 建表 / 聚合脚本
├── src/utils.py                         # 路径工具
├── data_processing.py
├── feature_engineering.py
├── train_lr.py
├── train_xgb.py
├── train_lgbm.py
├── evaluation.py
├── shap_analysis.py
└── strategy_analysis.py
```

---

## 核心成果

| 模型 | CV AUC | 测试集 AUC | KS | Gini |
|------|--------|-----------|-----|------|
| Logistic Regression | 0.7718 | 0.774 | 0.413 | 0.549 |
| XGBoost | 0.7859 | 0.839 | 0.518 | 0.678 |
| **LightGBM** | **0.7836** | **0.842** | **0.523** | **0.685** |

### SHAP 特征重要性 Top 5

| 特征 | 含义 | SHAP 均值 |
|------|------|----------|
| EXT_SOURCE_MEAN | 第三方信用评分均值 | 0.361 |
| EXT_SOURCE_SUM | 信用评分加总 | 0.121 |
| CODE_GENDER | 性别 | 0.111 |
| INS_DPD_RATIO | 历史分期逾期比例 | 0.079 |
| DAYS_EMPLOYED | 工作年限 | 0.058 |

### 五档风险分层策略

| 档位 | 违约概率 | 客户占比 | 违约率 | 决策 |
|------|---------|---------|-------|------|
| A（极优）| 0~10% | 7.8% | 0.09% | 直接通过，利率 -1.5% |
| B（优质）| 10~20% | 18.3% | 0.55% | 直接通过，利率 -0.5% |
| C（中等）| 20~40% | 32.9% | 2.81% | 人工审核，基准利率 |
| D（高风险）| 40~60% | 22.2% | 8.85% | 人工审核，利率 +2% |
| E（拒绝）| >60% | 18.9% | 26.9% | 直接拒绝 |

A~D 四档合计预期净利润：**约 54 亿元**（基于 10 万贷款额 × 2 年期假设）

---

## 快速开始

### 1. 下载数据

前往 [Kaggle 竞赛页面](https://www.kaggle.com/competitions/home-credit-default-risk/data) 下载全部数据，放入 `credit_risk_project/data/` 目录：

```
credit_risk_project/data/
├── application_train.csv
├── bureau.csv
├── bureau_balance.csv
├── previous_application.csv
├── POS_CASH_balance.csv
├── installments_payments.csv
└── credit_card_balance.csv
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 按顺序执行 Notebook

```
01 → 02 → 03 → 04 → 05 → 06 → 07 → 08 → 09
```

每个 Notebook 顶部都标注了前置依赖。

---

## 技术栈

`Python` · `pandas` · `SQL` · `scikit-learn` · `XGBoost` · `LightGBM` · `SHAP` · `Matplotlib` · `Jupyter`
