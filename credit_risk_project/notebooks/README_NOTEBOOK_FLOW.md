# 🎯 风控建模项目 - Notebook 执行流程

> 这是一个**分阶段式 Jupyter Notebook 项目**，让你能像写代码一样交互式地执行风控建模的完整流程。

## 📋 执行顺序（从上到下）

### 1️⃣ `01_sql_data_processing.ipynb` - SQL 数据处理与加载
**目标**：连接数据库、验证数据导入、展示原始数据

**主要操作**：
- MySQL 数据库连接测试
- CSV 数据加载（备选方案）
- 原始数据统计与概览
- 数据库表结构验证

**输出**：原始数据 DataFrame（加载到内存）

**执行时间**：5-10 分钟

---

### 2️⃣ `02_data_cleaning.ipynb` - 数据清洗与质量检查
**目标**：清洗数据、检测异常、生成数据质量报告

**主要操作**：
- 缺失值分析与处理
- 异常值检测
- 重复值检测与删除
- 数据类型转换
- 内存优化
- 生成质量报告

**输出**：
- `reports/data_quality_summary.csv` - 数据质量摘要
- `reports/stats_*.csv` - 各表统计信息

**执行时间**：10-15 分钟

---

### 3️⃣ `03_feature_engineering.ipynb` - 特征工程
**目标**：构建 100+ 个风控特征，输出特征矩阵

**主要操作**：
- 数值聚合特征（mean, max, min, std, sum）
- 比例特征（信贷比、年金比等）
- 行为特征（贷款次数、逾期次数等）
- 时间特征（年龄、工龄等）
- 类别变量编码（Label Encoding、Frequency Encoding）

**输出**：
- `outputs/model_features.parquet` - 特征矩阵（307,511 行 × 50+ 特征）
- `outputs/feature_distributions.png` - 特征分布图

**执行时间**：15-20 分钟

---

### 4️⃣ `04_traditional_scorecard.ipynb` - 传统评分卡模型
**目标**：构建 Logistic Regression 评分卡、计算特征系数

**主要操作**：
- Logistic Regression 训练（Stratified 5-Fold CV）
- 模型系数提取
- 特征重要性排序
- 评分规则说明

**输出**：
- `models/logistic_regression_model.joblib` - 训练的评分卡模型
- `reports/scorecard_coefficients.csv` - 模型系数表
- `reports/logistic_regression_cv_results.csv` - 交叉验证结果

**执行时间**：10-15 分钟

---

### 5️⃣ `05_machine_learning_models.ipynb` - 机器学习模型
**目标**：训练 XGBoost 和 LightGBM，与基础模型对标

**主要操作**：
- XGBoost 模型训练（Stratified 5-Fold CV + Early Stopping）
- LightGBM 模型训练（Stratified 5-Fold CV + Early Stopping）
- 模型保存

**输出**：
- `models/xgboost_model.joblib` - XGBoost 模型
- `models/lightgbm_model.joblib` - LightGBM 模型
- 各模型的交叉验证结果

**执行时间**：30-50 分钟（取决于样本量和参数）

---

### 6️⃣ `06_model_evaluation.ipynb` - 模型评估与对比
**目标**：用 AUC、KS、Gini 等指标全面评估模型性能

**主要操作**：
- 加载所有训练的模型
- 生成预测概率
- 计算 AUC、KS、Gini、精度、召回率、F1 等
- 绘制 ROC、PR、KS、Lift、Gain 曲线
- 模型性能对比表

**输出**：
- `reports/model_comparison.csv` - 模型对比指标
- `outputs/roc_curve.png`, `ks_curve.png`, `lift_curve.png` 等 - 评估曲线
- `reports/evaluation_report_*.csv` - 各模型详细评估

**执行时间**：10-15 分钟

---

### 7️⃣ `07_shap_explanation.ipynb` - SHAP 模型解释
**目标**：用 SHAP 值解释最优模型（LightGBM）的预测

**主要操作**：
- 计算 SHAP 值
- 生成 SHAP 摘要图（Summary Plot）
- 特征重要性排序
- 特征依赖性分析

**输出**：
- `outputs/shap_summary_lightgbm.png` - SHAP 摘要图
- `reports/shap_feature_importance_lightgbm.csv` - SHAP 特征重要性表

**执行时间**：15-25 分钟（SHAP 计算较耗时）

---

### 8️⃣ `08_risk_strategy_design.ipynb` - 风险策略设计
**目标**：基于模型预测结果设计风险分层与利率策略

**主要操作**：
- 风险等级划分（高、中、低）
- 利率调整策略
- 额度管理建议
- 成本收益分析

**输出**：
- `reports/risk_strategy_summary.csv` - 风险策略表

**执行时间**：5-10 分钟

---

### 9️⃣ `09_project_report.ipynb` - 项目报告生成
**目标**：汇总所有结果，生成最终 Markdown 报告

**主要操作**：
- 汇总关键指标
- 生成执行总结
- 输出建议与后续行动

**输出**：
- `reports/project_report.md` - 最终项目报告

**执行时间**：2-5 分钟

---

## 🚀 快速开始

### 方案 A：顺序执行所有 Notebook（推荐）
```bash
# 在 VS Code 中依次打开并执行：
1. notebooks/01_sql_data_processing.ipynb
2. notebooks/02_data_cleaning.ipynb
3. notebooks/03_feature_engineering.ipynb
4. notebooks/04_traditional_scorecard.ipynb
5. notebooks/05_machine_learning_models.ipynb
6. notebooks/06_model_evaluation.ipynb
7. notebooks/07_shap_explanation.ipynb
8. notebooks/08_risk_strategy_design.ipynb
9. notebooks/09_project_report.ipynb
```

**总耗时**：约 90-150 分钟（取决于硬件和样本量）

### 方案 B：快速体验（跳过长时间训练）
如果你只想快速体验项目流程：
1. 执行 01-04（基础评分卡）
2. 跳过 05（长时间 ML 训练）
3. 执行 06-09（评估与报告）

---

## 📂 项目文件结构

```
credit_risk_project/
├── notebooks/                      # Jupyter Notebook 目录
│   ├── 01_sql_data_processing.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_traditional_scorecard.ipynb
│   ├── 05_machine_learning_models.ipynb
│   ├── 06_model_evaluation.ipynb
│   ├── 07_shap_explanation.ipynb
│   ├── 08_risk_strategy_design.ipynb
│   ├── 09_project_report.ipynb
│   └── README_NOTEBOOK_FLOW.md     # 本文件
│
├── data/                           # 原始数据（CSV）
│   ├── application_train.csv
│   ├── application_test.csv
│   ├── bureau.csv
│   └── ...
│
├── sql/                            # SQL 脚本
│   ├── create_tables.sql
│   ├── load_data.sql
│   └── feature_aggregation.sql
│
├── outputs/                        # 模型输出
│   ├── model_features.parquet      # 特征矩阵
│   ├── roc_curve.png
│   ├── ks_curve.png
│   └── ...
│
├── models/                         # 保存的模型
│   ├── logistic_regression_model.joblib
│   ├── xgboost_model.joblib
│   └── lightgbm_model.joblib
│
├── reports/                        # 报告与分析结果
│   ├── data_quality_summary.csv
│   ├── model_comparison.csv
│   ├── project_report.md
│   └── ...
│
├── src/                            # Python 工具模块
│   ├── __init__.py
│   └── utils.py
│
├── requirements.txt                # 依赖包
└── README.md                       # 主项目说明
```

---

## 💡 关键特点

✅ **分阶段设计**：每个 Notebook 独立且可重复运行  
✅ **交互式体验**：像编写代码一样逐步探索  
✅ **完整的风控流程**：从数据到模型到策略的全套体系  
✅ **多模型对比**：LR、XGBoost、LightGBM 三大模型  
✅ **深度解释**：SHAP 模型解释与特征分析  
✅ **业务应用**：风险策略与成本收益分析  

---

## 📊 预期输出

### 模型性能
- Logistic Regression AUC：~0.75
- XGBoost AUC：~0.76-0.77
- LightGBM AUC：~0.77-0.78

### 关键特征
- Top 5 重要特征通常包括：
  - 外部评分（EXT_SOURCE）
  - 贷款计数特征
  - 收入比例
  - 逾期历史

### 风险分层
- 高风险客户（得分 < 0.3）
- 中风险客户（0.3 ≤ 得分 ≤ 0.7）
- 低风险客户（得分 > 0.7）

---

## 🛠️ 常见问题

**Q: 如果某个 Notebook 执行失败怎么办？**  
A: 检查前置 Notebook 是否已执行完成，或查看错误日志。大部分错误可通过重新安装依赖解决。

**Q: 可以修改超参数吗？**  
A: 可以！在模型训练 Notebook 中直接修改参数字典即可重新训练。

**Q: 如何使用已训练的模型进行新预测？**  
A: 在 06_model_evaluation.ipynb 中加载模型后，用 `model.predict_proba(new_data)` 进行预测。

---

**最后更新**：2026-06-13  
**项目作者**：Home Credit Risk 建模团队
