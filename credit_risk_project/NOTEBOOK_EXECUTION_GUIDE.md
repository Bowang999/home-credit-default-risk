# Notebook 执行指南

## 🎯 一句话总结

这是一个**9 阶段 Jupyter Notebook 项目**，让你能交互式地执行完整的风控建模流程：
**SQL → 清洗 → 特征 → 评分卡 → ML模型 → 评估 → 解释 → 策略 → 报告**

---

## 📌 核心执行流程

```
01 SQL数据处理
    ↓
02 数据清洗
    ↓
03 特征工程 ← 生成模型特征矩阵
    ↓
04 评分卡 ← Logistic Regression 基础模型
    ↓
05 ML模型 ← XGBoost + LightGBM 高级模型
    ↓
06 模型评估 ← AUC、KS、Gini 等指标 + 曲线
    ↓
07 SHAP解释 ← 特征贡献度与模型可解释性
    ↓
08 风险策略 ← 风险分层与定价规则
    ↓
09 项目报告 ← 汇总所有结果与建议
```

---

## 🚀 快速启动

### 第一次运行

```bash
# 1. 打开 VS Code，进入项目目录
cd c:\Users\HP\Desktop\home-credit-default-risk\credit_risk_project

# 2. 按顺序打开 Notebook（点击 notebooks 文件夹中的各文件）
notebooks/
  ├─ 01_sql_data_processing.ipynb        ← 从这里开始
  ├─ 02_data_cleaning.ipynb
  ├─ 03_feature_engineering.ipynb
  ├─ ...
  └─ 09_project_report.ipynb             ← 到这里结束

# 3. 在每个 Notebook 中：
#    - 按 Ctrl+Enter 逐个执行 Cell
#    - 观察输出结果
#    - 修改参数（可选）后重新执行
```

### 执行时间预估

| Notebook | 阶段 | 预计耗时 | 是否必须 |
|----------|------|--------|--------|
| 01 | SQL 数据处理 | 5-10 分钟 | ⭐⭐⭐ |
| 02 | 数据清洗 | 10-15 分钟 | ⭐⭐⭐ |
| 03 | 特征工程 | 15-20 分钟 | ⭐⭐⭐ |
| 04 | 评分卡 | 10-15 分钟 | ⭐⭐⭐ |
| 05 | ML 模型 | **30-50 分钟** | ⭐⭐⭐ |
| 06 | 模型评估 | 10-15 分钟 | ⭐⭐⭐ |
| 07 | SHAP 解释 | 15-25 分钟 | ⭐⭐ |
| 08 | 风险策略 | 5-10 分钟 | ⭐⭐ |
| 09 | 项目报告 | 2-5 分钟 | ⭐ |

**总耗时**：约 100-150 分钟（取决于硬件）

---

## 🎓 各 Notebook 详解

### 1️⃣ 01_sql_data_processing.ipynb
**功能**：数据导入与基础统计

**关键操作**：
- MySQL 连接测试
- CSV 文件加载
- 原始数据行数、列数、缺失值统计

**输出示例**：
```
✓ application_train 已加载: (307511 行, 122 列)
✓ 缺失值最多的 5 列: ...
```

---

### 2️⃣ 02_data_cleaning.ipynb
**功能**：数据质量检查与清洗

**关键输出**：
- `reports/data_quality_summary.csv` - 各表的行数、缺失率、重复率
- `reports/stats_*.csv` - 统计信息表

**示例结果**：
```
application_train:
  - 总行数: 307,511
  - 缺失比例: 20%
  - 重复值: 0
```

---

### 3️⃣ 03_feature_engineering.ipynb
**功能**：特征构建（最重要的一步！）

**关键输出**：
- `outputs/model_features.parquet` - 特征矩阵
- `outputs/feature_distributions.png` - 分布图

**输出示例**：
```
✓ 特征矩阵: 307,511 × 52 (50 特征 + SK_ID_CURR + TARGET)
✓ 缺失值总数: 1,282,318 (将在模型训练时填充)
```

---

### 4️⃣ 04_traditional_scorecard.ipynb
**功能**：Logistic Regression 评分卡

**关键输出**：
- `models/logistic_regression_model.joblib` - 保存的模型
- `reports/scorecard_coefficients.csv` - 模型系数与特征重要性

**示例结果**：
```
Top 5 重要特征:
  1. EXT_SOURCE_3: -0.0542
  2. bureau_credit_mean: -0.0081
  3. prev_app_count: 0.0073
  ...

CV AUC: 0.7525 (mean across 5 folds)
```

---

### 5️⃣ 05_machine_learning_models.ipynb
**功能**：高级 ML 模型训练（最耗时！）

**关键输出**：
- `models/xgboost_model.joblib`
- `models/lightgbm_model.joblib`

**示例日志**：
```
训练 XGBoost...
  [1]  valid-auc:0.744
  [2]  valid-auc:0.751
  ...
  [100] valid-auc:0.764
✓ 最优轮次: 95, 最优 AUC: 0.7654

训练 LightGBM...
  [1]  valid_0-auc:0.749
  ...
  [150] valid_0-auc:0.769
✓ 最优轮次: 142, 最优 AUC: 0.7691
```

---

### 6️⃣ 06_model_evaluation.ipynb
**功能**：模型性能对标

**关键输出**：
- `reports/model_comparison.csv` - 模型指标表
- `outputs/{roc,ks,lift,gain}_curve.png` - 评估曲线

**模型对比示例**：
```
| Model | AUC | KS | Gini | F1 |
|-------|-----|----|----- |----|
| LR | 0.7525 | 0.4823 | 0.5050 | 0.42 |
| XGB | 0.7645 | 0.5012 | 0.5290 | 0.46 |
| LGBM | 0.7691 | 0.5158 | 0.5382 | 0.47 |

🏆 最优模型: LGBM (LightGBM)
```

---

### 7️⃣ 07_shap_explanation.ipynb
**功能**：模型可解释性分析

**关键输出**：
- `outputs/shap_summary_lightgbm.png` - SHAP 摘要图
- `reports/shap_feature_importance_lightgbm.csv` - SHAP 特征排名

**示例**：
```
SHAP 特征重要性 Top 10:
  1. EXT_SOURCE_1: 0.2145
  2. prev_credit_mean: 0.1823
  3. bureau_credit_max: 0.1567
  ...
```

---

### 8️⃣ 08_risk_strategy_design.ipynb
**功能**：风险分层与定价策略

**关键输出**：
- `reports/risk_strategy_summary.csv` - 风险策略表

**示例**：
```
| 风险等级 | 得分范围 | 客户比例 | 违约率 | 建议利率调整 |
|---------|---------|---------|------|-----------|
| 高风险 | 0.0-0.3 | 18% | 12% | +3% |
| 中风险 | 0.3-0.7 | 62% | 4% | 基准 |
| 低风险 | 0.7-1.0 | 20% | 1% | -1% |
```

---

### 9️⃣ 09_project_report.ipynb
**功能**：最终报告生成

**关键输出**：
- `reports/project_report.md` - Markdown 格式报告

**报告包含**：
- ✓ 数据统计摘要
- ✓ 模型性能对标
- ✓ 最优模型选择
- ✓ 关键洞察
- ✓ 后续建议

---

## ⚠️ 常见问题

### Q1: 模型训练失败，显示 "所有 fits 失败"
**原因**：特征中有 NaN 未被填充  
**解决**：Pipeline 中已添加 SimpleImputer，重新运行即可

### Q2: SHAP 计算很慢（超过 30 分钟）
**原因**：SHAP 计算 30 万行数据比较耗时  
**解决**：可减少样本量（在代码中修改 `.iloc[:10000]`）

### Q3: 想修改模型超参数怎么办？
**解决**：在 05_machine_learning_models.ipynb 中直接修改参数，然后重新执行

### Q4: 已有训练好的模型，如何跳过重新训练？
**解决**：直接运行 06_model_evaluation.ipynb，会自动加载 `models/` 中的模型

---

## 🎯 项目完成后

1. **生成的关键文件**：
   - `models/` - 3 个已训练的模型
   - `reports/project_report.md` - 最终报告
   - `outputs/` - 所有曲线与可视化

2. **如何部署模型**：
   ```python
   import joblib
   model = joblib.load('models/lightgbm_model.joblib')
   predictions = model.predict_proba(new_data)
   ```

3. **如何分享结果**：
   - 将 `reports/project_report.md` 分享给利益相关者
   - 在报告中引用 `outputs/*.png` 中的曲线

---

**祝你执行顺利！** 🎉
