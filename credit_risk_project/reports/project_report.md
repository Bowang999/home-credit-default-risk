# Home Credit Default Risk 风控建模项目报告

**生成时间**: 2026-06-13 15:02:29

---

## 一、项目背景

Home Credit Default Risk 数据集包含 30 万+申请人的历史信贷数据，
目标是预测客户违约概率，用于信贷审批决策。
本项目模拟真实互联网消费金融（蚂蚁集团、京东科技等）的风控建模全流程。

## 二、数据介绍

| 数据表 | 说明 |
|--------|------|
| application_train | 主申请表（307,511 条） |
| bureau | 征信局历史贷款 |
| bureau_balance | 征信月度状态 |
| previous_application | 历史申请记录 |
| POS_CASH_balance | POS 贷款月度状态 |
| installments_payments | 分期还款记录 |
| credit_card_balance | 信用卡月度状态 |

## 三、特征工程

构建了 200+ 风控特征，覆盖：
- 时间特征：年龄、工龄、最近贷款时间
- 比例特征：信贷比、年金比、还款率
- 行为特征：贷款次数、逾期次数、历史违约率
- EXT_SOURCE 交互特征
- 类别变量 Label Encoding + Frequency Encoding

## 四、模型训练与评估

```
              model  accuracy  precision   recall       f1      auc       ks     gini
Logistic Regression  0.704394   0.173607 0.707875 0.278830 0.774354 0.412885 0.548708
            XGBoost  0.922936   0.760277 0.066304 0.121971 0.839211 0.517992 0.678422
           LightGBM  0.753999   0.214384 0.768338 0.335231 0.842340 0.523452 0.684679
```

## 五、风险策略设计

```
tier_label  customer_pct  default_rate decision  interest_rate
  A 级 (极优)          7.78          0.09     直接通过           10.5
  B 级 (优质)         18.29          0.55     直接通过           11.5
  C 级 (中等)         32.92          2.81     人工审核           12.0
 D 级 (高风险)         22.16          8.85     人工审核           14.0
  E 级 (拒绝)         18.86         26.92     直接拒绝           12.0
```

## 六、主要发现

1. **EXT_SOURCE_2/3** 是最重要的信用评分特征
2. **工作年限（DAYS_EMPLOYED）** 与违约风险负相关
3. **信用卡利用率（CC_UTILIZATION_RATIO）** 高的客户违约率更高
4. **历史逾期比例（INS_DPD_RATIO）** 直接反映还款行为
5. LightGBM 模型在 AUC 和 KS 指标上均优于其他模型

## 七、后续建议

1. 定期监控 PSI，检测特征分布漂移
2. 添加实时行为数据（App 使用频率、授权信息）
3. 构建 A/B 测试框架验证策略效果
4. 部署在线评分 API（Flask/FastAPI）

---
*报告自动生成 | Home Credit Default Risk 风控建模项目*