-- 构建用户层面特征表 customer_feature_table

USE home_credit_risk;

DROP TABLE IF EXISTS customer_feature_table;
CREATE TABLE customer_feature_table AS
SELECT
  a.SK_ID_CURR,
  COUNT(DISTINCT p.SK_ID_PREV) AS historical_application_count,
  AVG(p.AMT_CREDIT) AS historical_credit_mean,
  MAX(p.AMT_CREDIT) AS historical_credit_max,
  MIN(p.AMT_CREDIT) AS historical_credit_min,
  SUM(CASE WHEN p.NAME_CONTRACT_STATUS = 'Refused' THEN 1 ELSE 0 END) AS historical_reject_count,
  SUM(CASE WHEN p.NAME_CONTRACT_STATUS = 'Approved' THEN 1 ELSE 0 END) AS historical_approved_count,
  SUM(CASE WHEN p.NAME_CONTRACT_STATUS = 'Refused' THEN 0 ELSE 1 END) AS historical_loan_count,
  SUM(CASE WHEN p.NAME_CONTRACT_STATUS = 'Approved' AND p.DAYS_DECISION < 0 THEN 1 ELSE 0 END) AS recent_application_count,
  SUM(CASE WHEN b.CREDIT_ACTIVE = 'Closed' THEN 1 ELSE 0 END) AS historical_closed_loan_count,
  SUM(CASE WHEN b.CREDIT_ACTIVE = 'Active' THEN 1 ELSE 0 END) AS historical_active_loan_count,
  SUM(CASE WHEN b.CREDIT_DAY_OVERDUE > 0 THEN 1 ELSE 0 END) AS historical_overdue_count,
  AVG(b.AMT_CREDIT_SUM) AS bureau_credit_mean,
  MAX(b.AMT_CREDIT_SUM) AS bureau_credit_max,
  MIN(b.AMT_CREDIT_SUM) AS bureau_credit_min,
  SUM(CASE WHEN b.AMT_CREDIT_SUM_OVERDUE > 0 THEN 1 ELSE 0 END) AS bureau_overdue_count,
  SUM(CASE WHEN b.CREDIT_ACTIVE = 'Active' AND b.AMT_CREDIT_SUM_OVERDUE = 0 THEN 1 ELSE 0 END) AS bureau_clean_active_count,
  SUM(CASE WHEN p.NAME_CONTRACT_STATUS = 'Refused' THEN 1 ELSE 0 END) / NULLIF(COUNT(p.SK_ID_PREV), 0) AS historical_refuse_rate,
  MAX(p.DAYS_DECISION) AS latest_application_days_ago,
  AVG(p.AMT_APPLICATION) AS avg_application_amount,
  AVG(IFNULL(i.AMT_PAYMENT, 0) / NULLIF(i.AMT_INSTALMENT, 1)) AS avg_payment_ratio,
  SUM(CASE WHEN pc.STATUS IN ('2', '3', '4', '5') THEN 1 ELSE 0 END) AS pos_overdue_count,
  AVG(cc.AMT_BALANCE) AS avg_credit_card_balance,
  MAX(cc.MONTHS_BALANCE) AS latest_credit_card_months,
  SUM(CASE WHEN ib.STATUS = '2' THEN 1 ELSE 0 END) AS bureau_balance_overdue_count
FROM application_train a
LEFT JOIN previous_application p ON a.SK_ID_CURR = p.SK_ID_CURR
LEFT JOIN bureau b ON a.SK_ID_CURR = b.SK_ID_CURR
LEFT JOIN bureau_balance ib ON b.SK_ID_BUREAU = ib.SK_ID_BUREAU
LEFT JOIN POS_CASH_balance pc ON a.SK_ID_CURR = pc.SK_ID_CURR
LEFT JOIN credit_card_balance cc ON a.SK_ID_CURR = cc.SK_ID_CURR
LEFT JOIN installments_payments i ON a.SK_ID_CURR = i.SK_ID_CURR
GROUP BY a.SK_ID_CURR;

-- 增加窗口函数特征
ALTER TABLE customer_feature_table
ADD COLUMN application_rank INT DEFAULT NULL;

UPDATE customer_feature_table cf
JOIN (
  SELECT
    SK_ID_CURR,
    ROW_NUMBER() OVER (PARTITION BY SK_ID_CURR ORDER BY MAX(DAYS_DECISION) DESC) AS last_application_rank
  FROM previous_application
  GROUP BY SK_ID_CURR
) w ON cf.SK_ID_CURR = w.SK_ID_CURR
SET cf.application_rank = w.last_application_rank;

-- 特征复核: 最近贷款距离今天时间、分期金额、还款比例
ALTER TABLE customer_feature_table
ADD COLUMN avg_installment_amount DOUBLE DEFAULT NULL,
ADD COLUMN avg_installment_payment_ratio DOUBLE DEFAULT NULL;

UPDATE customer_feature_table cf
JOIN (
  SELECT
    SK_ID_CURR,
    AVG(AMT_INSTALMENT) AS avg_installment_amount,
    AVG(AMT_PAYMENT / NULLIF(AMT_INSTALMENT, 0)) AS avg_installment_payment_ratio
  FROM installments_payments
  GROUP BY SK_ID_CURR
) f ON cf.SK_ID_CURR = f.SK_ID_CURR
SET cf.avg_installment_amount = f.avg_installment_amount,
    cf.avg_installment_payment_ratio = f.avg_installment_payment_ratio;
