export type Decision = "APPROVED" | "REVIEW" | "REJECTED";
export type RiskLabel = "LOW RISK" | "MEDIUM RISK" | "HIGH RISK";

export interface BehavioralFactor {
  factor: string;
  points: number;
  detail: string;
}

export interface AssessmentInput {
  name: string;
  age: number;
  monthly_income: number;
  annual_income: number;
  spending_score: number;
  debt_ratio: number;
  utilization: number;
  dependents: number;
  credit_lines: number;
  real_estate_loans: number;
  late_30_59: number;
  late_60_89: number;
  late_90: number;
  loan_amount: number;
}

export interface Assessment extends AssessmentInput {
  id: number;
  created_at: string;
  loan_to_income: number | null;
  behavioral_score: number;
  behavioral_label: RiskLabel;
  behavioral_factors: BehavioralFactor[] | null;
  default_score: number;
  default_label: RiskLabel;
  segment: string;
  recommendation: Decision;
  reason: string | null;
  final_decision: "APPROVED" | "REJECTED" | null;
  reviewer_note: string | null;
  reviewed_at: string | null;
  /** final_decision if a reviewer decided, otherwise the model recommendation */
  status: Decision;
  processing_ms?: number;
}

export interface ModelInfo {
  loaded: boolean;
  /** Not loaded yet, but available: it loads automatically on first use. */
  lazy?: boolean;
  note?: string;
  error?: string;
  name: string;
  dataset: string;
  algorithm?: string;
  n_estimators?: number;
  n_clusters?: number;
  features?: string[];
  top_features?: { feature: string; importance: number }[];
  cluster_centers?: { segment: string; annual_income_k: number; spending_score: number }[];
  reported_metrics: Record<string, number>;
}

export interface SystemStatus {
  models: { default: ModelInfo; segment: ModelInfo; fraud: ModelInfo };
  fraud_dataset: { loaded: boolean; source: string | null; error: string | null; transactions: number; fraud_cases: number };
  segments: Record<string, string>;
  server_time: string;
}

export interface FraudSignal {
  feature: string;
  importance: number;
  value: number;
  z_score: number;
}

export interface Screening {
  id: number;
  created_at: string;
  txn_id: string;
  dataset_row: number;
  amount: number;
  txn_time: string;
  channel: string;
  risk_score: number;
  predicted: 0 | 1;
  actual: 0 | 1;
  signals?: FraudSignal[];
  processing_ms?: number;
}

export interface ScreeningTotals {
  total: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  blocked_amount: number;
}
