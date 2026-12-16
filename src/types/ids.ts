export type ModelAlgorithm =
  | 'decision_tree'
  | 'random_forest'
  | 'xgboost'
  | 'isolation_forest';

export type RiskLevel = 'Low' | 'Medium' | 'High' | 'Critical';

export type AnalystVerdict = 'confirmed_threat' | 'false_positive' | 'reclassified';

export interface ColumnProfile {
  name: string;
  nullOrNaNCount: number;
  infinityCount: number;
  mean: number;
  std: number;
  min: number;
  max: number;
  droppedReason?: string;
}

export interface DatasetMetadata {
  id: string;
  name: string;
  uploadedAt: string;
  totalRowsInFile: number;
  retainedRows: number;
  trainRows: number;
  testRows: number;
  originalFeatureCount: number;
  selectedFeatureCount: number;
  featureNames: string[];
  droppedColumns: { name: string; reason: string }[];
  infinityCellsHandled: number;
  nanCellsHandled: number;
  missingPolicy: 'impute_median' | 'drop_rows';
  scalingMethod: 'none' | 'z_score';
  classDistribution: Record<string, number>;
  labelMapping: Record<string, number>;
  inverseLabelMapping: string[];
  featureProfiles: ColumnProfile[];
  isSyntheticSampleFixture: boolean;
}

export interface PreprocessedDataset {
  metadata: DatasetMetadata;
  featureMeans: number[];
  featureStds: number[];
  featureMedians: number[];
  trainX: number[][];
  trainY: number[];
  testX: number[][];
  testY: number[];
  rawTestRows: { rowIndex: number; originalLabel: string; features: Record<string, number> }[];
}

export interface ClassMetric {
  label: string;
  support: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface ModelEvaluationMetrics {
  accuracy: number;
  macroPrecision: number;
  macroRecall: number;
  macroF1: number;
  weightedF1: number;
  falsePositiveRate: number;
  confusionMatrix: number[][];
  labels: string[];
  perClass: ClassMetric[];
  anomalyThreshold?: number;
  meanBenignAnomalyScore?: number;
  meanAttackAnomalyScore?: number;
}

export interface TrainedModelRecord {
  id: string;
  datasetId: string;
  algorithm: ModelAlgorithm;
  displayName: string;
  createdAt: string;
  trainingTimeMs: number;
  trainSampleCount: number;
  testSampleCount: number;
  hyperparameters: Record<string, number | string | boolean>;
  metrics: ModelEvaluationMetrics;
  serializedArtifact: string;
  featureNames: string[];
  inverseLabelMapping: string[];
  notes?: string;
}

export interface ShapContribution {
  feature: string;
  featureValue: number;
  shapValue: number;
  absImpact: number;
  direction: 'increases_risk' | 'decreases_risk';
}

export interface RiskBreakdown {
  score: number;
  level: RiskLevel;
  supervisedAttackProbability: number;
  isolationAnomalyScore: number;
  attackSeverityWeight: number;
  driftPenalty: number;
  recommendedAction: string;
}

export interface FlowPredictionRecord {
  id: string;
  datasetId: string;
  modelId: string;
  algorithm: ModelAlgorithm;
  rowIndex: number;
  predictedLabel: string;
  actualLabel: string | null;
  attackProbability: number;
  classProbabilities: Record<string, number>;
  isolationScore: number;
  isAnomaly: boolean;
  risk: RiskBreakdown;
  explainability: {
    method: 'TreeSHAP (Exact)' | 'Marginal Perturbation SHAP';
    baseValue: number;
    predictedValue: number;
    topContributions: ShapContribution[];
  };
  featureSummary: Record<string, number>;
  feedback?: AnalystFeedbackRecord;
  createdAt: string;
}

export interface AdwinDriftEvent {
  id: string;
  streamName: string;
  stepIndex: number;
  timestamp: string;
  previousMean: number;
  newMean: number;
  deltaMagnitude: number;
  windowLengthBefore: number;
  windowLengthAfter: number;
  confidenceDelta: number;
}

export interface AdwinStreamSnapshot {
  streamName: string;
  totalObservations: number;
  currentWindowSize: number;
  currentMean: number;
  currentVariance: number;
  driftCount: number;
  lastDriftAt: string | null;
  recentValues: { step: number; value: number; mean: number; driftDetected: boolean }[];
}

export interface AnalystFeedbackRecord {
  id: string;
  predictionId: string;
  datasetId: string;
  verdict: AnalystVerdict;
  correctedLabel: string;
  notes: string;
  wasPredictionCorrect: boolean;
  createdAt: string;
}
