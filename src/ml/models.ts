import { randomUUID } from 'node:crypto';
import { DecisionTreeClassifier } from 'ml-cart';
import { RandomForestClassifier } from 'ml-random-forest';
import { IsolationForest } from 'isolation-forest';
import type {
  ClassMetric,
  ModelAlgorithm,
  ModelEvaluationMetrics,
  PreprocessedDataset,
  TrainedModelRecord,
} from '../types/ids.ts';
import {
  buildAnnotatedTree,
  computeExactTreeShap,
  computeMarginalShap,
  type AnnotatedTreeNode,
  type CartRawNode,
} from './treeShap.ts';

interface XgboostBooster {
  train: (X: number[][], y: number[]) => void;
  predict: (X: number[][]) => number[] | number[][];
  free: () => void;
}
interface XgboostConstructor {
  new (params: Record<string, unknown>): XgboostBooster;
  load: (modelObj: unknown) => XgboostBooster;
}

let cachedXgboostClass: XgboostConstructor | null = null;
async function loadXgboostClass(): Promise<XgboostConstructor> {
  if (cachedXgboostClass) return cachedXgboostClass;
  const mod = await import('ml-xgboost');
  const resolved = await (mod.default ?? mod);
  cachedXgboostClass = resolved as unknown as XgboostConstructor;
  return cachedXgboostClass;
}

export function computeEvaluationMetrics(
  yTrue: number[],
  yPred: number[],
  labels: string[],
): ModelEvaluationMetrics {
  const numClasses = labels.length;
  const cm: number[][] = Array.from({ length: numClasses }, () =>
    new Array<number>(numClasses).fill(0),
  );

  let correct = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const t = yTrue[i];
    const p = yPred[i];
    if (t >= 0 && t < numClasses && p >= 0 && p < numClasses) {
      cm[t][p] += 1;
      if (t === p) correct += 1;
    }
  }

  const perClass: ClassMetric[] = [];
  let sumPrecision = 0;
  let sumRecall = 0;
  let sumF1 = 0;
  let weightedF1Sum = 0;
  const totalSupport = Math.max(1, yTrue.length);

  for (let c = 0; c < numClasses; c++) {
    const tp = cm[c][c];
    let fp = 0;
    let fn = 0;
    let support = 0;
    for (let i = 0; i < numClasses; i++) {
      support += cm[c][i];
      if (i !== c) {
        fp += cm[i][c];
        fn += cm[c][i];
      }
    }
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

    perClass.push({
      label: labels[c],
      support,
      precision: Number(precision.toFixed(4)),
      recall: Number(recall.toFixed(4)),
      f1: Number(f1.toFixed(4)),
    });

    sumPrecision += precision;
    sumRecall += recall;
    sumF1 += f1;
    weightedF1Sum += f1 * support;
  }

  // False positive rate with respect to BENIGN (index 0 if present)
  const benignIdx = labels.findIndex((l) => l === 'BENIGN');
  let falsePositiveRate = 0;
  if (benignIdx !== -1) {
    const benignTotal = cm[benignIdx].reduce((a, b) => a + b, 0);
    const benignMisclassifiedAsAttack = benignTotal - cm[benignIdx][benignIdx];
    falsePositiveRate = benignTotal > 0 ? benignMisclassifiedAsAttack / benignTotal : 0;
  }

  return {
    accuracy: Number((correct / totalSupport).toFixed(4)),
    macroPrecision: Number((sumPrecision / Math.max(1, numClasses)).toFixed(4)),
    macroRecall: Number((sumRecall / Math.max(1, numClasses)).toFixed(4)),
    macroF1: Number((sumF1 / Math.max(1, numClasses)).toFixed(4)),
    weightedF1: Number((weightedF1Sum / totalSupport).toFixed(4)),
    falsePositiveRate: Number(falsePositiveRate.toFixed(4)),
    confusionMatrix: cm,
    labels,
    perClass,
  };
}

function getTreeAttackProbability(
  rawNode: CartRawNode,
  x: number[],
  attackIndices: Set<number>,
  featureIndexMap?: number[],
): { probs: number[]; attackProb: number } {
  let node: CartRawNode | undefined = rawNode;
  while (node && node.left && node.right && node.splitColumn !== undefined) {
    const featIdx: number = featureIndexMap
      ? featureIndexMap[node.splitColumn]
      : node.splitColumn;
    node = x[featIdx] < (node.splitValue ?? 0) ? node.left : node.right;
  }
  const dist = node?.distribution?.[0] ?? [];
  let attackProb = 0;
  for (const idx of attackIndices) {
    attackProb += dist[idx] ?? 0;
  }
  return { probs: dist, attackProb: Math.min(1, Math.max(0, attackProb)) };
}

export async function trainAllModelsOnDataset(
  dataset: PreprocessedDataset,
  config?: {
    dtMaxDepth?: number;
    rfEstimators?: number;
    rfMaxDepth?: number;
    xgbIterations?: number;
    xgbMaxDepth?: number;
    ifTrees?: number;
    algorithms?: ModelAlgorithm[];
  },
): Promise<TrainedModelRecord[]> {
  const { trainX, trainY, testX, testY, metadata } = dataset;
  const labels = metadata.inverseLabelMapping;
  const numClasses = labels.length;
  const requested = config?.algorithms ?? [
    'decision_tree',
    'random_forest',
    'xgboost',
    'isolation_forest',
  ];

  // Cap supervised training matrix safely for interactive responsiveness on 2 vCPU Node.js
  const maxTrain = Math.min(trainX.length, 6000);
  const subTrainX = trainX.slice(0, maxTrain);
  const subTrainY = trainY.slice(0, maxTrain);
  const results: TrainedModelRecord[] = [];

  // 1. Decision Tree (ml-cart)
  if (requested.includes('decision_tree')) {
    const start = performance.now();
    const maxDepth = Math.min(18, Math.max(2, config?.dtMaxDepth ?? 10));
    const dt = new DecisionTreeClassifier({
      gainFunction: 'gini',
      maxDepth,
      minNumSamples: 3,
    });
    dt.train(subTrainX, subTrainY);
    const preds = dt.predict(testX) as number[];
    const elapsed = Math.round(performance.now() - start);
    const metrics = computeEvaluationMetrics(testY, preds, labels);

    results.push({
      id: randomUUID(),
      datasetId: metadata.id,
      algorithm: 'decision_tree',
      displayName: 'Decision Tree (CART)',
      createdAt: new Date().toISOString(),
      trainingTimeMs: elapsed,
      trainSampleCount: subTrainX.length,
      testSampleCount: testX.length,
      hyperparameters: { gainFunction: 'gini', maxDepth, minNumSamples: 3 },
      metrics,
      serializedArtifact: JSON.stringify(dt.toJSON()),
      featureNames: metadata.featureNames,
      inverseLabelMapping: labels,
    });
  }

  // 2. Random Forest (ml-random-forest)
  if (requested.includes('random_forest')) {
    const start = performance.now();
    const nEstimators = Math.min(50, Math.max(15, config?.rfEstimators ?? 25));
    const maxDepth = Math.min(16, Math.max(3, config?.rfMaxDepth ?? 10));
    const maxFeatures = Math.max(
      2,
      Math.min(metadata.featureNames.length, Math.round(Math.sqrt(metadata.featureNames.length))),
    );

    const rf = new RandomForestClassifier({
      seed: 42,
      nEstimators,
      maxFeatures,
      replacement: true,
      useSampleBagging: false, // Prevents ml-random-forest collectOOB empty-array crash
      treeOptions: {
        maxDepth,
        minNumSamples: 3,
      },
    });
    rf.train(subTrainX, subTrainY);
    const preds = rf.predict(testX) as number[];
    const elapsed = Math.round(performance.now() - start);
    const metrics = computeEvaluationMetrics(testY, preds, labels);

    results.push({
      id: randomUUID(),
      datasetId: metadata.id,
      algorithm: 'random_forest',
      displayName: 'Random Forest Classifier',
      createdAt: new Date().toISOString(),
      trainingTimeMs: elapsed,
      trainSampleCount: subTrainX.length,
      testSampleCount: testX.length,
      hyperparameters: { nEstimators, maxFeatures, maxDepth, seed: 42 },
      metrics,
      serializedArtifact: JSON.stringify(rf.toJSON()),
      featureNames: metadata.featureNames,
      inverseLabelMapping: labels,
    });
  }

  // 3. XGBoost (ml-xgboost WASM)
  if (requested.includes('xgboost')) {
    const start = performance.now();
    const iterations = Math.min(80, Math.max(10, config?.xgbIterations ?? 35));
    const maxDepth = Math.min(8, Math.max(2, config?.xgbMaxDepth ?? 5));
    const XGBoost = await loadXgboostClass();
    const isBinary = numClasses === 2;

    const booster = new XGBoost({
      booster: 'gbtree',
      objective: isBinary ? 'binary:logistic' : 'multi:softprob',
      ...(isBinary ? {} : { num_class: numClasses }),
      max_depth: maxDepth,
      eta: 0.15,
      min_child_weight: 1,
      subsample: 0.8,
      colsample_bytree: 0.8,
      silent: 1,
      iterations,
    });

    try {
      booster.train(subTrainX, subTrainY);
      const rawOut = booster.predict(testX);
      const preds: number[] = [];

      if (isBinary) {
        const probs = rawOut as number[];
        for (const p of probs) {
          preds.push(p >= 0.5 ? 1 : 0);
        }
      } else {
        const probRows = rawOut as number[][];
        for (const row of probRows) {
          let bestIdx = 0;
          let bestVal = -1;
          for (let c = 0; c < row.length; c++) {
            if (row[c] > bestVal) {
              bestVal = row[c];
              bestIdx = c;
            }
          }
          preds.push(bestIdx);
        }
      }

      const elapsed = Math.round(performance.now() - start);
      const metrics = computeEvaluationMetrics(testY, preds, labels);
      const serialized = JSON.stringify(booster);

      results.push({
        id: randomUUID(),
        datasetId: metadata.id,
        algorithm: 'xgboost',
        displayName: 'XGBoost (WASM GBT)',
        createdAt: new Date().toISOString(),
        trainingTimeMs: elapsed,
        trainSampleCount: subTrainX.length,
        testSampleCount: testX.length,
        hyperparameters: {
          booster: 'gbtree',
          objective: isBinary ? 'binary:logistic' : 'multi:softprob',
          iterations,
          max_depth: maxDepth,
          eta: 0.15,
        },
        metrics,
        serializedArtifact: serialized,
        featureNames: metadata.featureNames,
        inverseLabelMapping: labels,
      });
    } finally {
      booster.free();
    }
  }

  // 4. Isolation Forest (unsupervised anomaly detection)
  if (requested.includes('isolation_forest')) {
    const start = performance.now();
    const nTrees = Math.min(120, Math.max(30, config?.ifTrees ?? 80));
    const benignIdx = labels.findIndex((l) => l === 'BENIGN');

    // Fit Isolation Forest primarily on benign baseline if sufficient samples exist, else full training set
    const benignTrain =
      benignIdx !== -1
        ? subTrainX.filter((_, idx) => subTrainY[idx] === benignIdx)
        : [];
    const fitMatrix =
      benignTrain.length >= 60 ? benignTrain.slice(0, 2500) : subTrainX.slice(0, 2500);

    const toDataObjects = (rows: number[][]) =>
      rows.map((row) => {
        const obj: Record<string, number> = {};
        for (let j = 0; j < row.length; j++) obj[`f${j}`] = row[j];
        return obj;
      });

    const iforest = new IsolationForest(nTrees);
    iforest.fit(toDataObjects(fitMatrix));

    const testScores = iforest.predict(toDataObjects(testX));
    // Calibrate threshold at 92nd percentile of benign training scores (or 0.56 fallback)
    const trainBaselineScores = iforest
      .predict(toDataObjects(fitMatrix.slice(0, 500)))
      .sort((a, b) => a - b);
    const calibratedThreshold =
      trainBaselineScores.length > 10
        ? trainBaselineScores[Math.floor(trainBaselineScores.length * 0.92)]
        : 0.56;

    // Evaluate against binary Benign vs Attack labels
    const binaryLabels = ['BENIGN', 'ANOMALY'];
    const binaryTrue = testY.map((y) => (y === benignIdx ? 0 : 1));
    const binaryPred = testScores.map((s) => (s >= calibratedThreshold ? 1 : 0));
    const metrics = computeEvaluationMetrics(binaryTrue, binaryPred, binaryLabels);

    const benignScores = testScores.filter((_, i) => binaryTrue[i] === 0);
    const attackScores = testScores.filter((_, i) => binaryTrue[i] === 1);
    metrics.anomalyThreshold = Number(calibratedThreshold.toFixed(4));
    metrics.meanBenignAnomalyScore =
      benignScores.length > 0
        ? Number((benignScores.reduce((a, b) => a + b, 0) / benignScores.length).toFixed(4))
        : 0;
    metrics.meanAttackAnomalyScore =
      attackScores.length > 0
        ? Number((attackScores.reduce((a, b) => a + b, 0) / attackScores.length).toFixed(4))
        : 0;

    const elapsed = Math.round(performance.now() - start);
    results.push({
      id: randomUUID(),
      datasetId: metadata.id,
      algorithm: 'isolation_forest',
      displayName: 'Isolation Forest',
      createdAt: new Date().toISOString(),
      trainingTimeMs: elapsed,
      trainSampleCount: fitMatrix.length,
      testSampleCount: testX.length,
      hyperparameters: {
        numberOfTrees: nTrees,
        calibratedThreshold: Number(calibratedThreshold.toFixed(4)),
        fitMode: benignTrain.length >= 60 ? 'benign_baseline' : 'unlabeled_mixed',
      },
      metrics,
      serializedArtifact: JSON.stringify({
        nTrees,
        calibratedThreshold,
        fitMatrixSampleCount: fitMatrix.length,
      }),
      featureNames: metadata.featureNames,
      inverseLabelMapping: binaryLabels,
      notes: 'Evaluated on binary Benign vs. Attack anomaly separation.',
    });
  }

  return results;
}

export async function runPredictionBatchWithExplainability(params: {
  dataset: PreprocessedDataset;
  supervisedModel: TrainedModelRecord;
  isolationModel?: TrainedModelRecord;
  sampleOffset?: number;
  sampleLimit?: number;
}) {
  const { dataset, supervisedModel, isolationModel, sampleOffset = 0, sampleLimit = 40 } = params;
  const labels = supervisedModel.inverseLabelMapping;
  const benignIdx = labels.findIndex((l) => l === 'BENIGN');
  const attackIndices = new Set<number>();
  labels.forEach((_, idx) => {
    if (idx !== benignIdx) attackIndices.add(idx);
  });

  const endIdx = Math.min(dataset.testX.length, sampleOffset + sampleLimit);
  const batchX = dataset.testX.slice(sampleOffset, endIdx);
  const batchY = dataset.testY.slice(sampleOffset, endIdx);
  const batchRaw = dataset.rawTestRows.slice(sampleOffset, endIdx);

  if (batchX.length === 0) {
    return [];
  }

  // Isolation Forest scores
  let isolationScores = new Array<number>(batchX.length).fill(0.5);
  let anomalyThreshold = 0.56;
  if (isolationModel) {
    const parsedMeta = JSON.parse(isolationModel.serializedArtifact) as {
      nTrees: number;
      calibratedThreshold: number;
    };
    anomalyThreshold = parsedMeta.calibratedThreshold ?? 0.56;
    const benignFit =
      benignIdx !== -1
        ? dataset.trainX.filter((_, idx) => dataset.trainY[idx] === benignIdx).slice(0, 1500)
        : dataset.trainX.slice(0, 1500);
    const toDataObjects = (rows: number[][]) =>
      rows.map((row) => {
        const obj: Record<string, number> = {};
        for (let j = 0; j < row.length; j++) obj[`f${j}`] = row[j];
        return obj;
      });
    const iforest = new IsolationForest(parsedMeta.nTrees ?? 80);
    iforest.fit(toDataObjects(benignFit.length >= 30 ? benignFit : dataset.trainX.slice(0, 1000)));
    isolationScores = iforest.predict(toDataObjects(batchX));
  }

  const featureNames = dataset.metadata.featureNames;
  const predictionsOut: {
    rowIndex: number;
    predictedLabel: string;
    actualLabel: string | null;
    attackProbability: number;
    classProbabilities: Record<string, number>;
    isolationScore: number;
    isAnomaly: boolean;
    explainability: {
      method: 'TreeSHAP (Exact)' | 'Marginal Perturbation SHAP';
      baseValue: number;
      predictedValue: number;
      topContributions: ReturnType<typeof computeExactTreeShap>['topContributions'];
    };
    featureSummary: Record<string, number>;
    vectorX: number[];
  }[] = [];

  if (supervisedModel.algorithm === 'decision_tree') {
    const dtJson = JSON.parse(supervisedModel.serializedArtifact);
    const dt = DecisionTreeClassifier.load(dtJson);
    const preds = dt.predict(batchX) as number[];
    const annotatedTree = buildAnnotatedTree(
      dtJson.root as CartRawNode,
      dataset.trainX.slice(0, 2000),
      attackIndices,
    );

    for (let i = 0; i < batchX.length; i++) {
      const predIdx = preds[i];
      const { probs, attackProb } = getTreeAttackProbability(
        dtJson.root as CartRawNode,
        batchX[i],
        attackIndices,
      );
      const classProbabilities: Record<string, number> = {};
      labels.forEach((lbl, cIdx) => {
        classProbabilities[lbl] = Number((probs[cIdx] ?? 0).toFixed(4));
      });
      const shap = computeExactTreeShap({
        trees: [annotatedTree],
        x: batchX[i],
        rawFeatureValues: batchRaw[i].features,
        featureNames,
      });

      predictionsOut.push({
        rowIndex: batchRaw[i].rowIndex,
        predictedLabel: labels[predIdx] ?? 'UNKNOWN',
        actualLabel: labels[batchY[i]] ?? batchRaw[i].originalLabel ?? null,
        attackProbability: Number(attackProb.toFixed(4)),
        classProbabilities,
        isolationScore: Number(isolationScores[i].toFixed(4)),
        isAnomaly: isolationScores[i] >= anomalyThreshold,
        explainability: {
          method: 'TreeSHAP (Exact)',
          ...shap,
        },
        featureSummary: batchRaw[i].features,
        vectorX: batchX[i],
      });
    }
  } else if (supervisedModel.algorithm === 'random_forest') {
    const rfJson = JSON.parse(supervisedModel.serializedArtifact);
    const rf = RandomForestClassifier.load(rfJson);
    const preds = rf.predict(batchX) as number[];
    const estimators: { root: CartRawNode }[] = rfJson.baseModel?.estimators ?? [];
    const indexes: number[][] = rfJson.baseModel?.indexes ?? [];

    const annotatedTrees: AnnotatedTreeNode[] = estimators.map((est, idx) =>
      buildAnnotatedTree(
        est.root,
        dataset.trainX.slice(0, 1500),
        attackIndices,
        indexes[idx],
      ),
    );

    for (let i = 0; i < batchX.length; i++) {
      const predIdx = preds[i];
      const classProbabilities: Record<string, number> = {};
      let attackProb = 0;
      for (let c = 0; c < labels.length; c++) {
        const p = (rf.predictProbability([batchX[i]], c) as number[])[0] ?? 0;
        const clamped = Math.min(1, Math.max(0, p));
        classProbabilities[labels[c]] = Number(clamped.toFixed(4));
        if (attackIndices.has(c)) attackProb += clamped;
      }
      attackProb = Math.min(1, Math.max(0, attackProb));

      const shap = computeExactTreeShap({
        trees: annotatedTrees,
        x: batchX[i],
        rawFeatureValues: batchRaw[i].features,
        featureNames,
      });

      predictionsOut.push({
        rowIndex: batchRaw[i].rowIndex,
        predictedLabel: labels[predIdx] ?? 'UNKNOWN',
        actualLabel: labels[batchY[i]] ?? batchRaw[i].originalLabel ?? null,
        attackProbability: Number(attackProb.toFixed(4)),
        classProbabilities,
        isolationScore: Number(isolationScores[i].toFixed(4)),
        isAnomaly: isolationScores[i] >= anomalyThreshold,
        explainability: {
          method: 'TreeSHAP (Exact)',
          ...shap,
        },
        featureSummary: batchRaw[i].features,
        vectorX: batchX[i],
      });
    }
  } else if (supervisedModel.algorithm === 'xgboost') {
    const XGBoost = await loadXgboostClass();
    const booster = XGBoost.load(JSON.parse(supervisedModel.serializedArtifact));
    const isBinary = labels.length === 2;

    try {
      const predictAttackProbs = (rows: number[][]): number[] => {
        const out = booster.predict(rows);
        if (isBinary) {
          return (out as number[]).map((p) => (benignIdx === 0 ? p : 1 - p));
        }
        return (out as number[][]).map((row) => {
          let sum = 0;
          for (const idx of attackIndices) sum += row[idx] ?? 0;
          return Math.min(1, Math.max(0, sum));
        });
      };

      const rawOut = booster.predict(batchX);

      for (let i = 0; i < batchX.length; i++) {
        const classProbabilities: Record<string, number> = {};
        let predIdx = 0;
        let attackProb = 0;

        if (isBinary) {
          const p1 = (rawOut as number[])[i] ?? 0;
          const p0 = 1 - p1;
          classProbabilities[labels[0]] = Number(p0.toFixed(4));
          classProbabilities[labels[1]] = Number(p1.toFixed(4));
          predIdx = p1 >= 0.5 ? 1 : 0;
          attackProb = benignIdx === 0 ? p1 : p0;
        } else {
          const row = (rawOut as number[][])[i] ?? [];
          let bestVal = -1;
          labels.forEach((lbl, c) => {
            const val = row[c] ?? 0;
            classProbabilities[lbl] = Number(val.toFixed(4));
            if (val > bestVal) {
              bestVal = val;
              predIdx = c;
            }
            if (attackIndices.has(c)) attackProb += val;
          });
        }

        const shap = computeMarginalShap({
          predictAttackProbs,
          x: batchX[i],
          backgroundX: dataset.trainX,
          rawFeatureValues: batchRaw[i].features,
          featureNames,
        });

        predictionsOut.push({
          rowIndex: batchRaw[i].rowIndex,
          predictedLabel: labels[predIdx] ?? 'UNKNOWN',
          actualLabel: labels[batchY[i]] ?? batchRaw[i].originalLabel ?? null,
          attackProbability: Number(Math.min(1, Math.max(0, attackProb)).toFixed(4)),
          classProbabilities,
          isolationScore: Number(isolationScores[i].toFixed(4)),
          isAnomaly: isolationScores[i] >= anomalyThreshold,
          explainability: {
            method: 'Marginal Perturbation SHAP',
            ...shap,
          },
          featureSummary: batchRaw[i].features,
          vectorX: batchX[i],
        });
      }
    } finally {
      booster.free();
    }
  }

  return predictionsOut;
}
