import { randomUUID } from 'node:crypto';
import path from 'node:path';
import express from 'express';
import multer from 'multer';
import { createServer as createViteServer } from 'vite';
import {
  generateCicIds2017SampleCsv,
  preprocessCicIdsCsv,
} from './src/ml/preprocess.ts';
import {
  runPredictionBatchWithExplainability,
  trainAllModelsOnDataset,
} from './src/ml/models.ts';
import { assessThreatRisk } from './src/ml/riskEngine.ts';
import { localStore } from './src/storage/localStore.ts';
import type {
  AnalystFeedbackRecord,
  AnalystVerdict,
  FlowPredictionRecord,
  ModelAlgorithm,
} from './src/types/ids.ts';

const app = express();
const PORT = 3000;

app.use(express.json({ limit: '15mb' }));

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 40 * 1024 * 1024 }, // 40 MB max upload per CSV batch
});

// 1. Dataset Endpoints (CIC-IDS2017 Upload & Preprocessing)
app.get('/api/datasets', (_req, res) => {
  res.json({ datasets: localStore.listDatasets() });
});

app.post('/api/datasets/upload', upload.single('file'), (req, res) => {
  try {
    let csvText = '';
    let fileName = 'uploaded_cic_ids2017.csv';
    if (req.file) {
      csvText = req.file.buffer.toString('utf-8');
      fileName = req.file.originalname || fileName;
    } else if (typeof req.body?.csvText === 'string') {
      csvText = req.body.csvText;
      fileName = typeof req.body?.fileName === 'string' ? req.body.fileName : fileName;
    } else {
      res.status(400).json({ error: 'No CSV file or csvText payload provided.' });
      return;
    }

    const missingPolicy =
      req.body?.missingPolicy === 'drop_rows' ? 'drop_rows' : 'impute_median';
    const scalingMethod =
      req.body?.scalingMethod === 'none' ? 'none' : 'z_score';
    const maxRows = Number(req.body?.maxRows) || 8000;

    const preprocessed = preprocessCicIdsCsv(csvText, {
      datasetName: fileName,
      missingPolicy,
      scalingMethod,
      maxRows,
      isSyntheticSampleFixture: false,
    });

    localStore.saveDataset(preprocessed);
    res.json({ dataset: preprocessed.metadata });
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : 'Failed to preprocess CSV dataset.';
    res.status(400).json({ error: message });
  }
});

app.post('/api/datasets/load-sample', (req, res) => {
  try {
    const rowCount = Math.min(4000, Math.max(400, Number(req.body?.rowCount) || 1200));
    const missingPolicy =
      req.body?.missingPolicy === 'drop_rows' ? 'drop_rows' : 'impute_median';
    const scalingMethod =
      req.body?.scalingMethod === 'none' ? 'none' : 'z_score';

    const csvText = generateCicIds2017SampleCsv(rowCount);
    const preprocessed = preprocessCicIdsCsv(csvText, {
      datasetName: `CIC-IDS2017_Test_Fixture_${rowCount}.csv`,
      missingPolicy,
      scalingMethod,
      maxRows: rowCount,
      isSyntheticSampleFixture: true,
    });

    localStore.saveDataset(preprocessed);
    res.json({ dataset: preprocessed.metadata });
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : 'Failed to generate test fixture.';
    res.status(500).json({ error: message });
  }
});

// 2. Model Training & Evaluation Endpoints
app.get('/api/models', (req, res) => {
  const datasetId = typeof req.query.datasetId === 'string' ? req.query.datasetId : undefined;
  res.json({ models: localStore.listModels(datasetId) });
});

app.post('/api/models/train', async (req, res) => {
  try {
    const datasetId = String(req.body?.datasetId ?? '');
    const dataset = localStore.getDataset(datasetId);
    if (!dataset) {
      res.status(404).json({ error: 'Dataset not found.' });
      return;
    }

    const algorithms = Array.isArray(req.body?.algorithms)
      ? (req.body.algorithms as ModelAlgorithm[])
      : undefined;

    const trained = await trainAllModelsOnDataset(dataset, {
      dtMaxDepth: Number(req.body?.dtMaxDepth) || 10,
      rfEstimators: Number(req.body?.rfEstimators) || 25,
      rfMaxDepth: Number(req.body?.rfMaxDepth) || 10,
      xgbIterations: Number(req.body?.xgbIterations) || 35,
      xgbMaxDepth: Number(req.body?.xgbMaxDepth) || 5,
      ifTrees: Number(req.body?.ifTrees) || 80,
      algorithms,
    });

    localStore.saveModels(trained);
    res.json({
      models: trained.map(({ serializedArtifact: _omit, ...rest }) => rest),
    });
  } catch (err: unknown) {
    console.error('Model training failed:', err);
    const message = err instanceof Error ? err.message : 'Model training failed.';
    res.status(500).json({ error: message });
  }
});

app.post('/api/models/retrain-adaptive', async (req, res) => {
  try {
    const datasetId = String(req.body?.datasetId ?? '');
    const dataset = localStore.getDataset(datasetId);
    if (!dataset) {
      res.status(404).json({ error: 'Dataset not found.' });
      return;
    }

    const feedbackVectors = localStore.getFeedbackTrainingVectors(datasetId);
    if (feedbackVectors.length === 0) {
      res.status(400).json({
        error: 'Submit at least one analyst feedback verdict before running adaptive retraining.',
      });
      return;
    }

    // Merge analyst-verified/reclassified samples into training set (with 2x emphasis on corrected samples)
    const augmentedTrainX = [...dataset.trainX];
    const augmentedTrainY = [...dataset.trainY];
    let addedCount = 0;

    for (const item of feedbackVectors) {
      const clsIdx = dataset.metadata.labelMapping[item.label];
      if (clsIdx !== undefined) {
        augmentedTrainX.push(item.x, item.x);
        augmentedTrainY.push(clsIdx, clsIdx);
        addedCount += 1;
      }
    }

    const augmentedDataset = {
      ...dataset,
      trainX: augmentedTrainX,
      trainY: augmentedTrainY,
    };

    const retrained = await trainAllModelsOnDataset(augmentedDataset, {
      algorithms: Array.isArray(req.body?.algorithms)
        ? (req.body.algorithms as ModelAlgorithm[])
        : ['decision_tree', 'random_forest', 'xgboost'],
    });

    for (const m of retrained) {
      m.displayName = `${m.displayName} (Adapted +${addedCount})`;
      m.notes = `Retrained with ${addedCount} analyst-verified flow sample(s).`;
    }

    localStore.saveModels(retrained);
    res.json({
      addedFeedbackSamples: addedCount,
      models: retrained.map(({ serializedArtifact: _omit, ...rest }) => rest),
    });
  } catch (err: unknown) {
    console.error('Adaptive retraining failed:', err);
    const message = err instanceof Error ? err.message : 'Adaptive retraining failed.';
    res.status(500).json({ error: message });
  }
});

// 3. Flow Prediction, TreeSHAP Explainability & Risk Assessment
app.get('/api/predictions', (req, res) => {
  const modelId = typeof req.query.modelId === 'string' ? req.query.modelId : undefined;
  res.json({ predictions: localStore.listPredictions(modelId) });
});

app.post('/api/predictions/evaluate', async (req, res) => {
  try {
    const modelId = String(req.body?.modelId ?? '');
    const model = localStore.getModelFull(modelId);
    if (!model) {
      res.status(404).json({ error: 'Trained model not found.' });
      return;
    }
    if (model.algorithm === 'isolation_forest') {
      res.status(400).json({
        error: 'Select a supervised classifier (Decision Tree, Random Forest, or XGBoost) to run flow predictions; Isolation Forest scores are fused automatically.',
      });
      return;
    }

    const dataset = localStore.getDataset(model.datasetId);
    if (!dataset) {
      res.status(404).json({ error: 'Parent dataset not found.' });
      return;
    }

    const isolationModel = localStore.findIsolationModel(model.datasetId);
    const sampleOffset = Math.max(0, Number(req.body?.offset) || 0);
    const sampleLimit = Math.min(80, Math.max(5, Number(req.body?.limit) || 30));

    const batch = await runPredictionBatchWithExplainability({
      dataset,
      supervisedModel: model,
      isolationModel,
      sampleOffset,
      sampleLimit,
    });

    const driftState = localStore.getDriftState();

    const records: (FlowPredictionRecord & { vectorX?: number[] })[] = batch.map((item) => {
      const risk = assessThreatRisk({
        predictedLabel: item.predictedLabel,
        attackProbability: item.attackProbability,
        isolationScore: item.isolationScore,
        isDriftActive: driftState.isDriftActive,
      });

      return {
        id: randomUUID(),
        datasetId: dataset.metadata.id,
        modelId: model.id,
        algorithm: model.algorithm,
        rowIndex: item.rowIndex,
        predictedLabel: item.predictedLabel,
        actualLabel: item.actualLabel,
        attackProbability: item.attackProbability,
        classProbabilities: item.classProbabilities,
        isolationScore: item.isolationScore,
        isAnomaly: item.isAnomaly,
        risk,
        explainability: item.explainability,
        featureSummary: item.featureSummary,
        vectorX: item.vectorX,
        createdAt: new Date().toISOString(),
      };
    });

    localStore.savePredictions(records, true);

    // Feed real batch statistics into ADWIN unsupervised & error streams
    const errorStreamVals = records
      .filter((r) => r.actualLabel !== null)
      .map((r) => (r.predictedLabel === r.actualLabel ? 0 : 1));
    const isoStreamVals = records.map((r) => r.isolationScore);
    const primaryFeatureVals = batch.map((b) => b.vectorX[0] ?? 0);

    localStore.recordAdwinBatch([
      ...(errorStreamVals.length > 0
        ? [{ streamName: 'Supervised Error Rate', values: errorStreamVals }]
        : []),
      { streamName: 'Isolation Anomaly Score', values: isoStreamVals },
      { streamName: 'Primary Feature Z-Shift', values: primaryFeatureVals },
    ]);

    res.json({
      predictions: records.map(({ vectorX: _omit, ...rest }) => rest),
      driftState: localStore.getDriftState(),
    });
  } catch (err: unknown) {
    console.error('Prediction evaluation failed:', err);
    const message = err instanceof Error ? err.message : 'Prediction evaluation failed.';
    res.status(500).json({ error: message });
  }
});

// 4. ADWIN Concept Drift Monitoring
app.get('/api/drift', (_req, res) => {
  res.json(localStore.getDriftState());
});

app.post('/api/drift/stream', async (req, res) => {
  try {
    const modelId = String(req.body?.modelId ?? '');
    const mode = req.body?.mode === 'shifted_stress_test' ? 'shifted_stress_test' : 'test_stream';
    const model = localStore.getModelFull(modelId);
    if (!model || model.algorithm === 'isolation_forest') {
      res.status(400).json({ error: 'Provide a trained supervised model ID to stream flow telemetry.' });
      return;
    }
    const dataset = localStore.getDataset(model.datasetId);
    if (!dataset) {
      res.status(404).json({ error: 'Parent dataset not found.' });
      return;
    }

    const isolationModel = localStore.findIsolationModel(model.datasetId);
    const batchSize = Math.min(80, Math.max(15, Number(req.body?.batchSize) || 40));
    const offset = Math.max(0, Number(req.body?.offset) || 0) % Math.max(1, dataset.testX.length - batchSize);

    // If user explicitly requests distribution-shift stress test, apply an authentic covariate shift
    // to a cloned copy of test vectors so real ML models & ADWIN react to genuine out-of-distribution input
    const evalDataset =
      mode === 'shifted_stress_test'
        ? {
            ...dataset,
            testX: dataset.testX.map((row, idx) =>
              idx >= offset && idx < offset + batchSize
                ? row.map((v, fIdx) => (fIdx % 3 === 0 ? v + 3.2 : v * 1.45))
                : row,
            ),
          }
        : dataset;

    const batch = await runPredictionBatchWithExplainability({
      dataset: evalDataset,
      supervisedModel: model,
      isolationModel,
      sampleOffset: offset,
      sampleLimit: batchSize,
    });

    const errorVals = batch
      .filter((b) => b.actualLabel !== null)
      .map((b) => (b.predictedLabel === b.actualLabel ? 0 : 1));
    const isoVals = batch.map((b) => b.isolationScore);
    const featVals = batch.map((b) => b.vectorX[0] ?? 0);

    const { newEvents } = localStore.recordAdwinBatch([
      ...(errorVals.length > 0 ? [{ streamName: 'Supervised Error Rate', values: errorVals }] : []),
      { streamName: 'Isolation Anomaly Score', values: isoVals },
      { streamName: 'Primary Feature Z-Shift', values: featVals },
    ]);

    res.json({
      processedCount: batch.length,
      mode,
      newEvents,
      driftState: localStore.getDriftState(),
    });
  } catch (err: unknown) {
    console.error('ADWIN stream failed:', err);
    const message = err instanceof Error ? err.message : 'Failed to process ADWIN stream.';
    res.status(500).json({ error: message });
  }
});

app.post('/api/drift/reset', (_req, res) => {
  localStore.resetDriftDetectors();
  res.json(localStore.getDriftState());
});

// 5. Analyst Feedback Endpoints
app.get('/api/feedback', (req, res) => {
  const datasetId = typeof req.query.datasetId === 'string' ? req.query.datasetId : undefined;
  res.json({ feedback: localStore.listFeedback(datasetId) });
});

app.post('/api/feedback', (req, res) => {
  try {
    const predictionId = String(req.body?.predictionId ?? '');
    const verdict = req.body?.verdict as AnalystVerdict;
    const correctedLabel = String(req.body?.correctedLabel ?? '').trim();
    const notes = String(req.body?.notes ?? '').trim();

    if (!['confirmed_threat', 'false_positive', 'reclassified'].includes(verdict)) {
      res.status(400).json({ error: 'Invalid analyst verdict.' });
      return;
    }

    const pred = localStore.getPredictionWithVector(predictionId);
    if (!pred) {
      res.status(404).json({ error: 'Prediction record not found.' });
      return;
    }

    const finalLabel =
      verdict === 'false_positive'
        ? 'BENIGN'
        : verdict === 'confirmed_threat'
          ? pred.predictedLabel
          : correctedLabel || pred.predictedLabel;

    const wasPredictionCorrect = finalLabel === pred.predictedLabel;

    const record: AnalystFeedbackRecord = {
      id: randomUUID(),
      predictionId: pred.id,
      datasetId: pred.datasetId,
      verdict,
      correctedLabel: finalLabel,
      notes,
      wasPredictionCorrect,
      createdAt: new Date().toISOString(),
    };

    const updatedPrediction = localStore.addFeedback(record);
    res.json({
      feedback: record,
      prediction: updatedPrediction,
      driftState: localStore.getDriftState(),
    });
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : 'Failed to save analyst feedback.';
    res.status(500).json({ error: message });
  }
});

app.post('/api/system/reset', (_req, res) => {
  localStore.clearAll();
  res.json({ ok: true });
});

// Vite dev middleware or static dist serving
async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`SentinelFlow IDS server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();
