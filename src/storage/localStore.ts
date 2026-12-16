import fs from 'node:fs';
import path from 'node:path';
import { AdwinDetector } from '../ml/adwin.ts';
import type {
  AdwinDriftEvent,
  AdwinStreamSnapshot,
  AnalystFeedbackRecord,
  DatasetMetadata,
  FlowPredictionRecord,
  PreprocessedDataset,
  TrainedModelRecord,
} from '../types/ids.ts';

const DATA_DIR = path.resolve(process.cwd(), '.data');
const DATASETS_DIR = path.join(DATA_DIR, 'datasets');
const STATE_FILE = path.join(DATA_DIR, 'state.json');

interface PersistedState {
  datasets: DatasetMetadata[];
  models: TrainedModelRecord[];
  predictions: (FlowPredictionRecord & { vectorX?: number[] })[];
  feedback: AnalystFeedbackRecord[];
  driftEvents: AdwinDriftEvent[];
  adwinDetectors: Record<string, ReturnType<AdwinDetector['serialize']>>;
}

function ensureDirs() {
  if (!fs.existsSync(DATA_DIR)) fs.mkdirSync(DATA_DIR, { recursive: true });
  if (!fs.existsSync(DATASETS_DIR)) fs.mkdirSync(DATASETS_DIR, { recursive: true });
}

class LocalStore {
  private state: PersistedState;
  private detectors: Map<string, AdwinDetector> = new Map();

  constructor() {
    ensureDirs();
    this.state = this.loadState();
    this.initDetectors();
  }

  private loadState(): PersistedState {
    if (fs.existsSync(STATE_FILE)) {
      try {
        const raw = fs.readFileSync(STATE_FILE, 'utf-8');
        const parsed = JSON.parse(raw) as PersistedState;
        return {
          datasets: parsed.datasets ?? [],
          models: parsed.models ?? [],
          predictions: parsed.predictions ?? [],
          feedback: parsed.feedback ?? [],
          driftEvents: parsed.driftEvents ?? [],
          adwinDetectors: parsed.adwinDetectors ?? {},
        };
      } catch (err) {
        console.error('Failed to read local store state, starting fresh:', err);
      }
    }
    return {
      datasets: [],
      models: [],
      predictions: [],
      feedback: [],
      driftEvents: [],
      adwinDetectors: {},
    };
  }

  private initDetectors() {
    const entries = Object.entries(this.state.adwinDetectors);
    if (entries.length === 0) {
      this.detectors.set('Supervised Error Rate', new AdwinDetector('Supervised Error Rate', 0.002));
      this.detectors.set('Isolation Anomaly Score', new AdwinDetector('Isolation Anomaly Score', 0.002));
      this.detectors.set('Primary Feature Z-Shift', new AdwinDetector('Primary Feature Z-Shift', 0.002));
    } else {
      for (const [name, serialized] of entries) {
        this.detectors.set(name, AdwinDetector.deserialize(serialized));
      }
    }
  }

  private persist() {
    ensureDirs();
    const serializedDetectors: Record<string, ReturnType<AdwinDetector['serialize']>> = {};
    for (const [name, det] of this.detectors.entries()) {
      serializedDetectors[name] = det.serialize();
    }
    this.state.adwinDetectors = serializedDetectors;
    const tmpPath = `${STATE_FILE}.${Date.now()}.tmp`;
    fs.writeFileSync(tmpPath, JSON.stringify(this.state, null, 2), 'utf-8');
    fs.renameSync(tmpPath, STATE_FILE);
  }

  public saveDataset(dataset: PreprocessedDataset): void {
    ensureDirs();
    const filePath = path.join(DATASETS_DIR, `${dataset.metadata.id}.json`);
    const tmpPath = `${filePath}.${Date.now()}.tmp`;
    fs.writeFileSync(tmpPath, JSON.stringify(dataset), 'utf-8');
    fs.renameSync(tmpPath, filePath);

    this.state.datasets = [
      dataset.metadata,
      ...this.state.datasets.filter((d) => d.id !== dataset.metadata.id),
    ];
    this.persist();
  }

  public getDataset(datasetId: string): PreprocessedDataset | null {
    // Sanitize ID to prevent path traversal
    if (!/^[a-zA-Z0-9_-]+$/.test(datasetId)) return null;
    const filePath = path.resolve(DATASETS_DIR, `${datasetId}.json`);
    if (!filePath.startsWith(DATASETS_DIR + path.sep)) return null;
    if (!fs.existsSync(filePath)) return null;
    const raw = fs.readFileSync(filePath, 'utf-8');
    return JSON.parse(raw) as PreprocessedDataset;
  }

  public listDatasets(): DatasetMetadata[] {
    return this.state.datasets;
  }

  public saveModels(models: TrainedModelRecord[]): void {
    const incomingIds = new Set(models.map((m) => m.id));
    this.state.models = [
      ...models,
      ...this.state.models.filter((m) => !incomingIds.has(m.id)),
    ];
    this.persist();
  }

  public listModels(datasetId?: string): Omit<TrainedModelRecord, 'serializedArtifact'>[] {
    const filtered = datasetId
      ? this.state.models.filter((m) => m.datasetId === datasetId)
      : this.state.models;
    return filtered.map(({ serializedArtifact: _omit, ...rest }) => rest);
  }

  public getModelFull(modelId: string): TrainedModelRecord | null {
    return this.state.models.find((m) => m.id === modelId) ?? null;
  }

  public findIsolationModel(datasetId: string): TrainedModelRecord | undefined {
    return this.state.models.find(
      (m) => m.datasetId === datasetId && m.algorithm === 'isolation_forest',
    );
  }

  public savePredictions(
    newPredictions: (FlowPredictionRecord & { vectorX?: number[] })[],
    replaceForModel = false,
  ): void {
    if (replaceForModel && newPredictions.length > 0) {
      const targetModelId = newPredictions[0].modelId;
      this.state.predictions = [
        ...newPredictions,
        ...this.state.predictions.filter((p) => p.modelId !== targetModelId),
      ].slice(0, 500);
    } else {
      this.state.predictions = [...newPredictions, ...this.state.predictions].slice(0, 500);
    }
    this.persist();
  }

  public listPredictions(modelId?: string): FlowPredictionRecord[] {
    const filtered = modelId
      ? this.state.predictions.filter((p) => p.modelId === modelId)
      : this.state.predictions;
    return filtered.map(({ vectorX: _omit, ...rest }) => rest);
  }

  public getPredictionWithVector(
    predictionId: string,
  ): (FlowPredictionRecord & { vectorX?: number[] }) | null {
    return this.state.predictions.find((p) => p.id === predictionId) ?? null;
  }

  public addFeedback(feedback: AnalystFeedbackRecord): FlowPredictionRecord | null {
    this.state.feedback = [feedback, ...this.state.feedback];
    const target = this.state.predictions.find((p) => p.id === feedback.predictionId);
    if (target) {
      target.feedback = feedback;
    }

    // Feed supervised correctness signal into ADWIN Supervised Error Rate detector
    const errDet = this.getOrCreateDetector('Supervised Error Rate');
    const errorSignal = feedback.wasPredictionCorrect ? 0 : 1;
    const res = errDet.addObservation(errorSignal);
    if (res.event) {
      this.state.driftEvents = [res.event, ...this.state.driftEvents].slice(0, 200);
    }

    this.persist();
    if (!target) return null;
    const { vectorX: _omit, ...clean } = target;
    return clean;
  }

  public listFeedback(datasetId?: string): AnalystFeedbackRecord[] {
    return datasetId
      ? this.state.feedback.filter((f) => f.datasetId === datasetId)
      : this.state.feedback;
  }

  public getFeedbackTrainingVectors(datasetId: string): { x: number[]; label: string }[] {
    const out: { x: number[]; label: string }[] = [];
    for (const pred of this.state.predictions) {
      if (
        pred.datasetId === datasetId &&
        pred.feedback &&
        Array.isArray(pred.vectorX)
      ) {
        out.push({ x: pred.vectorX, label: pred.feedback.correctedLabel });
      }
    }
    return out;
  }

  public getOrCreateDetector(name: string): AdwinDetector {
    let det = this.detectors.get(name);
    if (!det) {
      det = new AdwinDetector(name, 0.002);
      this.detectors.set(name, det);
    }
    return det;
  }

  public recordAdwinBatch(observations: { streamName: string; values: number[] }[]): {
    newEvents: AdwinDriftEvent[];
  } {
    const newEvents: AdwinDriftEvent[] = [];
    for (const obs of observations) {
      const det = this.getOrCreateDetector(obs.streamName);
      for (const val of obs.values) {
        const res = det.addObservation(val);
        if (res.event) {
          newEvents.push(res.event);
          this.state.driftEvents = [res.event, ...this.state.driftEvents].slice(0, 200);
        }
      }
    }
    this.persist();
    return { newEvents };
  }

  public resetDriftDetectors(): void {
    this.detectors.clear();
    this.state.adwinDetectors = {};
    this.state.driftEvents = [];
    this.initDetectors();
    this.persist();
  }

  public getDriftState(): {
    streams: AdwinStreamSnapshot[];
    events: AdwinDriftEvent[];
    isDriftActive: boolean;
  } {
    const streams = Array.from(this.detectors.values()).map((d) => d.getSnapshot());
    const recentEvents = this.state.driftEvents;
    const fiveMinAgo = Date.now() - 5 * 60 * 1000;
    const isDriftActive = recentEvents.some(
      (ev) => new Date(ev.timestamp).getTime() >= fiveMinAgo,
    );
    return { streams, events: recentEvents, isDriftActive };
  }

  public clearAll(): void {
    this.state = {
      datasets: [],
      models: [],
      predictions: [],
      feedback: [],
      driftEvents: [],
      adwinDetectors: {},
    };
    this.detectors.clear();
    this.initDetectors();
    if (fs.existsSync(DATASETS_DIR)) {
      for (const f of fs.readdirSync(DATASETS_DIR)) {
        fs.unlinkSync(path.join(DATASETS_DIR, f));
      }
    }
    this.persist();
  }
}

export const localStore = new LocalStore();
