import { useEffect, useState } from 'react';
import {
  Activity,
  Cpu,
  Database,
  Eye,
  FileCode2,
  Shield,
  Trash2,
} from 'lucide-react';
import { DatasetWorkspace } from './components/DatasetWorkspace.tsx';
import { DriftMonitorWorkspace } from './components/DriftMonitorWorkspace.tsx';
import { ModelTrainingWorkspace } from './components/ModelTrainingWorkspace.tsx';
import { SystemFeasibilityWorkspace } from './components/SystemFeasibilityWorkspace.tsx';
import { ThreatInspectorWorkspace } from './components/ThreatInspectorWorkspace.tsx';
import type { TrainedModelSummary } from './components/types.ts';
import type {
  AdwinDriftEvent,
  AdwinStreamSnapshot,
  AnalystFeedbackRecord,
  DatasetMetadata,
  FlowPredictionRecord,
} from './types/ids.ts';

type WorkspaceTab = 'dataset' | 'training' | 'threats' | 'drift' | 'architecture';

const NAV_ITEMS: { id: WorkspaceTab; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'dataset', label: '01. Dataset & Prep', icon: Database },
  { id: 'training', label: '02. Model Benchmarks', icon: Cpu },
  { id: 'threats', label: '03. Threat & TreeSHAP', icon: Eye },
  { id: 'drift', label: '04. ADWIN Drift', icon: Activity },
  { id: 'architecture', label: '05. Runtime & Scope', icon: FileCode2 },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('dataset');
  const [datasets, setDatasets] = useState<DatasetMetadata[]>([]);
  const [activeDatasetId, setActiveDatasetId] = useState<string | null>(null);
  const [models, setModels] = useState<TrainedModelSummary[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string | null>(null);
  const [predictions, setPredictions] = useState<FlowPredictionRecord[]>([]);
  const [streams, setStreams] = useState<AdwinStreamSnapshot[]>([]);
  const [driftEvents, setDriftEvents] = useState<AdwinDriftEvent[]>([]);
  const [isDriftActive, setIsDriftActive] = useState(false);
  const [feedbackList, setFeedbackList] = useState<AnalystFeedbackRecord[]>([]);
  const [isLoadingInitial, setIsLoadingInitial] = useState(true);

  useEffect(() => {
    const hydrate = async () => {
      try {
        const [dsRes, modRes, predRes, driftRes, fbRes] = await Promise.all([
          fetch('/api/datasets'),
          fetch('/api/models'),
          fetch('/api/predictions'),
          fetch('/api/drift'),
          fetch('/api/feedback'),
        ]);
        const dsData = await dsRes.json();
        const modData = await modRes.json();
        const predData = await predRes.json();
        const driftData = await driftRes.json();
        const fbData = await fbRes.json();

        const loadedDatasets = (dsData.datasets ?? []) as DatasetMetadata[];
        setDatasets(loadedDatasets);
        if (loadedDatasets.length > 0) {
          setActiveDatasetId(loadedDatasets[0].id);
        }
        setModels(modData.models ?? []);
        setPredictions(predData.predictions ?? []);
        setStreams(driftData.streams ?? []);
        setDriftEvents(driftData.events ?? []);
        setIsDriftActive(Boolean(driftData.isDriftActive));
        setFeedbackList(fbData.feedback ?? []);
      } catch (err) {
        console.error('Failed to load initial IDS state:', err);
      } finally {
        setIsLoadingInitial(false);
      }
    };
    void hydrate();
  }, []);

  const activeDataset = datasets.find((d) => d.id === activeDatasetId) ?? null;

  const handleDatasetUploaded = (dataset: DatasetMetadata) => {
    setDatasets((prev) => [dataset, ...prev.filter((d) => d.id !== dataset.id)]);
    setActiveDatasetId(dataset.id);
  };

  const handleModelsTrained = (newModels: TrainedModelSummary[]) => {
    const ids = new Set(newModels.map((m) => m.id));
    setModels((prev) => [...newModels, ...prev.filter((m) => !ids.has(m.id))]);
    const firstSupervised = newModels.find((m) => m.algorithm !== 'isolation_forest');
    if (firstSupervised) {
      setSelectedModelId(firstSupervised.id);
    }
  };

  const handlePredictionsEvaluated = async (newPreds: FlowPredictionRecord[]) => {
    if (newPreds.length > 0) {
      const targetModelId = newPreds[0].modelId;
      setPredictions((prev) => [
        ...newPreds,
        ...prev.filter((p) => p.modelId !== targetModelId),
      ]);
    }
    const driftRes = await fetch('/api/drift');
    const driftData = await driftRes.json();
    setStreams(driftData.streams ?? []);
    setDriftEvents(driftData.events ?? []);
    setIsDriftActive(Boolean(driftData.isDriftActive));
  };

  const handleFeedbackSubmitted = async (updatedPrediction: FlowPredictionRecord) => {
    setPredictions((prev) =>
      prev.map((p) => (p.id === updatedPrediction.id ? updatedPrediction : p)),
    );
    const [driftRes, fbRes] = await Promise.all([
      fetch('/api/drift'),
      fetch('/api/feedback'),
    ]);
    const driftData = await driftRes.json();
    const fbData = await fbRes.json();
    setStreams(driftData.streams ?? []);
    setDriftEvents(driftData.events ?? []);
    setIsDriftActive(Boolean(driftData.isDriftActive));
    setFeedbackList(fbData.feedback ?? []);
  };

  const handleResetWorkspace = async () => {
    await fetch('/api/system/reset', { method: 'POST' });
    setDatasets([]);
    setActiveDatasetId(null);
    setModels([]);
    setSelectedModelId(null);
    setPredictions([]);
    setFeedbackList([]);
    const driftRes = await fetch('/api/drift');
    const driftData = await driftRes.json();
    setStreams(driftData.streams ?? []);
    setDriftEvents(driftData.events ?? []);
    setIsDriftActive(false);
    setActiveTab('dataset');
  };

  const activeNavTitle =
    NAV_ITEMS.find((item) => item.id === activeTab)?.label ?? 'Workspace';

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col lg:flex-row">
      {/* Sidebar Navigation */}
      <aside className="w-full lg:w-64 bg-white border-b lg:border-b-0 lg:border-r border-slate-200 shrink-0 flex flex-col justify-between">
        <div>
          <div className="px-6 py-5 border-b border-slate-200 flex items-center gap-2.5">
            <Shield className="w-5 h-5 text-blue-700 shrink-0" />
            <span className="font-display font-bold text-lg tracking-tight text-slate-900 whitespace-nowrap">
              SentinelFlow IDS
            </span>
          </div>

          <nav className="p-3 flex lg:flex-col gap-1 overflow-x-auto">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`flex items-center gap-2.5 px-3 py-2.5 text-sm font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer text-left ${
                    active
                      ? 'bg-blue-50 text-blue-800'
                      : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100/70'
                  }`}
                >
                  <Icon className={`w-4 h-4 shrink-0 ${active ? 'text-blue-700' : 'text-slate-500'}`} />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        <div className="hidden lg:block p-4 border-t border-slate-200 space-y-3">
          <div className="text-xs text-slate-500 space-y-1">
            <div className="flex justify-between">
              <span>Datasets</span>
              <span className="font-mono tabular-nums text-slate-800">{datasets.length}</span>
            </div>
            <div className="flex justify-between">
              <span>Trained Models</span>
              <span className="font-mono tabular-nums text-slate-800">{models.length}</span>
            </div>
            <div className="flex justify-between">
              <span>Analyst Verdicts</span>
              <span className="font-mono tabular-nums text-slate-800">{feedbackList.length}</span>
            </div>
          </div>

          <button
            type="button"
            onClick={handleResetWorkspace}
            className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-600 hover:text-red-700 bg-slate-50 hover:bg-red-50 border border-slate-200 rounded transition-colors cursor-pointer"
          >
            <Trash2 className="w-3.5 h-3.5" />
            <span>Clear Local Store</span>
          </button>
        </div>
      </aside>

      {/* Main Content Shell */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Top Bar Contract: Breadcrumb trail left, 1 primary action right */}
        <header className="bg-white border-b border-slate-200 px-6 lg:px-8 py-4 flex items-center justify-between gap-8">
          <div className="flex items-center gap-2 text-sm text-slate-500 min-w-0">
            <span className="whitespace-nowrap">Adaptive Cyber Threat Detection</span>
            <span aria-hidden="true">/</span>
            <span className="font-semibold text-slate-900 truncate">{activeNavTitle}</span>
          </div>

          <div className="shrink-0">
            {activeTab !== 'dataset' ? (
              <button
                type="button"
                onClick={() => setActiveTab('dataset')}
                className="px-4 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                Switch Dataset
              </button>
            ) : (
              <button
                type="button"
                disabled={!activeDataset}
                onClick={() => setActiveTab('training')}
                className="px-4 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 disabled:opacity-40 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                Proceed to Training
              </button>
            )}
          </div>
        </header>

        <main className="flex-1 p-6 lg:p-8 max-w-[1360px] w-full mx-auto">
          {isLoadingInitial ? (
            <div className="space-y-4">
              <div className="h-32 bg-white border border-slate-200 rounded-lg animate-pulse" />
              <div className="h-64 bg-white border border-slate-200 rounded-lg animate-pulse" />
            </div>
          ) : (
            <>
              {activeTab === 'dataset' && (
                <DatasetWorkspace
                  datasets={datasets}
                  activeDataset={activeDataset}
                  onSelectDataset={setActiveDatasetId}
                  onDatasetUploaded={handleDatasetUploaded}
                  onProceedToTraining={() => setActiveTab('training')}
                />
              )}
              {activeTab === 'training' && (
                <ModelTrainingWorkspace
                  activeDataset={activeDataset}
                  models={models}
                  onModelsTrained={handleModelsTrained}
                  onInspectModelPredictions={(modelId) => {
                    setSelectedModelId(modelId);
                    setActiveTab('threats');
                  }}
                />
              )}
              {activeTab === 'threats' && (
                <ThreatInspectorWorkspace
                  activeDataset={activeDataset}
                  models={models}
                  selectedModelId={selectedModelId}
                  onSelectModelId={setSelectedModelId}
                  predictions={predictions}
                  onPredictionsEvaluated={handlePredictionsEvaluated}
                  onFeedbackSubmitted={handleFeedbackSubmitted}
                />
              )}
              {activeTab === 'drift' && (
                <DriftMonitorWorkspace
                  activeDataset={activeDataset}
                  models={models}
                  streams={streams}
                  events={driftEvents}
                  isDriftActive={isDriftActive}
                  feedbackList={feedbackList}
                  onDriftUpdated={(state) => {
                    setStreams(state.streams);
                    setDriftEvents(state.events);
                    setIsDriftActive(state.isDriftActive);
                  }}
                  onAdaptiveRetrained={handleModelsTrained}
                />
              )}
              {activeTab === 'architecture' && <SystemFeasibilityWorkspace />}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
