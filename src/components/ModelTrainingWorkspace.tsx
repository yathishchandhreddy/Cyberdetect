import React, { useState } from 'react';
import { AlertCircle, Cpu, Play, ShieldAlert } from 'lucide-react';
import type { DatasetMetadata, ModelAlgorithm } from '../types/ids.ts';
import type { TrainedModelSummary } from './types.ts';

interface ModelTrainingWorkspaceProps {
  activeDataset: DatasetMetadata | null;
  models: TrainedModelSummary[];
  onModelsTrained: (models: TrainedModelSummary[]) => void;
  onInspectModelPredictions: (modelId: string) => void;
}

const ALL_ALGORITHMS: { id: ModelAlgorithm; label: string; engine: string }[] = [
  { id: 'decision_tree', label: 'Decision Tree', engine: 'ml-cart (CART Gini)' },
  { id: 'random_forest', label: 'Random Forest', engine: 'ml-random-forest' },
  { id: 'xgboost', label: 'XGBoost', engine: 'ml-xgboost (WASM GBT)' },
  { id: 'isolation_forest', label: 'Isolation Forest', engine: 'isolation-forest (Unsupervised)' },
];

export const ModelTrainingWorkspace: React.FC<ModelTrainingWorkspaceProps> = ({
  activeDataset,
  models,
  onModelsTrained,
  onInspectModelPredictions,
}) => {
  const [selectedAlgorithms, setSelectedAlgorithms] = useState<ModelAlgorithm[]>([
    'decision_tree',
    'random_forest',
    'xgboost',
    'isolation_forest',
  ]);
  const [dtMaxDepth, setDtMaxDepth] = useState(10);
  const [rfEstimators, setRfEstimators] = useState(25);
  const [xgbIterations, setXgbIterations] = useState(35);
  const [ifTrees, setIfTrees] = useState(80);
  const [isTraining, setIsTraining] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string | null>(null);

  const datasetModels = activeDataset
    ? models.filter((m) => m.datasetId === activeDataset.id)
    : [];

  const inspectedModel =
    datasetModels.find((m) => m.id === selectedModelId) ?? datasetModels[0] ?? null;

  const toggleAlgorithm = (algo: ModelAlgorithm) => {
    setSelectedAlgorithms((prev) =>
      prev.includes(algo) ? prev.filter((a) => a !== algo) : [...prev, algo],
    );
  };

  const handleTrain = async () => {
    if (!activeDataset) return;
    if (selectedAlgorithms.length === 0) {
      setError('Select at least one algorithm to train.');
      return;
    }
    setError(null);
    setIsTraining(true);
    try {
      const res = await fetch('/api/models/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          datasetId: activeDataset.id,
          algorithms: selectedAlgorithms,
          dtMaxDepth,
          rfEstimators,
          xgbIterations,
          ifTrees,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || 'Training failed');
      }
      onModelsTrained(data.models);
      if (data.models?.length > 0) {
        setSelectedModelId(data.models[0].id);
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Model training failed.');
    } finally {
      setIsTraining(false);
    }
  };

  if (!activeDataset) {
    return (
      <div className="bg-white border border-slate-200 rounded-lg p-12 text-center">
        <Cpu className="w-9 h-9 text-slate-400 mx-auto mb-3" />
        <h3 className="text-base font-semibold text-slate-900">
          Preprocess a dataset first
        </h3>
        <p className="text-sm text-slate-600 max-w-md mx-auto mt-1.5">
          Upload a CIC-IDS2017 CSV or load the format test fixture in Dataset & Preprocessing before training classifiers and anomaly detectors.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-8">
      {/* Training Controls */}
      <div className="bg-white border border-slate-200 rounded-lg p-6">
        <div className="flex flex-wrap items-start justify-between gap-4 pb-5 border-b border-slate-100">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">
              Train Real ML Models on Held-Out Splits
            </h2>
            <p className="text-sm text-slate-600 mt-1">
              Target dataset: <span className="font-medium text-slate-900">{activeDataset.name}</span> · {activeDataset.trainRows.toLocaleString()} train rows · {activeDataset.testRows.toLocaleString()} held-out test rows
            </p>
          </div>
          <button
            type="button"
            disabled={isTraining}
            onClick={handleTrain}
            className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-blue-700 hover:bg-blue-800 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Play className="w-4 h-4" />
            <span>{isTraining ? 'Training Models...' : 'Train Selected Models'}</span>
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 pt-5">
          {ALL_ALGORITHMS.map((algo) => {
            const active = selectedAlgorithms.includes(algo.id);
            return (
              <div
                key={algo.id}
                className={`p-4 rounded-md border transition-colors ${
                  active
                    ? 'border-blue-600 bg-blue-50/30'
                    : 'border-slate-200 bg-slate-50/40'
                }`}
              >
                <label className="flex items-start gap-2.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={active}
                    onChange={() => toggleAlgorithm(algo.id)}
                    className="mt-1 accent-blue-700"
                  />
                  <div>
                    <p className="text-sm font-semibold text-slate-900">{algo.label}</p>
                    <p className="text-xs text-slate-500 mt-0.5">{algo.engine}</p>
                  </div>
                </label>

                {algo.id === 'decision_tree' && (
                  <div className="mt-3 pt-3 border-t border-slate-200/70">
                    <div className="flex justify-between text-xs text-slate-600 mb-1">
                      <span>Max Depth</span>
                      <span className="font-mono tabular-nums">{dtMaxDepth}</span>
                    </div>
                    <input
                      type="range"
                      min={3}
                      max={16}
                      value={dtMaxDepth}
                      onChange={(e) => setDtMaxDepth(Number(e.target.value))}
                      className="w-full accent-blue-700"
                    />
                  </div>
                )}

                {algo.id === 'random_forest' && (
                  <div className="mt-3 pt-3 border-t border-slate-200/70">
                    <div className="flex justify-between text-xs text-slate-600 mb-1">
                      <span>Estimators</span>
                      <span className="font-mono tabular-nums">{rfEstimators}</span>
                    </div>
                    <input
                      type="range"
                      min={15}
                      max={45}
                      step={5}
                      value={rfEstimators}
                      onChange={(e) => setRfEstimators(Number(e.target.value))}
                      className="w-full accent-blue-700"
                    />
                  </div>
                )}

                {algo.id === 'xgboost' && (
                  <div className="mt-3 pt-3 border-t border-slate-200/70">
                    <div className="flex justify-between text-xs text-slate-600 mb-1">
                      <span>Boosting Rounds</span>
                      <span className="font-mono tabular-nums">{xgbIterations}</span>
                    </div>
                    <input
                      type="range"
                      min={15}
                      max={70}
                      step={5}
                      value={xgbIterations}
                      onChange={(e) => setXgbIterations(Number(e.target.value))}
                      className="w-full accent-blue-700"
                    />
                  </div>
                )}

                {algo.id === 'isolation_forest' && (
                  <div className="mt-3 pt-3 border-t border-slate-200/70">
                    <div className="flex justify-between text-xs text-slate-600 mb-1">
                      <span>Isolation Trees</span>
                      <span className="font-mono tabular-nums">{ifTrees}</span>
                    </div>
                    <input
                      type="range"
                      min={40}
                      max={120}
                      step={10}
                      value={ifTrees}
                      onChange={(e) => setIfTrees(Number(e.target.value))}
                      className="w-full accent-blue-700"
                    />
                  </div>
                )}
              </div>
            );
          })}
        </div>

        {error && (
          <div className="mt-4 p-3 rounded-md bg-red-50 border border-red-200 flex items-start gap-2.5 text-sm text-red-800">
            <AlertCircle className="w-4 h-4 text-red-600 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}
      </div>

      {/* Benchmark Comparison Table */}
      {datasetModels.length === 0 ? (
        <div className="bg-white border border-slate-200 rounded-lg p-10 text-center">
          <p className="text-sm text-slate-600">
            No models trained for this dataset yet. Click <span className="font-medium text-slate-900">Train Selected Models</span> to compute real held-out evaluation metrics.
          </p>
        </div>
      ) : (
        <div className="space-y-6">
          <div className="bg-white border border-slate-200 rounded-lg p-6">
            <h3 className="text-base font-semibold text-slate-900 mb-4">
              Held-Out Test Evaluation Benchmarks ({datasetModels.length} runs)
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 text-xs font-semibold text-slate-500">
                    <th className="py-2.5 pr-4">Model</th>
                    <th className="py-2.5 px-3 text-right">Accuracy</th>
                    <th className="py-2.5 px-3 text-right">Macro F1</th>
                    <th className="py-2.5 px-3 text-right">Weighted F1</th>
                    <th className="py-2.5 px-3 text-right">Precision</th>
                    <th className="py-2.5 px-3 text-right">Recall</th>
                    <th className="py-2.5 px-3 text-right">FPR</th>
                    <th className="py-2.5 px-3 text-right">Train Time</th>
                    <th className="py-2.5 pl-4 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 text-xs">
                  {datasetModels.map((m) => {
                    const isSelected = inspectedModel?.id === m.id;
                    return (
                      <tr
                        key={m.id}
                        onClick={() => setSelectedModelId(m.id)}
                        className={`cursor-pointer transition-colors ${
                          isSelected ? 'bg-blue-50/50' : 'hover:bg-slate-50'
                        }`}
                      >
                        <td className="py-3 pr-4">
                          <div className="font-semibold text-slate-900">{m.displayName}</div>
                          <div className="text-slate-500 mt-0.5">
                            {m.trainSampleCount.toLocaleString()} train · {m.testSampleCount.toLocaleString()} test
                          </div>
                        </td>
                        <td className="py-3 px-3 text-right font-mono tabular-nums font-medium text-slate-900">
                          {(m.metrics.accuracy * 100).toFixed(2)}%
                        </td>
                        <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-800">
                          {(m.metrics.macroF1 * 100).toFixed(2)}%
                        </td>
                        <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-800">
                          {(m.metrics.weightedF1 * 100).toFixed(2)}%
                        </td>
                        <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-700">
                          {(m.metrics.macroPrecision * 100).toFixed(2)}%
                        </td>
                        <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-700">
                          {(m.metrics.macroRecall * 100).toFixed(2)}%
                        </td>
                        <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-700">
                          {(m.metrics.falsePositiveRate * 100).toFixed(2)}%
                        </td>
                        <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-600">
                          {m.trainingTimeMs} ms
                        </td>
                        <td className="py-3 pl-4 text-right">
                          {m.algorithm !== 'isolation_forest' ? (
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                onInspectModelPredictions(m.id);
                              }}
                              className="px-2.5 py-1 text-xs font-medium text-blue-700 hover:bg-blue-100/60 rounded transition-colors whitespace-nowrap cursor-pointer"
                            >
                              Inspect Threats
                            </button>
                          ) : (
                            <span className="text-slate-400">Anomaly Scorer</span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Selected Model Detailed Breakdown: Confusion Matrix + Per-Class Metrics */}
          {inspectedModel && (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              <div className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-6">
                <div className="flex items-center justify-between gap-4 mb-4">
                  <div>
                    <h3 className="text-base font-semibold text-slate-900">
                      Confusion Matrix — {inspectedModel.displayName}
                    </h3>
                    <p className="text-xs text-slate-500 mt-0.5">
                      Rows represent ground-truth labels; columns represent model predictions.
                    </p>
                  </div>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full text-xs border-collapse">
                    <thead>
                      <tr>
                        <th className="py-2 pr-3 text-left text-slate-500 font-medium">
                          Actual \ Predicted
                        </th>
                        {inspectedModel.metrics.labels.map((lbl) => (
                          <th
                            key={lbl}
                            className="py-2 px-2 text-right text-slate-700 font-semibold truncate max-w-[100px]"
                          >
                            {lbl}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {inspectedModel.metrics.confusionMatrix.map((row, rIdx) => {
                        const rowSum = Math.max(1, row.reduce((a, b) => a + b, 0));
                        return (
                          <tr key={inspectedModel.metrics.labels[rIdx]}>
                            <td className="py-2 pr-3 font-medium text-slate-800 whitespace-nowrap">
                              {inspectedModel.metrics.labels[rIdx]}
                            </td>
                            {row.map((cell, cIdx) => {
                              const ratio = cell / rowSum;
                              const isDiag = rIdx === cIdx;
                              const bg = isDiag
                                ? ratio > 0.7
                                  ? 'bg-emerald-50 text-emerald-900 font-semibold'
                                  : 'bg-blue-50 text-blue-900 font-semibold'
                                : cell > 0
                                  ? 'bg-red-50/70 text-red-800'
                                  : 'text-slate-400';
                              return (
                                <td
                                  key={cIdx}
                                  className={`py-2 px-2 text-right font-mono tabular-nums border border-slate-100 ${bg}`}
                                >
                                  {cell}
                                </td>
                              );
                            })}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6">
                <h3 className="text-base font-semibold text-slate-900 mb-4">
                  Per-Class Precision, Recall & F1
                </h3>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs border-collapse">
                    <thead>
                      <tr className="border-b border-slate-200 text-slate-500">
                        <th className="py-2 pr-2 text-left">Class</th>
                        <th className="py-2 px-2 text-right">Support</th>
                        <th className="py-2 px-2 text-right">Prec</th>
                        <th className="py-2 px-2 text-right">Recall</th>
                        <th className="py-2 pl-2 text-right">F1</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {inspectedModel.metrics.perClass.map((pc) => (
                        <tr key={pc.label}>
                          <td className="py-2 pr-2 font-medium text-slate-800">{pc.label}</td>
                          <td className="py-2 px-2 text-right font-mono tabular-nums text-slate-600">
                            {pc.support}
                          </td>
                          <td className="py-2 px-2 text-right font-mono tabular-nums text-slate-800">
                            {(pc.precision * 100).toFixed(1)}%
                          </td>
                          <td className="py-2 px-2 text-right font-mono tabular-nums text-slate-800">
                            {(pc.recall * 100).toFixed(1)}%
                          </td>
                          <td className="py-2 pl-2 text-right font-mono tabular-nums font-semibold text-slate-900">
                            {(pc.f1 * 100).toFixed(1)}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {inspectedModel.algorithm === 'isolation_forest' && (
                  <div className="mt-4 pt-4 border-t border-slate-100 text-xs text-slate-600 space-y-1.5">
                    <div className="flex items-center gap-1.5 font-semibold text-slate-800">
                      <ShieldAlert className="w-3.5 h-3.5 text-amber-600" />
                      <span>Isolation Forest Calibration</span>
                    </div>
                    <div className="flex justify-between">
                      <span>Anomaly Threshold (92nd pct):</span>
                      <span className="font-mono tabular-nums font-medium">
                        {inspectedModel.metrics.anomalyThreshold?.toFixed(4)}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span>Mean Benign Anomaly Score:</span>
                      <span className="font-mono tabular-nums">
                        {inspectedModel.metrics.meanBenignAnomalyScore?.toFixed(4)}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span>Mean Attack Anomaly Score:</span>
                      <span className="font-mono tabular-nums">
                        {inspectedModel.metrics.meanAttackAnomalyScore?.toFixed(4)}
                      </span>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
