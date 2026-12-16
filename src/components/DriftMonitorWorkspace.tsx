import React, { useState } from 'react';
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  RefreshCw,
  RotateCcw,
  Zap,
} from 'lucide-react';
import type {
  AdwinDriftEvent,
  AdwinStreamSnapshot,
  AnalystFeedbackRecord,
  DatasetMetadata,
} from '../types/ids.ts';
import type { TrainedModelSummary } from './types.ts';

interface DriftMonitorWorkspaceProps {
  activeDataset: DatasetMetadata | null;
  models: TrainedModelSummary[];
  streams: AdwinStreamSnapshot[];
  events: AdwinDriftEvent[];
  isDriftActive: boolean;
  feedbackList: AnalystFeedbackRecord[];
  onDriftUpdated: (state: {
    streams: AdwinStreamSnapshot[];
    events: AdwinDriftEvent[];
    isDriftActive: boolean;
  }) => void;
  onAdaptiveRetrained: (models: TrainedModelSummary[]) => void;
}

const StreamChart: React.FC<{ snapshot: AdwinStreamSnapshot }> = ({ snapshot }) => {
  const pts = snapshot.recentValues;
  if (pts.length < 2) {
    return (
      <div className="h-32 flex items-center justify-center bg-slate-50 rounded border border-slate-100 text-xs text-slate-500">
        Stream flows or submit analyst feedback to populate ADWIN window points.
      </div>
    );
  }

  const width = 560;
  const height = 128;
  const padX = 8;
  const padY = 12;

  const vals = pts.map((p) => p.value);
  const means = pts.map((p) => p.mean);
  const all = [...vals, ...means];
  const minVal = Math.min(...all);
  const maxVal = Math.max(...all);
  const span = Math.max(1e-6, maxVal - minVal);

  const toX = (idx: number) =>
    padX + (idx / Math.max(1, pts.length - 1)) * (width - 2 * padX);
  const toY = (v: number) =>
    height - padY - ((v - minVal) / span) * (height - 2 * padY);

  const rawPath = pts
    .map((p, i) => `${i === 0 ? 'M' : 'L'}${toX(i).toFixed(1)},${toY(p.value).toFixed(1)}`)
    .join(' ');
  const meanPath = pts
    .map((p, i) => `${i === 0 ? 'M' : 'L'}${toX(i).toFixed(1)},${toY(p.mean).toFixed(1)}`)
    .join(' ');

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-full h-32 bg-slate-50/70 border border-slate-200 rounded"
      role="img"
      aria-label={`ADWIN stream chart for ${snapshot.streamName}`}
    >
      <path d={rawPath} fill="none" stroke="#94a3b8" strokeWidth="1.25" />
      <path d={meanPath} fill="none" stroke="#1d4ed8" strokeWidth="2" />
      {pts.map((p, i) =>
        p.driftDetected ? (
          <line
            key={p.step}
            x1={toX(i)}
            x2={toX(i)}
            y1={4}
            y2={height - 4}
            stroke="#dc2626"
            strokeWidth="1.5"
            strokeDasharray="3 2"
          />
        ) : null,
      )}
    </svg>
  );
};

export const DriftMonitorWorkspace: React.FC<DriftMonitorWorkspaceProps> = ({
  activeDataset,
  models,
  streams,
  events,
  isDriftActive,
  feedbackList,
  onDriftUpdated,
  onAdaptiveRetrained,
}) => {
  const [selectedModelId, setSelectedModelId] = useState<string>('');
  const [streamOffset, setStreamOffset] = useState(0);
  const [isStreaming, setIsStreaming] = useState(false);
  const [isRetraining, setIsRetraining] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const supervisedModels = models.filter(
    (m) =>
      (!activeDataset || m.datasetId === activeDataset.id) &&
      m.algorithm !== 'isolation_forest',
  );
  const activeModelId =
    supervisedModels.find((m) => m.id === selectedModelId)?.id ??
    supervisedModels[0]?.id ??
    '';

  const runStream = async (mode: 'test_stream' | 'shifted_stress_test') => {
    if (!activeModelId) {
      setError('Train a supervised classifier first before streaming flow batches.');
      return;
    }
    setError(null);
    setStatusMessage(null);
    setIsStreaming(true);
    try {
      const res = await fetch('/api/drift/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          modelId: activeModelId,
          mode,
          offset: streamOffset,
          batchSize: 40,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || 'ADWIN streaming failed');
      }
      setStreamOffset((prev) => prev + 40);
      onDriftUpdated(data.driftState);
      setStatusMessage(
        `Processed ${data.processedCount} flows (${
          mode === 'shifted_stress_test' ? 'covariate shift stress test' : 'held-out test stream'
        }) · ${data.newEvents.length} ADWIN cut event(s) triggered.`,
      );
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to run ADWIN stream.');
    } finally {
      setIsStreaming(false);
    }
  };

  const handleReset = async () => {
    setError(null);
    setStatusMessage(null);
    const res = await fetch('/api/drift/reset', { method: 'POST' });
    const data = await res.json();
    onDriftUpdated(data);
    setStreamOffset(0);
    setStatusMessage('ADWIN adaptive windows reset.');
  };

  const handleAdaptiveRetrain = async () => {
    if (!activeDataset) return;
    setError(null);
    setStatusMessage(null);
    setIsRetraining(true);
    try {
      const res = await fetch('/api/models/retrain-adaptive', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ datasetId: activeDataset.id }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || 'Adaptive retraining failed');
      }
      onAdaptiveRetrained(data.models);
      setStatusMessage(
        `Retrained models with ${data.addedFeedbackSamples} analyst-verified flow sample(s).`,
      );
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Adaptive retraining failed.');
    } finally {
      setIsRetraining(false);
    }
  };

  const datasetFeedbackCount = activeDataset
    ? feedbackList.filter((f) => f.datasetId === activeDataset.id).length
    : feedbackList.length;

  return (
    <div className="space-y-8">
      {/* Control Header */}
      <div className="bg-white border border-slate-200 rounded-lg p-6">
        <div className="flex flex-wrap items-start justify-between gap-4 pb-5 border-b border-slate-100">
          <div>
            <div className="flex items-center gap-2.5">
              <h2 className="text-lg font-semibold text-slate-900">
                ADWIN Concept Drift Monitoring
              </h2>
              {isDriftActive && (
                <span className="inline-flex items-center gap-1 text-xs font-semibold text-red-700">
                  <AlertTriangle className="w-3.5 h-3.5 text-red-600" />
                  Recent Drift Cut Detected
                </span>
              )}
            </div>
            <p className="text-sm text-slate-600 mt-1">
              Adaptive Windowing (Bifet & Gavaldà, 2007, δ = 0.002) monitors supervised error rates, Isolation Forest anomaly scores, and primary feature z-shifts in real time.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleReset}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Reset Windows</span>
            </button>
            <button
              type="button"
              disabled={isRetraining || !activeDataset || datasetFeedbackCount === 0}
              onClick={handleAdaptiveRetrain}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>
                {isRetraining
                  ? 'Retraining...'
                  : `Adaptive Retrain (${datasetFeedbackCount} feedback)`}
              </span>
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-end justify-between gap-4 pt-5">
          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">
              Target Classifier Stream
            </label>
            <select
              value={activeModelId}
              onChange={(e) => setSelectedModelId(e.target.value)}
              disabled={supervisedModels.length === 0}
              className="px-3 py-2 text-sm bg-white border border-slate-300 rounded-md text-slate-900 min-w-[260px]"
            >
              {supervisedModels.length === 0 ? (
                <option value="">No trained supervised model</option>
              ) : (
                supervisedModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.displayName}
                  </option>
                ))
              )}
            </select>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              disabled={isStreaming || !activeModelId}
              onClick={() => runStream('test_stream')}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-sm font-medium text-white bg-blue-700 hover:bg-blue-800 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap cursor-pointer"
            >
              <Activity className="w-4 h-4" />
              <span>Stream Clean Test Batch (40 flows)</span>
            </button>

            <button
              type="button"
              disabled={isStreaming || !activeModelId}
              onClick={() => runStream('shifted_stress_test')}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-sm font-medium text-amber-900 bg-amber-50 border border-amber-300 hover:bg-amber-100 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap cursor-pointer"
            >
              <Zap className="w-4 h-4 text-amber-700" />
              <span>Run Covariate Shift Stress Test</span>
            </button>
          </div>
        </div>

        {statusMessage && (
          <p className="mt-4 text-xs font-medium text-blue-800 bg-blue-50 border border-blue-200 rounded px-3 py-2">
            {statusMessage}
          </p>
        )}
        {error && (
          <div className="mt-4 p-3 rounded-md bg-red-50 border border-red-200 flex items-start gap-2.5 text-sm text-red-800">
            <AlertCircle className="w-4 h-4 text-red-600 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}
      </div>

      {/* ADWIN Stream Cards */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {streams.map((s) => (
          <div key={s.streamName} className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
            <div className="flex items-start justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">{s.streamName}</h3>
                <p className="text-xs text-slate-500 mt-0.5 font-mono tabular-nums">
                  {s.totalObservations} obs · Window W = {s.currentWindowSize}
                </p>
              </div>
              <span
                className={`text-xs font-mono tabular-nums font-semibold ${
                  s.driftCount > 0 ? 'text-red-700' : 'text-slate-600'
                }`}
              >
                {s.driftCount} cut(s)
              </span>
            </div>

            <StreamChart snapshot={s} />

            <div className="grid grid-cols-2 gap-3 pt-2 border-t border-slate-100 text-xs">
              <div>
                <span className="text-slate-500 block">Window Mean</span>
                <span className="font-mono tabular-nums font-semibold text-slate-900">
                  {s.currentMean.toFixed(4)}
                </span>
              </div>
              <div>
                <span className="text-slate-500 block">Window Variance</span>
                <span className="font-mono tabular-nums font-semibold text-slate-900">
                  {s.currentVariance.toFixed(5)}
                </span>
              </div>
            </div>
          </div>
        ))}
      </div>

      {/* Drift Events Log */}
      <div className="bg-white border border-slate-200 rounded-lg p-6">
        <h3 className="text-base font-semibold text-slate-900 mb-4">
          Detected ADWIN Window Cut Events ({events.length})
        </h3>
        {events.length === 0 ? (
          <p className="text-sm text-slate-500">
            No statistically significant distribution shifts detected yet. Stream batches or run a covariate shift stress test above to observe ADWIN shrinking its adaptive window.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500 font-semibold">
                  <th className="py-2 pr-4">Stream</th>
                  <th className="py-2 px-3 text-right">Step</th>
                  <th className="py-2 px-3 text-right">Old Mean</th>
                  <th className="py-2 px-3 text-right">New Mean</th>
                  <th className="py-2 px-3 text-right">|Δ|</th>
                  <th className="py-2 px-3 text-right">Window Shrink</th>
                  <th className="py-2 pl-4 text-right">Timestamp</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {events.map((ev) => (
                  <tr key={ev.id} className="hover:bg-slate-50">
                    <td className="py-2.5 pr-4 font-medium text-slate-900">{ev.streamName}</td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                      #{ev.stepIndex}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">
                      {ev.previousMean.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900 font-medium">
                      {ev.newMean.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-red-700 font-semibold">
                      {ev.deltaMagnitude.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                      {ev.windowLengthBefore} → {ev.windowLengthAfter}
                    </td>
                    <td className="py-2.5 pl-4 text-right font-mono tabular-nums text-slate-500">
                      {new Date(ev.timestamp).toLocaleTimeString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
