import React, { useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Eye,
  Info,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import type {
  AnalystVerdict,
  DatasetMetadata,
  FlowPredictionRecord,
  RiskLevel,
} from '../types/ids.ts';
import type { TrainedModelSummary } from './types.ts';

interface ThreatInspectorWorkspaceProps {
  activeDataset: DatasetMetadata | null;
  models: TrainedModelSummary[];
  selectedModelId: string | null;
  onSelectModelId: (id: string) => void;
  predictions: FlowPredictionRecord[];
  onPredictionsEvaluated: (preds: FlowPredictionRecord[]) => void;
  onFeedbackSubmitted: (updatedPrediction: FlowPredictionRecord) => void;
}

const RISK_STYLES: Record<RiskLevel, { text: string; bg: string; icon: React.ReactNode }> = {
  Critical: {
    text: 'text-red-700',
    bg: 'bg-red-50 border-red-200',
    icon: <ShieldAlert className="w-3.5 h-3.5 text-red-600 shrink-0" />,
  },
  High: {
    text: 'text-amber-800',
    bg: 'bg-amber-50 border-amber-200',
    icon: <AlertTriangle className="w-3.5 h-3.5 text-amber-600 shrink-0" />,
  },
  Medium: {
    text: 'text-blue-800',
    bg: 'bg-blue-50 border-blue-200',
    icon: <Info className="w-3.5 h-3.5 text-blue-600 shrink-0" />,
  },
  Low: {
    text: 'text-emerald-800',
    bg: 'bg-emerald-50 border-emerald-200',
    icon: <ShieldCheck className="w-3.5 h-3.5 text-emerald-600 shrink-0" />,
  },
};

export const ThreatInspectorWorkspace: React.FC<ThreatInspectorWorkspaceProps> = ({
  activeDataset,
  models,
  selectedModelId,
  onSelectModelId,
  predictions,
  onPredictionsEvaluated,
  onFeedbackSubmitted,
}) => {
  const [riskFilter, setRiskFilter] = useState<'ALL' | RiskLevel>('ALL');
  const [searchQuery, setSearchQuery] = useState('');
  const [sampleLimit, setSampleLimit] = useState(30);
  const [sampleOffset, setSampleOffset] = useState(0);
  const [isEvaluating, setIsEvaluating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activePredictionId, setActivePredictionId] = useState<string | null>(null);

  // Feedback form state
  const [verdict, setVerdict] = useState<AnalystVerdict>('confirmed_threat');
  const [correctedLabel, setCorrectedLabel] = useState('');
  const [notes, setNotes] = useState('');
  const [isSavingFeedback, setIsSavingFeedback] = useState(false);

  const supervisedModels = models.filter(
    (m) =>
      (!activeDataset || m.datasetId === activeDataset.id) &&
      m.algorithm !== 'isolation_forest',
  );

  const currentModelId =
    supervisedModels.find((m) => m.id === selectedModelId)?.id ??
    supervisedModels[0]?.id ??
    null;

  const modelPredictions = currentModelId
    ? predictions.filter((p) => p.modelId === currentModelId)
    : [];

  const filteredPredictions = modelPredictions.filter((p) => {
    if (riskFilter !== 'ALL' && p.risk.level !== riskFilter) return false;
    if (searchQuery.trim()) {
      const q = searchQuery.toLowerCase();
      return (
        p.predictedLabel.toLowerCase().includes(q) ||
        String(p.rowIndex).includes(q) ||
        (p.actualLabel ?? '').toLowerCase().includes(q)
      );
    }
    return true;
  });

  const inspected =
    filteredPredictions.find((p) => p.id === activePredictionId) ??
    filteredPredictions[0] ??
    null;

  const handleEvaluate = async () => {
    if (!currentModelId) return;
    setError(null);
    setIsEvaluating(true);
    try {
      const res = await fetch('/api/predictions/evaluate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          modelId: currentModelId,
          offset: sampleOffset,
          limit: sampleLimit,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || 'Failed to evaluate flows');
      }
      onPredictionsEvaluated(data.predictions);
      if (data.predictions?.length > 0) {
        setActivePredictionId(data.predictions[0].id);
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Prediction evaluation failed.');
    } finally {
      setIsEvaluating(false);
    }
  };

  const handleSubmitFeedback = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!inspected) return;
    setIsSavingFeedback(true);
    setError(null);
    try {
      const res = await fetch('/api/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          predictionId: inspected.id,
          verdict,
          correctedLabel:
            verdict === 'reclassified'
              ? correctedLabel || inspected.predictedLabel
              : inspected.predictedLabel,
          notes,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || 'Failed to submit feedback');
      }
      if (data.prediction) {
        onFeedbackSubmitted(data.prediction);
      }
      setNotes('');
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to save feedback.');
    } finally {
      setIsSavingFeedback(false);
    }
  };

  if (supervisedModels.length === 0) {
    return (
      <div className="bg-white border border-slate-200 rounded-lg p-12 text-center">
        <Eye className="w-9 h-9 text-slate-400 mx-auto mb-3" />
        <h3 className="text-base font-semibold text-slate-900">
          No supervised classifier trained yet
        </h3>
        <p className="text-sm text-slate-600 max-w-md mx-auto mt-1.5">
          Train Decision Tree, Random Forest, or XGBoost in Model Benchmarks to run flow threat scoring, TreeSHAP feature attribution, and analyst triage.
        </p>
      </div>
    );
  }

  const maxAbsShap = Math.max(
    0.001,
    ...(inspected?.explainability.topContributions.map((c) => c.absImpact) ?? [0.001]),
  );

  return (
    <div className="space-y-6">
      {/* Control Toolbar */}
      <div className="bg-white border border-slate-200 rounded-lg p-5 flex flex-wrap items-end justify-between gap-4">
        <div className="flex flex-wrap items-end gap-4">
          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">
              Active Classifier
            </label>
            <select
              value={currentModelId ?? ''}
              onChange={(e) => onSelectModelId(e.target.value)}
              className="px-3 py-2 text-sm bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
            >
              {supervisedModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.displayName} (Acc {(m.metrics.accuracy * 100).toFixed(1)}%)
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">
              Test Offset
            </label>
            <input
              type="number"
              min={0}
              step={10}
              value={sampleOffset}
              onChange={(e) => setSampleOffset(Math.max(0, Number(e.target.value)))}
              className="w-24 px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900"
            />
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">
              Batch Size
            </label>
            <select
              value={sampleLimit}
              onChange={(e) => setSampleLimit(Number(e.target.value))}
              className="px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900"
            >
              <option value={20}>20 flows</option>
              <option value={30}>30 flows</option>
              <option value={50}>50 flows</option>
            </select>
          </div>
        </div>

        <button
          type="button"
          disabled={isEvaluating}
          onClick={handleEvaluate}
          className="px-4 py-2 text-sm font-medium text-white bg-blue-700 hover:bg-blue-800 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
        >
          {isEvaluating ? 'Computing Predictions & SHAP...' : 'Evaluate Flows & TreeSHAP'}
        </button>
      </div>

      {error && (
        <div className="p-3 rounded-md bg-red-50 border border-red-200 flex items-start gap-2.5 text-sm text-red-800">
          <AlertCircle className="w-4 h-4 text-red-600 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {modelPredictions.length === 0 ? (
        <div className="bg-white border border-slate-200 rounded-lg p-12 text-center">
          <p className="text-sm text-slate-600">
            Click <span className="font-medium text-slate-900">Evaluate Flows & TreeSHAP</span> to score held-out flows, fuse Isolation Forest anomaly scores, and generate Shapley explanations.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left: Flow Queue Table */}
          <div className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-5">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
              <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
                {(['ALL', 'Critical', 'High', 'Medium', 'Low'] as const).map((lvl) => (
                  <button
                    key={lvl}
                    type="button"
                    onClick={() => setRiskFilter(lvl)}
                    className={`px-2.5 py-1 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                      riskFilter === lvl
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {lvl}
                  </button>
                ))}
              </div>

              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search label or row..."
                className="px-3 py-1.5 text-xs bg-white border border-slate-300 rounded-md text-slate-900 w-44"
              />
            </div>

            <div className="overflow-x-auto max-h-[620px] overflow-y-auto">
              <table className="w-full text-left border-collapse">
                <thead className="sticky top-0 bg-white">
                  <tr className="border-b border-slate-200 text-xs font-semibold text-slate-500">
                    <th className="py-2 pr-2">Row</th>
                    <th className="py-2 px-2">Predicted Class</th>
                    <th className="py-2 px-2 text-right">Attack Prob</th>
                    <th className="py-2 px-2 text-right">Iso Score</th>
                    <th className="py-2 px-2 text-right">Risk</th>
                    <th className="py-2 pl-2">Triage</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 text-xs">
                  {filteredPredictions.map((p) => {
                    const isSelected = inspected?.id === p.id;
                    const style = RISK_STYLES[p.risk.level];
                    return (
                      <tr
                        key={p.id}
                        onClick={() => {
                          setActivePredictionId(p.id);
                          setCorrectedLabel(p.actualLabel ?? p.predictedLabel);
                        }}
                        className={`cursor-pointer transition-colors ${
                          isSelected ? 'bg-blue-50/60' : 'hover:bg-slate-50'
                        }`}
                      >
                        <td className="py-2.5 pr-2 font-mono tabular-nums text-slate-500">
                          #{p.rowIndex}
                        </td>
                        <td className="py-2.5 px-2">
                          <div className="font-medium text-slate-900">{p.predictedLabel}</div>
                          {p.actualLabel && (
                            <div className="text-[11px] text-slate-500">
                              Actual: {p.actualLabel}
                            </div>
                          )}
                        </td>
                        <td className="py-2.5 px-2 text-right font-mono tabular-nums text-slate-800">
                          {(p.attackProbability * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-2 text-right font-mono tabular-nums text-slate-700">
                          {p.isolationScore.toFixed(3)}
                        </td>
                        <td className="py-2.5 px-2 text-right">
                          <span className={`inline-flex items-center gap-1 font-mono tabular-nums font-semibold ${style.text}`}>
                            {style.icon}
                            {p.risk.score}
                          </span>
                        </td>
                        <td className="py-2.5 pl-2 text-slate-600">
                          {p.feedback ? (
                            <span className="inline-flex items-center gap-1 text-emerald-700 font-medium">
                              <CheckCircle2 className="w-3.5 h-3.5" />
                              Reviewed
                            </span>
                          ) : (
                            <span className="text-slate-400">Pending</span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Right: Forensic Risk, TreeSHAP & Analyst Feedback */}
          {inspected && (
            <div className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6 space-y-6">
              {/* Risk Header */}
              <div className={`p-4 rounded-md border ${RISK_STYLES[inspected.risk.level].bg}`}>
                <div className="flex items-center justify-between gap-3">
                  <div className="flex items-center gap-2">
                    {RISK_STYLES[inspected.risk.level].icon}
                    <span className={`text-sm font-semibold ${RISK_STYLES[inspected.risk.level].text}`}>
                      {inspected.risk.level} Risk · {inspected.predictedLabel}
                    </span>
                  </div>
                  <span className={`text-lg font-bold font-mono tabular-nums ${RISK_STYLES[inspected.risk.level].text}`}>
                    {inspected.risk.score}/100
                  </span>
                </div>
                <p className="text-xs text-slate-700 mt-2">
                  {inspected.risk.recommendedAction}
                </p>

                <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 mt-3 pt-3 border-t border-slate-200/70 text-xs">
                  <div className="flex justify-between">
                    <span className="text-slate-600">Attack Prob:</span>
                    <span className="font-mono tabular-nums font-medium">
                      {(inspected.risk.supervisedAttackProbability * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-600">Isolation Score:</span>
                    <span className="font-mono tabular-nums font-medium">
                      {inspected.risk.isolationAnomalyScore.toFixed(3)}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-600">Family Severity:</span>
                    <span className="font-mono tabular-nums font-medium">
                      {inspected.risk.attackSeverityWeight.toFixed(2)}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-600">Drift Penalty:</span>
                    <span className="font-mono tabular-nums font-medium">
                      +{(inspected.risk.driftPenalty * 100).toFixed(0)} pts
                    </span>
                  </div>
                </div>
              </div>

              {/* SHAP Waterfall */}
              <div>
                <div className="flex items-center justify-between gap-2 mb-1">
                  <h4 className="text-sm font-semibold text-slate-900">
                    Feature Attribution ({inspected.explainability.method})
                  </h4>
                </div>
                <div className="flex items-center gap-2 text-xs text-slate-500 mb-3 font-mono tabular-nums">
                  <span>Base E[f(X)]: {inspected.explainability.baseValue.toFixed(3)}</span>
                  <span aria-hidden="true">→</span>
                  <span>Output f(x): {inspected.explainability.predictedValue.toFixed(3)}</span>
                </div>

                {inspected.explainability.topContributions.length === 0 ? (
                  <p className="text-xs text-slate-500">
                    No single feature contributed beyond threshold for this prediction.
                  </p>
                ) : (
                  <div className="space-y-2.5">
                    {inspected.explainability.topContributions.map((c) => {
                      const widthPct = Math.max(4, (c.absImpact / maxAbsShap) * 100);
                      const isPositive = c.shapValue >= 0;
                      return (
                        <div key={c.feature} className="text-xs">
                          <div className="flex items-center justify-between gap-2 mb-1">
                            <span className="font-medium text-slate-800 truncate">
                              {c.feature}{' '}
                              <span className="text-slate-500 font-mono font-normal">
                                = {c.featureValue}
                              </span>
                            </span>
                            <span
                              className={`font-mono tabular-nums font-semibold shrink-0 ${
                                isPositive ? 'text-red-700' : 'text-emerald-700'
                              }`}
                            >
                              {isPositive ? '+' : ''}
                              {c.shapValue.toFixed(4)}
                            </span>
                          </div>
                          <div className="w-full h-2 bg-slate-100 rounded overflow-hidden">
                            <div
                              className={`h-full rounded ${
                                isPositive ? 'bg-red-600' : 'bg-emerald-600'
                              }`}
                              style={{ width: `${widthPct}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* Analyst Feedback */}
              <form onSubmit={handleSubmitFeedback} className="pt-5 border-t border-slate-200 space-y-3">
                <h4 className="text-sm font-semibold text-slate-900">
                  Analyst Feedback Loop
                </h4>

                <div className="grid grid-cols-3 gap-1.5 p-1 bg-slate-100 rounded-md">
                  {(
                    [
                      ['confirmed_threat', 'Confirm'],
                      ['false_positive', 'False Positive'],
                      ['reclassified', 'Reclassify'],
                    ] as const
                  ).map(([val, lbl]) => (
                    <button
                      key={val}
                      type="button"
                      onClick={() => setVerdict(val)}
                      className={`px-2 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                        verdict === val
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>

                {verdict === 'reclassified' && activeDataset && (
                  <div>
                    <label className="block text-xs font-medium text-slate-700 mb-1">
                      Corrected Class Label
                    </label>
                    <select
                      value={correctedLabel || inspected.predictedLabel}
                      onChange={(e) => setCorrectedLabel(e.target.value)}
                      className="w-full px-3 py-1.5 text-xs bg-white border border-slate-300 rounded-md text-slate-900"
                    >
                      {activeDataset.inverseLabelMapping.map((lbl) => (
                        <option key={lbl} value={lbl}>
                          {lbl}
                        </option>
                      ))}
                    </select>
                  </div>
                )}

                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">
                    SOC Triage Note
                  </label>
                  <input
                    type="text"
                    value={notes}
                    onChange={(e) => setNotes(e.target.value)}
                    placeholder="Optional rationale for retraining pool..."
                    className="w-full px-3 py-1.5 text-xs bg-white border border-slate-300 rounded-md text-slate-900"
                  />
                </div>

                <button
                  type="submit"
                  disabled={isSavingFeedback}
                  className="w-full px-4 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-50 rounded-md transition-colors cursor-pointer"
                >
                  {isSavingFeedback
                    ? 'Saving Feedback...'
                    : 'Submit Verdict & Update ADWIN Error Stream'}
                </button>

                {inspected.feedback && (
                  <p className="text-xs text-emerald-700">
                    Latest verdict: <span className="font-medium">{inspected.feedback.verdict}</span> · Corrected label: <span className="font-medium">{inspected.feedback.correctedLabel}</span>
                  </p>
                )}
              </form>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
