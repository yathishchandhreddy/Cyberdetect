import React, { useRef, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Database,
  FileSpreadsheet,
  SlidersHorizontal,
  Upload,
} from 'lucide-react';
import type { DatasetMetadata } from '../types/ids.ts';

interface DatasetWorkspaceProps {
  datasets: DatasetMetadata[];
  activeDataset: DatasetMetadata | null;
  onSelectDataset: (id: string) => void;
  onDatasetUploaded: (dataset: DatasetMetadata) => void;
  onProceedToTraining: () => void;
}

export const DatasetWorkspace: React.FC<DatasetWorkspaceProps> = ({
  datasets,
  activeDataset,
  onSelectDataset,
  onDatasetUploaded,
  onProceedToTraining,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [missingPolicy, setMissingPolicy] = useState<'impute_median' | 'drop_rows'>('impute_median');
  const [scalingMethod, setScalingMethod] = useState<'z_score' | 'none'>('z_score');
  const [maxRows, setMaxRows] = useState<number>(8000);
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [featureSearch, setFeatureSearch] = useState('');

  const uploadCsvFile = async (file: File) => {
    setError(null);
    setIsUploading(true);
    try {
      const formData = new FormData();
      formData.append('file', file);
      formData.append('missingPolicy', missingPolicy);
      formData.append('scalingMethod', scalingMethod);
      formData.append('maxRows', String(maxRows));

      const res = await fetch('/api/datasets/upload', {
        method: 'POST',
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || 'CSV upload failed');
      }
      onDatasetUploaded(data.dataset);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to upload CSV file.');
    } finally {
      setIsUploading(false);
    }
  };

  const handleLoadSampleFixture = async () => {
    setError(null);
    setIsUploading(true);
    try {
      const res = await fetch('/api/datasets/load-sample', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          rowCount: 1200,
          missingPolicy,
          scalingMethod,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || 'Failed to load sample fixture');
      }
      onDatasetUploaded(data.dataset);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to load sample fixture.');
    } finally {
      setIsUploading(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void uploadCsvFile(file);
    }
  };

  const filteredProfiles = (activeDataset?.featureProfiles ?? []).filter((fp) =>
    fp.name.toLowerCase().includes(featureSearch.toLowerCase()),
  );

  const classEntries = Object.entries(activeDataset?.classDistribution ?? {}).sort(
    (a, b) => b[1] - a[1],
  );
  const totalRetained = activeDataset?.retainedRows ?? 1;

  return (
    <div className="space-y-8">
      {/* Top Upload & Preprocessing Config Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between gap-4 mb-4">
              <div>
                <h2 className="text-lg font-semibold text-slate-900">
                  CIC-IDS2017 CSV Ingestion
                </h2>
                <p className="text-sm text-slate-600 mt-1">
                  Upload any CIC-IDS2017 traffic flow CSV (e.g., Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv). Headers, Infinity/NaN cells, and constant features are cleaned automatically.
                </p>
              </div>
            </div>

            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
              className={`border border-dashed rounded-lg p-8 text-center transition-colors ${
                isDragging
                  ? 'border-blue-600 bg-blue-50/50'
                  : 'border-slate-300 bg-slate-50/60 hover:border-slate-400'
              }`}
            >
              <Upload className="w-7 h-7 text-slate-500 mx-auto mb-3" />
              <p className="text-sm font-medium text-slate-900">
                Drop a CIC-IDS2017 CSV file here, or select from disk
              </p>
              <p className="text-xs text-slate-500 mt-1">
                Max 40 MB upload · Stratified sampling up to {maxRows.toLocaleString()} rows for Node.js training
              </p>

              <input
                ref={fileInputRef}
                type="file"
                accept=".csv,text/csv"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) void uploadCsvFile(file);
                  e.target.value = '';
                }}
              />

              <div className="mt-5 flex flex-wrap items-center justify-center gap-3">
                <button
                  type="button"
                  disabled={isUploading}
                  onClick={() => fileInputRef.current?.click()}
                  className="px-4 py-2 text-sm font-medium text-white bg-blue-700 hover:bg-blue-800 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  {isUploading ? 'Preprocessing CSV...' : 'Select CSV File'}
                </button>
                <button
                  type="button"
                  disabled={isUploading}
                  onClick={handleLoadSampleFixture}
                  className="px-4 py-2 text-sm font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  Load Format Test Fixture (1,200 rows)
                </button>
              </div>
            </div>
          </div>

          {error && (
            <div className="mt-4 p-3 rounded-md bg-red-50 border border-red-200 flex items-start gap-2.5 text-sm text-red-800">
              <AlertCircle className="w-4 h-4 text-red-600 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}
        </div>

        {/* Preprocessing Controls */}
        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center gap-2 mb-4">
              <SlidersHorizontal className="w-4 h-4 text-slate-600" />
              <h2 className="text-lg font-semibold text-slate-900">
                Preprocessing Pipeline
              </h2>
            </div>

            <div className="space-y-4">
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                  Infinity / NaN Handling Policy
                </label>
                <div className="grid grid-cols-2 gap-2 p-1 bg-slate-100 rounded-md">
                  <button
                    type="button"
                    onClick={() => setMissingPolicy('impute_median')}
                    className={`px-3 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                      missingPolicy === 'impute_median'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Impute Median
                  </button>
                  <button
                    type="button"
                    onClick={() => setMissingPolicy('drop_rows')}
                    className={`px-3 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                      missingPolicy === 'drop_rows'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Drop Invalid Rows
                  </button>
                </div>
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                  Feature Normalization
                </label>
                <div className="grid grid-cols-2 gap-2 p-1 bg-slate-100 rounded-md">
                  <button
                    type="button"
                    onClick={() => setScalingMethod('z_score')}
                    className={`px-3 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                      scalingMethod === 'z_score'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Z-Score Standardization
                  </button>
                  <button
                    type="button"
                    onClick={() => setScalingMethod('none')}
                    className={`px-3 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                      scalingMethod === 'none'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Raw Numeric Scale
                  </button>
                </div>
              </div>

              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <label className="text-xs font-semibold text-slate-700">
                    Stratified Row Cap
                  </label>
                  <span className="text-xs font-mono tabular-nums text-slate-600">
                    {maxRows.toLocaleString()} rows
                  </span>
                </div>
                <input
                  type="range"
                  min={1000}
                  max={16000}
                  step={1000}
                  value={maxRows}
                  onChange={(e) => setMaxRows(Number(e.target.value))}
                  className="w-full accent-blue-700 cursor-pointer"
                />
                <p className="text-xs text-slate-500 mt-1">
                  Caps large multi-million-row CSVs proportionally per class so JS tree ensembles stay responsive inside container memory.
                </p>
              </div>
            </div>
          </div>

          {datasets.length > 0 && (
            <div className="mt-5 pt-4 border-t border-slate-100">
              <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                Stored Datasets ({datasets.length})
              </label>
              <select
                value={activeDataset?.id ?? ''}
                onChange={(e) => onSelectDataset(e.target.value)}
                className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
              >
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} ({d.retainedRows.toLocaleString()} rows · {d.selectedFeatureCount} features)
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>
      </div>

      {/* Empty State vs Active Dataset Audit */}
      {!activeDataset ? (
        <div className="bg-white border border-slate-200 rounded-lg p-12 text-center">
          <Database className="w-9 h-9 text-slate-400 mx-auto mb-3" />
          <h3 className="text-base font-semibold text-slate-900">
            No preprocessed dataset loaded yet
          </h3>
          <p className="text-sm text-slate-600 max-w-lg mx-auto mt-1.5">
            Upload a CIC-IDS2017 CSV file above or load the 1,200-row CIC-IDS2017 format test fixture to inspect column diagnostics, class balance, and train ML models.
          </p>
        </div>
      ) : (
        <div className="space-y-6">
          {/* Dataset Summary Strip */}
          <div className="bg-white border border-slate-200 rounded-lg p-6">
            <div className="flex flex-wrap items-center justify-between gap-4 pb-5 border-b border-slate-100">
              <div>
                <div className="flex items-center gap-2 text-xs text-slate-500">
                  <span>Active Dataset</span>
                  <span aria-hidden="true">·</span>
                  <span>
                    {activeDataset.isSyntheticSampleFixture
                      ? 'Synthetic CIC-IDS2017 Format Fixture'
                      : 'User Uploaded CSV'}
                  </span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono tabular-nums">
                    {new Date(activeDataset.uploadedAt).toLocaleString()}
                  </span>
                </div>
                <h3 className="text-lg font-semibold text-slate-900 mt-1">
                  {activeDataset.name}
                </h3>
              </div>

              <button
                type="button"
                onClick={onProceedToTraining}
                className="px-4 py-2 text-sm font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                Train ML Models on Dataset
              </button>
            </div>

            <div className="grid grid-cols-2 md:grid-cols-5 gap-6 pt-5">
              <div>
                <p className="text-xs text-slate-500">Retained / Source Rows</p>
                <p className="text-xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
                  {activeDataset.retainedRows.toLocaleString()}{' '}
                  <span className="text-xs font-normal text-slate-500">
                    / {activeDataset.totalRowsInFile.toLocaleString()}
                  </span>
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-500">Stratified Split (80/20)</p>
                <p className="text-xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
                  {activeDataset.trainRows.toLocaleString()} / {activeDataset.testRows.toLocaleString()}
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-500">Active Numeric Features</p>
                <p className="text-xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
                  {activeDataset.selectedFeatureCount}{' '}
                  <span className="text-xs font-normal text-slate-500">
                    / {activeDataset.originalFeatureCount}
                  </span>
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-500">Infinity Cells Handled</p>
                <p className="text-xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
                  {activeDataset.infinityCellsHandled.toLocaleString()}
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-500">NaN / Empty Cells</p>
                <p className="text-xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
                  {activeDataset.nanCellsHandled.toLocaleString()}
                </p>
              </div>
            </div>
          </div>

          {/* Class Balance & Dropped Columns */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-6">
              <h3 className="text-base font-semibold text-slate-900 mb-4">
                Class Distribution ({classEntries.length} labels)
              </h3>
              <div className="space-y-3">
                {classEntries.map(([label, count]) => {
                  const pct = ((count / totalRetained) * 100).toFixed(1);
                  const isBenign = label === 'BENIGN';
                  return (
                    <div key={label}>
                      <div className="flex items-center justify-between text-xs mb-1">
                        <span className="font-medium text-slate-800">{label}</span>
                        <span className="font-mono tabular-nums text-slate-600">
                          {count.toLocaleString()} ({pct}%)
                        </span>
                      </div>
                      <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
                        <div
                          className={`h-full rounded-full ${
                            isBenign ? 'bg-emerald-600' : 'bg-blue-700'
                          }`}
                          style={{ width: `${Math.max(2, (count / totalRetained) * 100)}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6">
              <h3 className="text-base font-semibold text-slate-900 mb-4">
                Pruned Columns ({activeDataset.droppedColumns.length})
              </h3>
              {activeDataset.droppedColumns.length === 0 ? (
                <div className="flex items-center gap-2 text-sm text-emerald-700">
                  <CheckCircle2 className="w-4 h-4" />
                  <span>All columns contained valid non-constant numeric data.</span>
                </div>
              ) : (
                <div className="divide-y divide-slate-100 max-h-60 overflow-y-auto">
                  {activeDataset.droppedColumns.map((dc) => (
                    <div key={dc.name} className="py-2 flex items-center justify-between gap-4 text-xs">
                      <span className="font-mono text-slate-800 truncate">{dc.name}</span>
                      <span className="text-slate-500 shrink-0">{dc.reason}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Feature Diagnostics Table */}
          <div className="bg-white border border-slate-200 rounded-lg p-6">
            <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
              <div className="flex items-center gap-2">
                <FileSpreadsheet className="w-4 h-4 text-slate-600" />
                <h3 className="text-base font-semibold text-slate-900">
                  Preprocessed Feature Statistics
                </h3>
              </div>
              <input
                type="text"
                value={featureSearch}
                onChange={(e) => setFeatureSearch(e.target.value)}
                placeholder="Filter feature name..."
                className="px-3 py-1.5 text-sm bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600 w-64"
              />
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 text-xs font-semibold text-slate-500">
                    <th className="py-2.5 pr-4">Feature</th>
                    <th className="py-2.5 px-4 text-right">Mean</th>
                    <th className="py-2.5 px-4 text-right">Std Dev</th>
                    <th className="py-2.5 px-4 text-right">Min</th>
                    <th className="py-2.5 px-4 text-right">Max</th>
                    <th className="py-2.5 px-4 text-right">Infinity</th>
                    <th className="py-2.5 pl-4 text-right">NaN</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 text-xs">
                  {filteredProfiles.map((fp) => (
                    <tr key={fp.name} className="hover:bg-slate-50/80">
                      <td className="py-2.5 pr-4 font-medium text-slate-900">
                        {fp.name}
                        {fp.droppedReason && (
                          <span className="ml-2 text-amber-700 font-normal">
                            ({fp.droppedReason})
                          </span>
                        )}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                        {fp.mean.toLocaleString()}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                        {fp.std.toLocaleString()}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                        {fp.min.toLocaleString()}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                        {fp.max.toLocaleString()}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                        {fp.infinityCount}
                      </td>
                      <td className="py-2.5 pl-4 text-right font-mono tabular-nums text-slate-600">
                        {fp.nullOrNaNCount}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
