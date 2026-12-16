import { randomUUID } from 'node:crypto';
import { parse } from 'csv-parse/sync';
import type {
  ColumnProfile,
  DatasetMetadata,
  PreprocessedDataset,
} from '../types/ids.ts';

const IGNORED_IDENTIFIER_COLUMNS = new Set([
  'flow id',
  'source ip',
  'src ip',
  'destination ip',
  'dst ip',
  'timestamp',
  'external ip',
  'simillarhttp',
  'unnamed: 0',
]);

const LABEL_COLUMN_CANDIDATES = ['label', 'attack', 'class', 'category'];

function normalizeLabelString(raw: string): string {
  const cleaned = raw
    .replace(/\uFFFD/g, '-') // CIC-IDS2017 replacement char in Web Attack labels
    .replace(/[\x00-\x1F\x7F-\x9F]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();

  if (!cleaned) return 'UNKNOWN';
  if (/^benign$/i.test(cleaned)) return 'BENIGN';
  if (/web\s*attack.*brute\s*force/i.test(cleaned)) return 'Web Attack - Brute Force';
  if (/web\s*attack.*xss/i.test(cleaned)) return 'Web Attack - XSS';
  if (/web\s*attack.*sql/i.test(cleaned)) return 'Web Attack - Sql Injection';
  return cleaned;
}

function seededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function computeMedian(sortedValues: number[]): number {
  if (sortedValues.length === 0) return 0;
  const mid = Math.floor(sortedValues.length / 2);
  if (sortedValues.length % 2 === 0) {
    return (sortedValues[mid - 1] + sortedValues[mid]) / 2;
  }
  return sortedValues[mid];
}

export interface PreprocessOptions {
  datasetName: string;
  missingPolicy?: 'impute_median' | 'drop_rows';
  scalingMethod?: 'none' | 'z_score';
  maxRows?: number;
  testRatio?: number;
  isSyntheticSampleFixture?: boolean;
}

export function preprocessCicIdsCsv(
  csvContent: string,
  options: PreprocessOptions,
): PreprocessedDataset {
  const missingPolicy = options.missingPolicy ?? 'impute_median';
  const scalingMethod = options.scalingMethod ?? 'z_score';
  const maxRows = Math.min(20000, Math.max(100, options.maxRows ?? 8000));
  const testRatio = Math.min(0.4, Math.max(0.1, options.testRatio ?? 0.2));

  const records = parse(csvContent, {
    columns: (headers: string[]) => headers.map((h) => h.trim()),
    skip_empty_lines: true,
    trim: true,
    relax_column_count: true,
  }) as Record<string, string>[];

  if (!records || records.length < 20) {
    throw new Error('CSV must contain at least 20 valid data rows for preprocessing and stratified splitting.');
  }

  const rawHeaders = Object.keys(records[0]);
  const labelHeader = rawHeaders.find((h) =>
    LABEL_COLUMN_CANDIDATES.includes(h.toLowerCase().trim()),
  );
  if (!labelHeader) {
    throw new Error(
      `Could not find a label column (expected one of: Label, Attack, Class). Found headers: ${rawHeaders.slice(0, 10).join(', ')}`,
    );
  }

  // Deterministic reservoir-like stratified cap if CSV is huge
  let workingRecords = records;
  if (records.length > maxRows) {
    const byLabel = new Map<string, Record<string, string>[]>();
    for (const row of records) {
      const lbl = normalizeLabelString(String(row[labelHeader] ?? ''));
      const arr = byLabel.get(lbl) ?? [];
      arr.push(row);
      byLabel.set(lbl, arr);
    }
    const rng = seededRandom(42);
    const sampled: Record<string, string>[] = [];
    for (const [, group] of byLabel.entries()) {
      const quota = Math.max(
        Math.min(group.length, 5),
        Math.round((group.length / records.length) * maxRows),
      );
      const copy = [...group];
      for (let i = copy.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [copy[i], copy[j]] = [copy[j], copy[i]];
      }
      sampled.push(...copy.slice(0, Math.min(quota, copy.length)));
    }
    workingRecords = sampled.slice(0, maxRows);
  }

  const candidateFeatures = rawHeaders.filter((h) => h !== labelHeader);
  const droppedColumns: { name: string; reason: string }[] = [];
  const numericFeatures: string[] = [];

  for (const col of candidateFeatures) {
    if (IGNORED_IDENTIFIER_COLUMNS.has(col.toLowerCase())) {
      droppedColumns.push({ name: col, reason: 'Non-predictive identifier / timestamp' });
      continue;
    }
    // Check if column is numeric across a probe of rows
    let nonNumericCount = 0;
    let checked = 0;
    for (let i = 0; i < Math.min(workingRecords.length, 100); i++) {
      const raw = String(workingRecords[i][col] ?? '').trim();
      if (!raw || /^(nan|null|infinity|-infinity|inf|-inf)$/i.test(raw)) {
        checked++;
        continue;
      }
      checked++;
      if (!Number.isFinite(Number(raw))) {
        nonNumericCount++;
      }
    }
    if (checked > 0 && nonNumericCount / checked > 0.2) {
      droppedColumns.push({ name: col, reason: 'Non-numeric categorical or malformed column' });
    } else {
      numericFeatures.push(col);
    }
  }

  if (numericFeatures.length < 2) {
    throw new Error('Dataset must contain at least 2 numeric flow feature columns.');
  }

  // Parse numeric matrix & detect NaN / Infinity
  let totalInfinityCells = 0;
  let totalNanCells = 0;
  const colInfCounts = new Array<number>(numericFeatures.length).fill(0);
  const colNanCounts = new Array<number>(numericFeatures.length).fill(0);
  const finiteBuckets: number[][] = numericFeatures.map(() => []);

  const parsedRows: { values: (number | null)[]; label: string; originalIndex: number }[] = [];

  for (let rIdx = 0; rIdx < workingRecords.length; rIdx++) {
    const rec = workingRecords[rIdx];
    const label = normalizeLabelString(String(rec[labelHeader] ?? ''));
    const rowVals: (number | null)[] = new Array(numericFeatures.length).fill(null);
    let rowHasMissing = false;

    for (let cIdx = 0; cIdx < numericFeatures.length; cIdx++) {
      const raw = String(rec[numericFeatures[cIdx]] ?? '').trim();
      if (/^(infinity|-infinity|inf|-inf)$/i.test(raw)) {
        totalInfinityCells++;
        colInfCounts[cIdx]++;
        rowHasMissing = true;
      } else if (!raw || /^(nan|null|na)$/i.test(raw)) {
        totalNanCells++;
        colNanCounts[cIdx]++;
        rowHasMissing = true;
      } else {
        const num = Number(raw);
        if (!Number.isFinite(num)) {
          totalNanCells++;
          colNanCounts[cIdx]++;
          rowHasMissing = true;
        } else {
          rowVals[cIdx] = num;
          finiteBuckets[cIdx].push(num);
        }
      }
    }

    if (missingPolicy === 'drop_rows' && rowHasMissing) {
      continue;
    }
    parsedRows.push({ values: rowVals, label, originalIndex: rIdx + 1 });
  }

  if (parsedRows.length < 20) {
    throw new Error('Too few rows remained after handling missing/Infinity values (minimum 20 required).');
  }

  // Compute medians, means, stds, and drop zero-variance columns
  const keptIndices: number[] = [];
  const featureNames: string[] = [];
  const featureMedians: number[] = [];
  const featureMeans: number[] = [];
  const featureStds: number[] = [];
  const featureProfiles: ColumnProfile[] = [];

  for (let cIdx = 0; cIdx < numericFeatures.length; cIdx++) {
    const colName = numericFeatures[cIdx];
    const bucket = finiteBuckets[cIdx];
    if (bucket.length === 0) {
      droppedColumns.push({ name: colName, reason: 'All values NaN or Infinity' });
      continue;
    }
    const sorted = [...bucket].sort((a, b) => a - b);
    const median = computeMedian(sorted);
    const min = sorted[0];
    const max = sorted[sorted.length - 1];
    const sum = bucket.reduce((acc, v) => acc + v, 0);
    const mean = sum / bucket.length;
    const variance =
      bucket.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) /
      Math.max(1, bucket.length);
    const std = Math.sqrt(variance);

    if (std < 1e-12) {
      droppedColumns.push({ name: colName, reason: 'Zero variance (constant column)' });
      featureProfiles.push({
        name: colName,
        nullOrNaNCount: colNanCounts[cIdx],
        infinityCount: colInfCounts[cIdx],
        mean: Number(mean.toFixed(4)),
        std: 0,
        min: Number(min.toFixed(4)),
        max: Number(max.toFixed(4)),
        droppedReason: 'Zero variance',
      });
      continue;
    }

    keptIndices.push(cIdx);
    featureNames.push(colName);
    featureMedians.push(median);
    featureMeans.push(mean);
    featureStds.push(std);
    featureProfiles.push({
      name: colName,
      nullOrNaNCount: colNanCounts[cIdx],
      infinityCount: colInfCounts[cIdx],
      mean: Number(mean.toFixed(4)),
      std: Number(std.toFixed(4)),
      min: Number(min.toFixed(4)),
      max: Number(max.toFixed(4)),
    });
  }

  if (featureNames.length < 2) {
    throw new Error('Fewer than 2 non-constant numeric features remained after preprocessing.');
  }

  // Encode labels: guarantee BENIGN is 0 if present, then deterministic alphabetical order
  const uniqueLabels = Array.from(new Set(parsedRows.map((r) => r.label))).sort((a, b) => {
    if (a === 'BENIGN') return -1;
    if (b === 'BENIGN') return 1;
    return a.localeCompare(b);
  });

  if (uniqueLabels.length < 2) {
    throw new Error(
      `Dataset contains only a single class ("${uniqueLabels[0]}"). Supervised classifiers require at least 2 distinct classes.`,
    );
  }

  const labelMapping: Record<string, number> = {};
  uniqueLabels.forEach((lbl, idx) => {
    labelMapping[lbl] = idx;
  });

  const classDistribution: Record<string, number> = {};
  for (const lbl of uniqueLabels) classDistribution[lbl] = 0;

  // Build final feature vectors
  interface BuiltSample {
    x: number[];
    y: number;
    label: string;
    rowIndex: number;
    rawFeatures: Record<string, number>;
  }
  const builtSamples: BuiltSample[] = [];

  for (const row of parsedRows) {
    const vec: number[] = new Array(keptIndices.length);
    const rawFeatures: Record<string, number> = {};
    for (let j = 0; j < keptIndices.length; j++) {
      const origColIdx = keptIndices[j];
      const rawVal = row.values[origColIdx] ?? featureMedians[j];
      rawFeatures[featureNames[j]] = Number(rawVal.toFixed(4));
      vec[j] =
        scalingMethod === 'z_score'
          ? (rawVal - featureMeans[j]) / featureStds[j]
          : rawVal;
    }
    classDistribution[row.label] = (classDistribution[row.label] ?? 0) + 1;
    builtSamples.push({
      x: vec,
      y: labelMapping[row.label],
      label: row.label,
      rowIndex: row.originalIndex,
      rawFeatures,
    });
  }

  // Stratified train/test split
  const rng = seededRandom(1337);
  const byClass = new Map<number, BuiltSample[]>();
  for (const sample of builtSamples) {
    const arr = byClass.get(sample.y) ?? [];
    arr.push(sample);
    byClass.set(sample.y, arr);
  }

  const trainSamples: BuiltSample[] = [];
  const testSamples: BuiltSample[] = [];

  for (const [, group] of byClass.entries()) {
    const shuffled = [...group];
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }
    const testCount = Math.max(1, Math.min(shuffled.length - 1, Math.round(shuffled.length * testRatio)));
    if (shuffled.length === 1) {
      trainSamples.push(shuffled[0]);
    } else {
      testSamples.push(...shuffled.slice(0, testCount));
      trainSamples.push(...shuffled.slice(testCount));
    }
  }

  // Shuffle train and test splits so classes are mixed
  const shuffleInPlace = (arr: BuiltSample[]) => {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
  };
  shuffleInPlace(trainSamples);
  shuffleInPlace(testSamples);

  const metadata: DatasetMetadata = {
    id: randomUUID(),
    name: options.datasetName,
    uploadedAt: new Date().toISOString(),
    totalRowsInFile: records.length,
    retainedRows: builtSamples.length,
    trainRows: trainSamples.length,
    testRows: testSamples.length,
    originalFeatureCount: candidateFeatures.length,
    selectedFeatureCount: featureNames.length,
    featureNames,
    droppedColumns,
    infinityCellsHandled: totalInfinityCells,
    nanCellsHandled: totalNanCells,
    missingPolicy,
    scalingMethod,
    classDistribution,
    labelMapping,
    inverseLabelMapping: uniqueLabels,
    featureProfiles,
    isSyntheticSampleFixture: Boolean(options.isSyntheticSampleFixture),
  };

  return {
    metadata,
    featureMeans,
    featureStds,
    featureMedians,
    trainX: trainSamples.map((s) => s.x),
    trainY: trainSamples.map((s) => s.y),
    testX: testSamples.map((s) => s.x),
    testY: testSamples.map((s) => s.y),
    rawTestRows: testSamples.map((s) => ({
      rowIndex: s.rowIndex,
      originalLabel: s.label,
      features: s.rawFeatures,
    })),
  };
}

/**
 * Generates a realistic CIC-IDS2017-schema CSV test fixture (with authentic header whitespace,
 * Infinity/NaN edge cases, constant columns, and realistic multi-class flow distributions)
 * ONLY when requested explicitly by the user to test the ML pipeline without uploading a 200MB file.
 */
export function generateCicIds2017SampleCsv(rowCount = 1200): string {
  const headers = [
    ' Flow ID',
    ' Source IP',
    ' Destination Port',
    ' Flow Duration',
    ' Total Fwd Packets',
    ' Total Backward Packets',
    ' Total Length of Fwd Packets',
    ' Total Length of Bwd Packets',
    ' Fwd Packet Length Mean',
    ' Bwd Packet Length Mean',
    ' Flow Bytes/s',
    ' Flow Packets/s',
    ' Flow IAT Mean',
    ' Flow IAT Std',
    ' Fwd PSH Flags',
    ' Bwd PSH Flags',
    ' SYN Flag Count',
    ' RST Flag Count',
    ' ACK Flag Count',
    ' Packet Length Variance',
    ' Average Packet Size',
    ' Init_Win_bytes_forward',
    ' Active Mean',
    ' Idle Mean',
    ' Label',
  ];

  const rng = seededRandom(2026);
  const randNormal = (mean: number, std: number) => {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    return mean + z * std;
  };
  const clampPos = (v: number, min = 0) => Math.max(min, Number(v.toFixed(3)));

  const lines: string[] = [headers.join(',')];
  const classes = [
    { label: 'BENIGN', weight: 0.55 },
    { label: 'DDoS', weight: 0.18 },
    { label: 'PortScan', weight: 0.14 },
    { label: 'DoS Hulk', weight: 0.08 },
    { label: 'FTP-Patator', weight: 0.05 },
  ];

  for (let i = 0; i < rowCount; i++) {
    const r = rng();
    let acc = 0;
    let label = 'BENIGN';
    for (const c of classes) {
      acc += c.weight;
      if (r <= acc) {
        label = c.label;
        break;
      }
    }

    let dstPort = 443;
    let duration = clampPos(randNormal(180000, 95000), 100);
    let fwdPkts = Math.max(1, Math.round(randNormal(10, 4)));
    let bwdPkts = Math.max(0, Math.round(randNormal(8, 3)));
    let fwdBytes = clampPos(randNormal(1400, 600), 40);
    let bwdBytes = clampPos(randNormal(2600, 900), 0);
    let syn = rng() < 0.35 ? 1 : 0;
    let rst = rng() < 0.08 ? 1 : 0;
    let ack = 1;
    let psh = rng() < 0.4 ? 1 : 0;
    let initWin = Math.round(clampPos(randNormal(8192, 1200), 256));
    let activeMean = clampPos(randNormal(22000, 9000), 0);
    let idleMean = clampPos(randNormal(45000, 20000), 0);

    if (label === 'DDoS') {
      dstPort = 80;
      duration = clampPos(randNormal(1200000, 350000), 5000);
      fwdPkts = Math.max(3, Math.round(randNormal(4, 1.5)));
      bwdPkts = Math.max(0, Math.round(randNormal(1, 0.8)));
      fwdBytes = clampPos(randNormal(26, 8), 6);
      bwdBytes = clampPos(randNormal(12, 10), 0);
      syn = 1;
      rst = 0;
      ack = rng() < 0.2 ? 1 : 0;
      psh = 0;
      initWin = Math.round(clampPos(randNormal(256, 64), 0));
      activeMean = clampPos(randNormal(900, 400), 0);
      idleMean = clampPos(randNormal(650000, 180000), 0);
    } else if (label === 'PortScan') {
      dstPort = Math.round(1 + rng() * 9000);
      duration = clampPos(randNormal(65, 30), 1);
      fwdPkts = 1;
      bwdPkts = rng() < 0.7 ? 1 : 0;
      fwdBytes = clampPos(randNormal(44, 10), 0);
      bwdBytes = bwdPkts > 0 ? clampPos(randNormal(40, 8), 0) : 0;
      syn = 1;
      rst = 1;
      ack = 0;
      psh = 0;
      initWin = 1024;
      activeMean = 0;
      idleMean = 0;
    } else if (label === 'DoS Hulk') {
      dstPort = 80;
      duration = clampPos(randNormal(8500000, 1500000), 10000);
      fwdPkts = Math.max(4, Math.round(randNormal(14, 4)));
      bwdPkts = Math.max(1, Math.round(randNormal(6, 2)));
      fwdBytes = clampPos(randNormal(420, 90), 60);
      bwdBytes = clampPos(randNormal(11500, 2200), 200);
      syn = 1;
      psh = 1;
      initWin = 29200;
    } else if (label === 'FTP-Patator') {
      dstPort = 21;
      duration = clampPos(randNormal(420000, 120000), 1000);
      fwdPkts = Math.max(4, Math.round(randNormal(9, 2)));
      bwdPkts = Math.max(4, Math.round(randNormal(14, 3)));
      fwdBytes = clampPos(randNormal(120, 35), 20);
      bwdBytes = clampPos(randNormal(240, 60), 40);
      psh = 1;
      ack = 1;
      initWin = 29200;
    }

    const totalPkts = fwdPkts + bwdPkts;
    const totalBytes = fwdBytes + bwdBytes;
    const fwdMean = clampPos(fwdBytes / Math.max(1, fwdPkts), 0);
    const bwdMean = clampPos(bwdBytes / Math.max(1, Math.max(1, bwdPkts)), 0);
    // Inject occasional realistic CIC-IDS2017 Infinity / NaN cells (~1.5% of rows)
    const injectInf = i % 97 === 0;
    const injectNan = i % 131 === 0;
    const flowBytesPerSec = injectInf
      ? 'Infinity'
      : injectNan
        ? 'NaN'
        : clampPos((totalBytes / Math.max(1, duration)) * 1_000_000, 0);
    const flowPktsPerSec = injectInf
      ? 'Infinity'
      : clampPos((totalPkts / Math.max(1, duration)) * 1_000_000, 0);

    const iatMean = clampPos(duration / Math.max(1, totalPkts - 1), 0);
    const iatStd = clampPos(iatMean * (0.25 + rng() * 0.45), 0);
    const pktVar = clampPos(Math.pow((fwdMean - bwdMean) * 0.5, 2) + rng() * 1200, 0);
    const avgPktSize = clampPos(totalBytes / Math.max(1, totalPkts), 0);

    const row = [
      `192.168.10.${10 + (i % 40)}-172.16.0.1-${10000 + i}-${dstPort}-6`,
      `192.168.10.${10 + (i % 40)}`,
      dstPort,
      duration,
      fwdPkts,
      bwdPkts,
      fwdBytes,
      bwdBytes,
      fwdMean,
      bwdMean,
      flowBytesPerSec,
      flowPktsPerSec,
      iatMean,
      iatStd,
      psh,
      0, // Bwd PSH Flags (constant zero in CIC-IDS2017)
      syn,
      rst,
      ack,
      pktVar,
      avgPktSize,
      initWin,
      activeMean,
      idleMean,
      label,
    ];
    lines.push(row.join(','));
  }

  return lines.join('\n');
}
