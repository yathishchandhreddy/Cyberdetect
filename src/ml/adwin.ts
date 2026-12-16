import { randomUUID } from 'node:crypto';
import type { AdwinDriftEvent, AdwinStreamSnapshot } from '../types/ids.ts';

interface AdwinBucket {
  count: number;
  sum: number;
  varianceSum: number;
}

/**
 * ADWIN (Adaptive Windowing) concept drift detector based on Bifet & Gavaldà (2007).
 * Maintains an exponential histogram of buckets and checks whether any split
 * between sub-windows W0 (older) and W1 (newer) exceeds the Hoeffding/Bernoulli cut bound.
 */
export class AdwinDetector {
  public readonly streamName: string;
  public readonly delta: number;
  private readonly maxBucketsPerLevel = 5;

  private buckets: AdwinBucket[][] = [];
  private totalCount = 0;
  private totalSum = 0;
  private totalVariance = 0;
  private stepCount = 0;
  private driftCount = 0;
  private lastDriftAt: string | null = null;
  private recentValues: { step: number; value: number; mean: number; driftDetected: boolean }[] = [];
  private events: AdwinDriftEvent[] = [];

  constructor(streamName: string, delta = 0.002) {
    this.streamName = streamName;
    this.delta = delta;
  }

  public addObservation(value: number): { driftDetected: boolean; event?: AdwinDriftEvent } {
    const cleanVal = Number.isFinite(value) ? value : 0;
    this.stepCount += 1;

    // Insert as a level-0 bucket
    this.insertBucket(cleanVal);
    this.compressBuckets();

    const windowBefore = this.totalCount;
    const oldMean = this.totalCount > 0 ? this.totalSum / this.totalCount : 0;

    let driftDetected = false;
    let driftEvent: AdwinDriftEvent | undefined;

    if (this.totalCount >= 10) {
      const cutResult = this.detectCutAndShrink();
      if (cutResult.cut) {
        driftDetected = true;
        this.driftCount += 1;
        const ts = new Date().toISOString();
        this.lastDriftAt = ts;
        const newMean = this.totalCount > 0 ? this.totalSum / this.totalCount : 0;
        driftEvent = {
          id: randomUUID(),
          streamName: this.streamName,
          stepIndex: this.stepCount,
          timestamp: ts,
          previousMean: Number(cutResult.olderMean.toFixed(4)),
          newMean: Number(newMean.toFixed(4)),
          deltaMagnitude: Number(Math.abs(newMean - cutResult.olderMean).toFixed(4)),
          windowLengthBefore: windowBefore,
          windowLengthAfter: this.totalCount,
          confidenceDelta: this.delta,
        };
        this.events.push(driftEvent);
      }
    }

    const currentMean = this.totalCount > 0 ? this.totalSum / this.totalCount : oldMean;
    this.recentValues.push({
      step: this.stepCount,
      value: Number(cleanVal.toFixed(4)),
      mean: Number(currentMean.toFixed(4)),
      driftDetected,
    });
    if (this.recentValues.length > 160) {
      this.recentValues.shift();
    }

    return { driftDetected, event: driftEvent };
  }

  private insertBucket(value: number): void {
    if (this.buckets.length === 0) {
      this.buckets.push([]);
    }
    const bucket: AdwinBucket = { count: 1, sum: value, varianceSum: 0 };
    // Newest elements sit at the front of level 0
    this.buckets[0].unshift(bucket);

    if (this.totalCount > 0) {
      const oldMean = this.totalSum / this.totalCount;
      const diff = value - oldMean;
      this.totalVariance += (this.totalCount / (this.totalCount + 1)) * diff * diff;
    }
    this.totalCount += 1;
    this.totalSum += value;
  }

  private compressBuckets(): void {
    for (let level = 0; level < this.buckets.length; level++) {
      const row = this.buckets[level];
      while (row.length > this.maxBucketsPerLevel) {
        // Merge the two oldest buckets (at the tail of this level)
        const older = row.pop()!;
        const newer = row.pop()!;
        const mergedCount = older.count + newer.count;
        const mergedSum = older.sum + newer.sum;
        const meanOlder = older.sum / older.count;
        const meanNewer = newer.sum / newer.count;
        const meanDiff = meanOlder - meanNewer;
        const mergedVariance =
          older.varianceSum +
          newer.varianceSum +
          ((older.count * newer.count) / mergedCount) * meanDiff * meanDiff;

        if (level + 1 >= this.buckets.length) {
          this.buckets.push([]);
        }
        this.buckets[level + 1].unshift({
          count: mergedCount,
          sum: mergedSum,
          varianceSum: mergedVariance,
        });
      }
    }
  }

  private detectCutAndShrink(): { cut: boolean; olderMean: number } {
    // Flatten oldest -> newest buckets (tail of highest level down to head of level 0)
    const ordered: { level: number; idx: number; bucket: AdwinBucket }[] = [];
    for (let level = this.buckets.length - 1; level >= 0; level--) {
      const row = this.buckets[level];
      for (let idx = row.length - 1; idx >= 0; idx--) {
        ordered.push({ level, idx, bucket: row[idx] });
      }
    }

    let n0 = 0;
    let sum0 = 0;
    const totalN = this.totalCount;
    const variance = Math.max(1e-9, this.totalVariance / Math.max(1, totalN));

    // Check cut points separating oldest sub-window W0 from newest W1
    for (let i = 0; i < ordered.length - 1; i++) {
      const b = ordered[i].bucket;
      n0 += b.count;
      sum0 += b.sum;

      const n1 = totalN - n0;
      if (n0 < 5 || n1 < 5) continue;

      const sum1 = this.totalSum - sum0;
      const mean0 = sum0 / n0;
      const mean1 = sum1 / n1;

      const m = 1 / (1 / n0 + 1 / n1);
      const deltaPrime = this.delta / Math.log(Math.max(2, totalN));
      const lnTerm = Math.log(2 / Math.max(1e-12, deltaPrime));
      const bernsteinCut =
        Math.sqrt((2 / m) * variance * lnTerm) + (2 / (3 * m)) * lnTerm;

      // For bounded [0,1] streams (error rate, isolation anomaly scores), Hoeffding bound is tighter on small windows
      const isUnitBounded =
        this.recentValues.length === 0 ||
        this.recentValues.every((r) => r.value >= 0 && r.value <= 1);
      const hoeffdingCut = isUnitBounded
        ? Math.sqrt((1 / (2 * m)) * Math.log(4 / Math.max(1e-12, deltaPrime)))
        : Infinity;

      const epsilonCut = Math.min(bernsteinCut, hoeffdingCut);

      if (Math.abs(mean0 - mean1) >= epsilonCut) {
        // Drop oldest buckets up to and including index i
        this.dropOldestBuckets(ordered.slice(0, i + 1));
        return { cut: true, olderMean: mean0 };
      }
    }

    return { cut: false, olderMean: 0 };
  }

  private dropOldestBuckets(toDrop: { level: number; idx: number; bucket: AdwinBucket }[]): void {
    // Group indices by level and remove from highest index to lowest
    const dropMap = new Map<number, number[]>();
    for (const item of toDrop) {
      const arr = dropMap.get(item.level) ?? [];
      arr.push(item.idx);
      dropMap.set(item.level, arr);
    }

    for (const [level, indices] of dropMap.entries()) {
      indices.sort((a, b) => b - a);
      for (const idx of indices) {
        this.buckets[level].splice(idx, 1);
      }
    }

    // Recompute exact totals from remaining buckets
    let count = 0;
    let sum = 0;
    let varSum = 0;
    const remaining: AdwinBucket[] = [];
    for (const row of this.buckets) {
      for (const b of row) {
        remaining.push(b);
        count += b.count;
        sum += b.sum;
      }
    }
    const overallMean = count > 0 ? sum / count : 0;
    for (const b of remaining) {
      const bMean = b.sum / b.count;
      const diff = bMean - overallMean;
      varSum += b.varianceSum + b.count * diff * diff;
    }

    this.totalCount = count;
    this.totalSum = sum;
    this.totalVariance = Math.max(0, varSum);
  }

  public getSnapshot(): AdwinStreamSnapshot {
    const n = Math.max(1, this.totalCount);
    return {
      streamName: this.streamName,
      totalObservations: this.stepCount,
      currentWindowSize: this.totalCount,
      currentMean: this.totalCount > 0 ? Number((this.totalSum / this.totalCount).toFixed(4)) : 0,
      currentVariance: Number((this.totalVariance / n).toFixed(5)),
      driftCount: this.driftCount,
      lastDriftAt: this.lastDriftAt,
      recentValues: [...this.recentValues],
    };
  }

  public getEvents(): AdwinDriftEvent[] {
    return [...this.events];
  }

  public serialize() {
    return {
      streamName: this.streamName,
      delta: this.delta,
      buckets: this.buckets,
      totalCount: this.totalCount,
      totalSum: this.totalSum,
      totalVariance: this.totalVariance,
      stepCount: this.stepCount,
      driftCount: this.driftCount,
      lastDriftAt: this.lastDriftAt,
      recentValues: this.recentValues,
      events: this.events,
    };
  }

  public static deserialize(data: ReturnType<AdwinDetector['serialize']>): AdwinDetector {
    const det = new AdwinDetector(data.streamName, data.delta);
    det.buckets = data.buckets ?? [];
    det.totalCount = data.totalCount ?? 0;
    det.totalSum = data.totalSum ?? 0;
    det.totalVariance = data.totalVariance ?? 0;
    det.stepCount = data.stepCount ?? 0;
    det.driftCount = data.driftCount ?? 0;
    det.lastDriftAt = data.lastDriftAt ?? null;
    det.recentValues = data.recentValues ?? [];
    det.events = data.events ?? [];
    return det;
  }
}
