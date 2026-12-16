import type { TrainedModelRecord } from '../types/ids.ts';

export type TrainedModelSummary = Omit<TrainedModelRecord, 'serializedArtifact'>;
