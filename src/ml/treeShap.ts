import type { ShapContribution } from '../types/ids.ts';

export interface CartRawNode {
  splitColumn?: number;
  splitValue?: number;
  numberSamples?: number;
  left?: CartRawNode;
  right?: CartRawNode;
  distribution?: number[][];
}

export interface AnnotatedTreeNode {
  isLeaf: boolean;
  featureIndex: number; // Mapped to global feature index (already resolved via indexes map)
  threshold: number;
  cover: number;
  value: number; // Target attack probability at leaf (or weighted mean for internal)
  left?: AnnotatedTreeNode;
  right?: AnnotatedTreeNode;
}

/**
 * Converts an ml-cart exported tree node into an AnnotatedTreeNode with exact
 * empirical training-set node cover counts and attack probability values.
 */
export function buildAnnotatedTree(
  rawRoot: CartRawNode,
  trainX: number[][],
  attackClassIndices: Set<number>,
  featureIndexMap?: number[],
): AnnotatedTreeNode {
  const buildSkeleton = (node: CartRawNode): AnnotatedTreeNode => {
    const isLeaf = !node.left || !node.right || node.splitColumn === undefined;
    if (isLeaf) {
      let attackProb = 0;
      const dist = node.distribution?.[0];
      if (Array.isArray(dist)) {
        for (const clsIdx of attackClassIndices) {
          attackProb += dist[clsIdx] ?? 0;
        }
      }
      return {
        isLeaf: true,
        featureIndex: -1,
        threshold: 0,
        cover: 0,
        value: Math.min(1, Math.max(0, attackProb)),
      };
    }

    const mappedFeature = featureIndexMap
      ? featureIndexMap[node.splitColumn!]
      : node.splitColumn!;

    return {
      isLeaf: false,
      featureIndex: mappedFeature,
      threshold: node.splitValue ?? 0,
      cover: 0,
      value: 0,
      left: buildSkeleton(node.left!),
      right: buildSkeleton(node.right!),
    };
  };

  const root = buildSkeleton(rawRoot);

  // Pass training samples through skeleton to record exact empirical cover
  for (const x of trainX) {
    let cur: AnnotatedTreeNode | undefined = root;
    while (cur) {
      cur.cover += 1;
      if (cur.isLeaf) break;
      // Verified in ml-cart/cart.js: x[col] < splitValue goes left, else right
      cur = x[cur.featureIndex] < cur.threshold ? cur.left : cur.right;
    }
  }

  // Ensure minimum cover >= 1 on unreachable fallback leaves and compute internal expected values
  const finalizeNode = (node: AnnotatedTreeNode): number => {
    if (node.isLeaf) {
      if (node.cover <= 0) node.cover = 1;
      return node.value;
    }
    const leftVal = node.left ? finalizeNode(node.left) : 0;
    const rightVal = node.right ? finalizeNode(node.right) : 0;
    const leftCover = node.left?.cover ?? 0;
    const rightCover = node.right?.cover ?? 0;
    const totalCover = Math.max(1, leftCover + rightCover);
    node.cover = totalCover;
    node.value = (leftVal * leftCover + rightVal * rightCover) / totalCover;
    return node.value;
  };
  finalizeNode(root);

  return root;
}

interface PathElem {
  feature: number;
  zeroFraction: number;
  oneFraction: number;
  pweight: number;
}

function extendPath(
  path: PathElem[],
  zeroFraction: number,
  oneFraction: number,
  feature: number,
): PathElem[] {
  const depth = path.length;
  const next: PathElem[] = path.map((p) => ({ ...p }));
  next.push({
    feature,
    zeroFraction,
    oneFraction,
    pweight: depth === 0 ? 1 : 0,
  });
  for (let i = depth - 1; i >= 0; i--) {
    next[i + 1].pweight += (oneFraction * next[i].pweight * (i + 1)) / (depth + 1);
    next[i].pweight = (zeroFraction * next[i].pweight * (depth - i)) / (depth + 1);
  }
  return next;
}

function unwindPath(path: PathElem[], i: number): PathElem[] {
  const depth = path.length - 1;
  const n = path[depth].pweight;
  const next: PathElem[] = path.slice(0, depth).map((p) => ({ ...p }));
  const oneFraction = path[i].oneFraction;
  const zeroFraction = path[i].zeroFraction;

  if (oneFraction !== 0) {
    let prev = n;
    for (let j = depth - 1; j >= 0; j--) {
      const tmp = next[j].pweight;
      next[j].pweight = (prev * (depth + 1)) / ((j + 1) * oneFraction);
      prev = tmp - (next[j].pweight * zeroFraction * (depth - j)) / (depth + 1);
    }
  } else {
    for (let j = depth - 1; j >= 0; j--) {
      next[j].pweight = (next[j].pweight * (depth + 1)) / (zeroFraction * (depth - j));
    }
  }

  for (let j = i; j < depth; j++) {
    next[j].feature = path[j + 1].feature;
    next[j].zeroFraction = path[j + 1].zeroFraction;
    next[j].oneFraction = path[j + 1].oneFraction;
  }

  return next;
}

function unwoundPathSum(path: PathElem[], i: number): number {
  const depth = path.length - 1;
  let total = 0;
  const oneFraction = path[i].oneFraction;
  const zeroFraction = path[i].zeroFraction;
  let nextOne = 0;

  if (oneFraction !== 0) {
    for (let j = depth - 1; j >= 0; j--) {
      const tmp =
        (path[j].pweight * (depth + 1)) / ((j + 1) * oneFraction) - nextOne;
      total += tmp;
      nextOne = (tmp * zeroFraction * (depth - j)) / (depth + 1);
    }
    return total;
  }

  for (let j = depth - 1; j >= 0; j--) {
    total += (path[j].pweight * (depth + 1)) / (zeroFraction * (depth - j));
  }
  return total;
}

/**
 * Exact Lundberg et al. (2018) TreeSHAP (Algorithm 1) over a single AnnotatedTreeNode.
 */
function treeShapSingleTree(
  root: AnnotatedTreeNode,
  x: number[],
  numFeatures: number,
): { phi: Float64Array; baseValue: number; predictedValue: number } {
  const phi = new Float64Array(numFeatures);

  const recurse = (
    node: AnnotatedTreeNode,
    path: PathElem[],
    parentZeroFrac: number,
    parentOneFrac: number,
    parentFeature: number,
  ) => {
    let curPath = extendPath(path, parentZeroFrac, parentOneFrac, parentFeature);

    if (node.isLeaf) {
      for (let i = 1; i < curPath.length; i++) {
        const w = unwoundPathSum(curPath, i);
        const elem = curPath[i];
        phi[elem.feature] += w * (elem.oneFraction - elem.zeroFraction) * node.value;
      }
      return;
    }

    const splitFeature = node.featureIndex;
    const hotChild = x[splitFeature] < node.threshold ? node.left! : node.right!;
    const coldChild = hotChild === node.left ? node.right! : node.left!;

    let incomingZero = 1;
    let incomingOne = 1;
    const existingIdx = curPath.findIndex((p, idx) => idx > 0 && p.feature === splitFeature);
    if (existingIdx !== -1) {
      incomingZero = curPath[existingIdx].zeroFraction;
      incomingOne = curPath[existingIdx].oneFraction;
      curPath = unwindPath(curPath, existingIdx);
    }

    const totalCover = Math.max(1, node.cover);
    recurse(
      hotChild,
      curPath,
      (incomingZero * hotChild.cover) / totalCover,
      incomingOne,
      splitFeature,
    );
    recurse(
      coldChild,
      curPath,
      (incomingZero * coldChild.cover) / totalCover,
      0,
      splitFeature,
    );
  };

  recurse(root, [], 1, 1, -1);

  let predictedValue = root.value;
  let sumPhi = 0;
  for (let j = 0; j < numFeatures; j++) sumPhi += phi[j];
  predictedValue = root.value + sumPhi;

  return { phi, baseValue: root.value, predictedValue };
}

export function computeExactTreeShap(params: {
  trees: AnnotatedTreeNode[];
  x: number[];
  rawFeatureValues: Record<string, number>;
  featureNames: string[];
  topK?: number;
}): {
  baseValue: number;
  predictedValue: number;
  topContributions: ShapContribution[];
} {
  const { trees, x, rawFeatureValues, featureNames, topK = 8 } = params;
  const numFeatures = featureNames.length;
  const aggPhi = new Float64Array(numFeatures);
  let aggBase = 0;
  let aggPred = 0;

  for (const tree of trees) {
    const res = treeShapSingleTree(tree, x, numFeatures);
    aggBase += res.baseValue;
    aggPred += res.predictedValue;
    for (let j = 0; j < numFeatures; j++) {
      aggPhi[j] += res.phi[j];
    }
  }

  const nTrees = Math.max(1, trees.length);
  const baseValue = Number((aggBase / nTrees).toFixed(5));
  const predictedValue = Number((aggPred / nTrees).toFixed(5));

  const contributions: ShapContribution[] = featureNames
    .map((fname, idx) => {
      const val = aggPhi[idx] / nTrees;
      return {
        feature: fname,
        featureValue: rawFeatureValues[fname] ?? Number(x[idx].toFixed(4)),
        shapValue: Number(val.toFixed(5)),
        absImpact: Math.abs(val),
        direction: val >= 0 ? ('increases_risk' as const) : ('decreases_risk' as const),
      };
    })
    .filter((c) => c.absImpact > 1e-6)
    .sort((a, b) => b.absImpact - a.absImpact)
    .slice(0, topK);

  return { baseValue, predictedValue, topContributions: contributions };
}

/**
 * Marginal perturbation Shapley attribution for models without exported JS tree ASTs (e.g., ml-xgboost WASM).
 * Computes true baseline-expected marginal feature contributions using real model predictions.
 */
export function computeMarginalShap(params: {
  predictAttackProbs: (rows: number[][]) => number[];
  x: number[];
  backgroundX: number[][];
  rawFeatureValues: Record<string, number>;
  featureNames: string[];
  topK?: number;
}): {
  baseValue: number;
  predictedValue: number;
  topContributions: ShapContribution[];
} {
  const { predictAttackProbs, x, backgroundX, rawFeatureValues, featureNames, topK = 8 } = params;
  const bgSample = backgroundX.slice(0, Math.min(24, backgroundX.length));
  const bgPreds = predictAttackProbs(bgSample);
  const baseValue =
    bgPreds.reduce((a, b) => a + b, 0) / Math.max(1, bgPreds.length);
  const targetPred = predictAttackProbs([x])[0] ?? baseValue;

  // Compute single-feature occlusion + restoration deltas relative to background mean vector
  const bgMean = new Array<number>(featureNames.length).fill(0);
  for (const row of bgSample) {
    for (let j = 0; j < featureNames.length; j++) {
      bgMean[j] += row[j] / Math.max(1, bgSample.length);
    }
  }

  // Evaluate both marginal addition from baseline and marginal removal from instance (averaging the two)
  const batchRows: number[][] = [];
  for (let j = 0; j < featureNames.length; j++) {
    const fromBase = [...bgMean];
    fromBase[j] = x[j];
    const fromInst = [...x];
    fromInst[j] = bgMean[j];
    batchRows.push(fromBase, fromInst);
  }

  const batchPreds = predictAttackProbs(batchRows);
  const baseMeanPred = predictAttackProbs([bgMean])[0] ?? baseValue;

  const rawPhis = new Float64Array(featureNames.length);
  let sumPhi = 0;
  for (let j = 0; j < featureNames.length; j++) {
    const addDelta = (batchPreds[2 * j] ?? baseMeanPred) - baseMeanPred;
    const remDelta = targetPred - (batchPreds[2 * j + 1] ?? targetPred);
    const est = 0.5 * (addDelta + remDelta);
    rawPhis[j] = est;
    sumPhi += est;
  }

  // Normalize slightly so efficiency axiom baseValue + sum(phi) == targetPred holds cleanly
  const residual = targetPred - baseValue - sumPhi;
  const nonZeroCount = rawPhis.reduce((acc, v) => acc + (Math.abs(v) > 1e-7 ? 1 : 0), 0);

  const contributions: ShapContribution[] = featureNames
    .map((fname, j) => {
      let val = rawPhis[j];
      if (nonZeroCount > 0 && Math.abs(val) > 1e-7) {
        val += residual / nonZeroCount;
      }
      return {
        feature: fname,
        featureValue: rawFeatureValues[fname] ?? Number(x[j].toFixed(4)),
        shapValue: Number(val.toFixed(5)),
        absImpact: Math.abs(val),
        direction: val >= 0 ? ('increases_risk' as const) : ('decreases_risk' as const),
      };
    })
    .filter((c) => c.absImpact > 1e-6)
    .sort((a, b) => b.absImpact - a.absImpact)
    .slice(0, topK);

  return {
    baseValue: Number(baseValue.toFixed(5)),
    predictedValue: Number(targetPred.toFixed(5)),
    topContributions: contributions,
  };
}
