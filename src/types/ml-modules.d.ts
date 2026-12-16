declare module 'ml-cart' {
  export interface DecisionTreeOptions {
    gainFunction?: 'gini';
    splitFunction?: 'mean';
    minNumSamples?: number;
    maxDepth?: number;
    gainThreshold?: number;
  }

  export class DecisionTreeClassifier {
    constructor(options?: DecisionTreeOptions);
    train(trainingSet: number[][], trainingLabels: number[]): void;
    predict(toPredict: number[][]): number[];
    toJSON(): { root: Record<string, unknown>; [key: string]: unknown };
    static load(model: Record<string, unknown>): DecisionTreeClassifier;
  }
}

declare module 'ml-xgboost' {
  export interface XgboostOptions {
    booster?: string;
    objective?: string;
    num_class?: number;
    max_depth?: number;
    eta?: number;
    min_child_weight?: number;
    subsample?: number;
    colsample_bytree?: number;
    silent?: number;
    iterations?: number;
  }

  export class XGBoost {
    constructor(options?: XgboostOptions);
    train(X: number[][], y: number[]): void;
    predict(X: number[][]): number[] | number[][];
    free(): void;
    static load(model: unknown): XGBoost;
  }

  const mlXgboost: Promise<typeof XGBoost>;
  export default mlXgboost;
}
