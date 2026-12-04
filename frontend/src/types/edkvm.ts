/**
 * Pure Data Transfer Objects matching the ED-KVM Rust Gateway HTTP JSON contracts.
 * Zero algorithm or domain computation logic lives in the frontend SPA.
 */

export type EdgeType =
  | 'numeric_bound'
  | 'negation'
  | 'causal_precond'
  | 'entity_coref';

export type DomainShardId =
  | 'subscription'
  | 'finance'
  | 'devops'
  | 'policy'
  | 'general';

export type RouteTier = 'LOCAL_DIRECT' | 'SURGICAL_PATCH' | 'FULL_ORACLE';

export type OracleProvider = 'mock' | 'openai' | 'gemini' | 'anthropic';

export type DecoderMode = 'skeleton' | 'local_slm';

export type NumericComparator = '<=' | '>=' | '<' | '>' | '==' | '!=';

export interface Clause {
  role: string;
  value: string;
  polarity: 0 | 1;
  weight: number;
  numericValue?: number;
  comparator?: NumericComparator;
}

export interface EdgeObstructionDetail {
  edgeId: string;
  u: number;
  v: number;
  edgeType: EdgeType;
  label: string;
  energy: number;
  isGap: boolean;
}

export interface DiffusionStepLog {
  step: number;
  totalEnergy: number;
}

export interface CRCStatus {
  alpha: number;
  targetIntelligence: number;
  lambdaT: number;
  lambdaMax: number;
  lambdaSurg: number;
  surgRatio: number;
  stepSize: number;
  calibCount: number;
  minCalibN: number;
  coldStartLocked: boolean;
  empiricalRiskAtLambda: number;
  conformalUpperBound: number;
}

export interface NodeTraceSummary {
  id: number;
  label: string;
  surprise: number;
  holoSim: number;
  conclusionCode: string;
  isGapNode: boolean;
}

export interface QueryTrace {
  traceId: string;
  timestamp: number;
  queryText: string;
  domain: DomainShardId;
  route: RouteTier;
  latencyMs: number;
  riskScore: number;
  surprisePre: number;
  sheafEnergyBefore: number;
  sheafEnergyAfter: number;
  lambdaAtDecision: number;
  lambdaSurgAtDecision: number;
  coldStartLocked: boolean;
  tokensPromptEst: number;
  tokensOracleUsed: number;
  tokensSavedEst: number;
  clauses: Clause[];
  phasePreview: number[];
  nodes: NodeTraceSummary[];
  edgeObstructions: EdgeObstructionDetail[];
  diffusionCurve: DiffusionStepLog[];
  patchQuery?: string | null;
  patchResponse?: string | null;
  dualTrackSlots: Record<string, string | number | boolean | null>;
  reasoningSteps: string[];
  responseText: string;
  shadowAudited: boolean;
  auditDivergence?: number | null;
  equivalentIntel?: number | null;
}

export interface DomainShardStats {
  domain: DomainShardId;
  updateCount: number;
  avgSurprise: number;
  lastForgetAlpha: number;
  lastGradNorm: number;
  skeletonCount: number;
}

export interface EDKVMMetrics {
  totalQueries: number;
  pathACount: number;
  pathBCount: number;
  pathCCount: number;
  localDirectHitRate: number;
  surgicalPatchRate: number;
  fullOracleRate: number;
  totalPromptTokensEst: number;
  totalOracleTokensUsed: number;
  tokenSavingsRatio: number;
  rollingMeasuredIntelligence: number;
  shadowAuditCount: number;
  avgLatencyMs: number;
  crc: CRCStatus;
  shards: DomainShardStats[];
  persistencePath: string;
  lastCheckpointAt: number | null;
  oracleProvider: OracleProvider;
  decoderMode: DecoderMode;
}

export interface EDKVMConfig {
  fhrrDim: number;
  stalkDim: number;
  edgeDim: number;
  hiddenDim: number;
  alpha: number;
  lambdaMax: number;
  surgRatio: number;
  crcStepSize: number;
  w1: number;
  w2: number;
  edgeThresh: number;
  auditProb: number;
  oracleProvider: OracleProvider;
  openaiBaseUrl: string;
  openaiModel: string;
  decoderMode: DecoderMode;
  localDecoderBaseUrl: string;
  localDecoderModel: string;
  dataDir: string;
}

export type BenchmarkCategory =
  | 'synonym_paraphrase'
  | 'negation_flip'
  | 'numeric_boundary'
  | 'multi_constraint';

export interface BenchmarkCaseResult {
  id: string;
  index: number;
  category: BenchmarkCategory;
  domain: DomainShardId;
  query: string;
  oracleAnswer: string;
  cosineCacheHit: boolean;
  cosineCacheSim: number;
  cosineDivergence: number;
  cosineIntel: number;
  edkvmRoute: RouteTier;
  edkvmRisk: number;
  edkvmLambda: number;
  edkvmDivergence: number;
  edkvmIntel: number;
  edkvmTokensSaved: number;
}

export interface CategorySummary {
  category: BenchmarkCategory;
  label: string;
  count: number;
  cosineHitRate: number;
  cosineAvgIntel: number;
  cosineCollapseRate: number;
  edkvmLocalRate: number;
  edkvmSurgicalRate: number;
  edkvmOracleRate: number;
  edkvmAvgIntel: number;
  edkvmCollapseRate: number;
}

export interface TrajectoryPoint {
  step: number;
  cosineRollingIntel: number;
  edkvmRollingIntel: number;
  edkvmCumulativeHitRate: number;
  lambdaT: number;
  riskScore: number;
  route: RouteTier;
}

export interface BenchmarkReport {
  runId: string;
  timestamp: number;
  totalCases: number;
  durationMs: number;
  overall: {
    cosineHitRate: number;
    cosineAvgIntel: number;
    cosineCollapseRate: number;
    edkvmHitOrSurgicalRate: number;
    edkvmLocalDirectRate: number;
    edkvmSurgicalRate: number;
    edkvmOracleRate: number;
    edkvmAvgIntel: number;
    edkvmPostWarmupLocalRate: number;
    edkvmPostWarmupIntel: number;
    edkvmTokenSavingsRatio: number;
    redLinePassed: boolean;
  };
  byCategory: CategorySummary[];
  trajectory: TrajectoryPoint[];
  cases: BenchmarkCaseResult[];
}

export type PrecisionCaseGroup =
  | 'original'
  | 'semantic_equivalent'
  | 'hard_negative'
  | 'production_stress';

export type ConfusionOutcome = 'TP' | 'FP' | 'TN' | 'FN';

export interface ConfusionMetrics {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  precision: number;
  recall: number;
  f1: number;
  falsePositiveRate: number;
  accuracy: number;
}

export interface PrecisionCaseDetail {
  index: number;
  group: PrecisionCaseGroup;
  stressType?: string;
  question: string;
  expectedHit: boolean;
  cosineSim: number;
  cosineHit: boolean;
  cosineOutcome: ConfusionOutcome;
  edkvmRoute: RouteTier;
  edkvmHit: boolean;
  edkvmMatchedExpectedTopic: boolean;
  edkvmOutcome: ConfusionOutcome;
  edkvmHoloSim: number;
  edkvmResponse: string;
}

export interface PrecisionBenchmarkReport {
  seedCount: number;
  coreTotal: number;
  stressTotal: number;
  durationMs: number;
  cosineLowThresh: {
    threshold: number;
    core: ConfusionMetrics;
    stressFalsePositives: number;
    byGroup: Record<string, { total: number; hitCount: number; correctRate: number }>;
  };
  cosineHighThresh: {
    threshold: number;
    core: ConfusionMetrics;
    stressFalsePositives: number;
  };
  edkvm: {
    core: ConfusionMetrics;
    stressFalsePositives: number;
    stressDefenseRate: number;
    tokenSavingsRatio: number;
    avgLatencyMs: number;
    byGroup: Record<string, { total: number; hitCount: number; correctRate: number }>;
  };
  cases: PrecisionCaseDetail[];
  stressCases: PrecisionCaseDetail[];
}

export interface QAEvalItemResult {
  index: number;
  question: string;
  expectedQaIndex: number | null;
  expectedQuestion: string | null;
  cosineHit: boolean;
  cosineSim: number;
  cosineMatchedCorrect: boolean | null;
  cosineTokensSaved: number;
  edkvmRoute: RouteTier;
  edkvmHoloSim: number;
  edkvmSurprise: number;
  edkvmRisk: number;
  edkvmLambda: number;
  edkvmMatchedCorrect: boolean;
  edkvmIntel: number;
  edkvmTokensSaved: number;
  edkvmLatencyMs: number;
  edkvmResponse: string;
}

export interface QAEvalReport {
  seedCount: number;
  queryCount: number;
  preWarmedCrc: boolean;
  durationMs: number;
  cosine: {
    hitCount: number;
    hitRate: number;
    wrongHitCount: number;
    tokenSavingsRatio: number;
    avgSim: number;
  };
  edkvm: {
    localDirectCount: number;
    surgicalCount: number;
    oracleFallbackCount: number;
    hitRate: number;
    correctHitCount: number;
    accuracy: number;
    avgIntel: number;
    tokenSavingsRatio: number;
    avgHoloSim: number;
    avgLatencyMs: number;
    lambdaT: number;
    coldStartLocked: boolean;
  };
  items: QAEvalItemResult[];
}

export interface AnalogyDiagnostics {
  clausesA: Clause[];
  clausesB: Clause[];
  fhrrTorusSimilarity: number;
  naiveCharCosineSimilarity: number;
  negationOperatorSelfOrthogonality: number;
  analogicalTransferAccuracy: number;
}

export type PersistAction = 'save' | 'load' | 'reset';

export interface PersistResponse {
  ok: boolean;
  action: PersistAction;
  savedPath?: string;
  savedAt?: number;
  metrics: EDKVMMetrics;
}

export interface QaEvalPresetResponse {
  qaList: Array<{ 问题: string; 模型回答: string }>;
  questionList: Array<{ 问题: string; expectedQaIndex?: number }>;
}

export interface ProxyCompletionResult {
  status: number;
  routeHeader: string | null;
  riskHeader: string | null;
  lambdaHeader: string | null;
  tokensSavedHeader: string | null;
  body: unknown;
}
