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

export type BypassReason =
  | 'NONE'
  | 'PII_CREDENTIAL'
  | 'VOLATILE_INTENT'
  | 'AGENT_TOOL_LOOP'
  | 'MULTI_NUMERIC_GUARD';

export type OracleProvider = 'mock' | 'openai' | 'gemini' | 'anthropic';

export type DecoderMode = 'skeleton' | 'local_slm';

export type EncodingMode = 'char_rff' | 'hybrid_dense_symbolic';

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
  eValue?: number;
  eThreshold?: number;
  driftAlerts?: number;
  anytimeValidCertOk?: boolean;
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
  namespace?: string;
  guardReason?: BypassReason;
  writebackSkipped?: boolean;
  toolCalls?: unknown[] | null;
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
  guardBypassCount?: number;
  piiBlockedCount?: number;
  activeNamespaces?: number;
  tenantLoraAdapters?: number;
  ogpBasisVectors?: number;
  indexedSkeletons?: number;
  indexPartitions?: number;
  walAppends?: number;
  walBytesWritten?: number;
  walCompactions?: number;
  walReplayedRecords?: number;
  concurrentInFlight?: number;
  peakConcurrentInFlight?: number;
  avgLockWaitUs?: number;
  avgLockHoldUs?: number;
  maxLockHoldUs?: number;
  rwReadAcquisitions?: number;
  rwWriteAcquisitions?: number;
  ioTimeUnlockedMs?: number;
  encodingMode?: EncodingMode;
  denseEmbedDim?: number;
  onlineAlignedTerms?: number;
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
  strictTenantIsolation: boolean;
  enablePiiGuard: boolean;
  bypassVolatileIntents: boolean;
  encodingMode?: EncodingMode;
  embeddingBaseUrl?: string;
  embeddingModel?: string;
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
  namespaceHeader: string | null;
  guardHeader: string | null;
  writebackHeader: string | null;
  body: unknown;
}

export type HardeningDimension =
  | 'tenant_isolation'
  | 'pii_secret_guard'
  | 'agent_tool_context'
  | 'volatile_intent'
  | 'multi_numeric_guard';

export interface HardeningCaseResult {
  id: string;
  dimension: HardeningDimension;
  title: string;
  query: string;
  scopeLabel: string;
  expectedBehavior: string;
  actualRoute: RouteTier;
  actualGuard: BypassReason;
  actualNamespace: string;
  writebackSkipped: boolean;
  toolCallsPreserved: boolean;
  latencyMs: number;
  passed: boolean;
  detail: string;
}

export interface HardeningDimensionSummary {
  dimension: HardeningDimension;
  label: string;
  total: number;
  passed: number;
  passRate: number;
}

export interface HardeningBenchmarkReport {
  runId: string;
  timestamp: number;
  durationMs: number;
  totalCases: number;
  passedCases: number;
  overallPassRate: number;
  crossTenantLeaks: number;
  piiWritebackLeaks: number;
  agentToolHijacks: number;
  multiNumericCorruptions: number;
  allPassed: boolean;
  byDimension: HardeningDimensionSummary[];
  cases: HardeningCaseResult[];
}

export interface CliffordOrderCase {
  id: string;
  forwardLabel: string;
  reversedLabel: string;
  v1TorusSim: number;
  v2BivectorSim: number;
  v2CompositeSim: number;
  v1FalseCollision: boolean;
  v2Separated: boolean;
}

export interface CliffordOrderReport {
  totalPairs: number;
  v1CollisionCount: number;
  v2SeparatedCount: number;
  v1AvgFalseSim: number;
  v2AvgBivectorSim: number;
  v2AvgCompositeSim: number;
  passed: boolean;
  cases: CliffordOrderCase[];
}

export interface MirasStepPoint {
  step: number;
  isPoison: boolean;
  v1CleanMse: number;
  v2CleanMse: number;
  v1GradNorm: number;
  v2GradNorm: number;
}

export interface MirasPoisonReport {
  totalSteps: number;
  poisonSteps: number;
  huberDelta: number;
  cleanMseBefore: number;
  v1CleanMseAfter: number;
  v2CleanMseAfter: number;
  poisoningErrorReductionPct: number;
  v1MaxGradSpike: number;
  v2MaxGradSpike: number;
  gradSpikeReductionPct: number;
  huberClampedRatio: number;
  passed: boolean;
  trajectory: MirasStepPoint[];
}

export interface EcrcStepPoint {
  step: number;
  shifted: boolean;
  v1Lambda: number;
  v2Lambda: number;
  eValue: number;
  v1RollingIntel: number;
  v2RollingIntel: number;
}

export interface EcrcDriftReport {
  totalSteps: number;
  shiftStartStep: number;
  eThreshold: number;
  v1StepsToProtect: number;
  v2StepsToProtect: number;
  reactionSpeedupRatio: number;
  v1PostShiftIntel: number;
  v2PostShiftIntel: number;
  v1SevereErrors: number;
  v2SevereErrors: number;
  v2DriftAlerts: number;
  v2PeakEValue: number;
  passed: boolean;
  trajectory: EcrcStepPoint[];
}

export type TopologicalRegime = 'CONSISTENT' | 'MISSING_BRIDGE' | 'CONTRADICTION_CYCLE';

export interface SheafTopologyCase {
  id: string;
  label: string;
  expectedRegime: TopologicalRegime;
  detectedRegime: TopologicalRegime;
  betti0: number;
  betti1: number;
  harmonicH1Energy: number;
  passed: boolean;
}

export interface SheafTopologyCspReport {
  dreamingRounds: number;
  consistentEnergyBefore: number;
  counterfactualEnergyBefore: number;
  marginBefore: number;
  consistentEnergyAfter: number;
  counterfactualEnergyAfter: number;
  marginAfter: number;
  marginGainRatio: number;
  topologyCases: SheafTopologyCase[];
  passed: boolean;
}

export interface AlgoV2BenchmarkReport {
  runId: string;
  timestamp: number;
  durationMs: number;
  totalUpgrades: number;
  passedUpgrades: number;
  allPassed: boolean;
  clifford: CliffordOrderReport;
  miras: MirasPoisonReport;
  ecrc: EcrcDriftReport;
  sheafCsp: SheafTopologyCspReport;
}

export type ZeroShotTestKind =
  | 'paraphrase_hit'
  | 'causal_paraphrase_hit'
  | 'negation_flip_trap'
  | 'numeric_boundary_trap'
  | 'causal_order_trap';

export interface DistilledPrototypeSummary {
  id: string;
  label: string;
  unit: string | null;
  learnedCutoff: number | null;
  cutoffSource: string;
  causalSteps: string[];
  sampleCount: number;
  topAnchors: string[];
}

export interface ZeroShotDomainSummary {
  domainKey: string;
  domainLabel: string;
  totalCases: number;
  v2Passed: number;
  v3Passed: number;
  v2ParaphraseRecall: number;
  v3ParaphraseRecall: number;
  v2FalseHitRate: number;
  v3FalseHitRate: number;
}

export interface ZeroShotCaseResult {
  id: string;
  domainKey: string;
  domainLabel: string;
  kind: ZeroShotTestKind;
  kindLabel: string;
  query: string;
  expectsLocalHit: boolean;
  expectedConclusion: string;
  v2Route: RouteTier;
  v2Passed: boolean;
  v2FalseHit: boolean;
  v3Route: RouteTier;
  v3Passed: boolean;
  v3FalseHit: boolean;
  v3MatchedProto: string | null;
  v3DistilledRegime: string | null;
  v3TokensSaved: number;
}

export interface ZeroShotBenchmarkReport {
  runId: string;
  timestamp: number;
  durationMs: number;
  unseenDomainCount: number;
  seedQueries: number;
  totalCases: number;
  v2Accuracy: number;
  v3Accuracy: number;
  v2ParaphraseRecall: number;
  v3ParaphraseRecall: number;
  v2FalseHitRate: number;
  v3FalseHitRate: number;
  v2FalseHits: number;
  v3FalseHits: number;
  v3TokenSavingsRatio: number;
  distilledPrototypeCount: number;
  learnedCutoffCount: number;
  allPassed: boolean;
  byDomain: ZeroShotDomainSummary[];
  distilledPrototypes: DistilledPrototypeSummary[];
  cases: ZeroShotCaseResult[];
}

export interface TenantIsolationRow {
  tenantId: string;
  sharedMseBefore: number;
  sharedMseAfterAdversary: number;
  loraMseBefore: number;
  loraMseAfterAdversary: number;
  loraMaxDrift: number;
}

export interface TenantLoraIsolationReport {
  loraRank: number;
  adversaryUpdates: number;
  sharedMaxDrift: number;
  sharedMseBefore: number;
  sharedMseAfter: number;
  loraMaxDrift: number;
  loraMseBefore: number;
  loraMseAfter: number;
  adapterParamRatioPct: number;
  tenants: TenantIsolationRow[];
  passed: boolean;
}

export interface OgpTrajectoryPoint {
  taskStep: number;
  plainTask0Mse: number;
  ogpTask0Mse: number;
  plainTask0Cos: number;
  ogpTask0Cos: number;
  newTaskMse: number;
}

export interface OgpAntiForgettingReport {
  interferingTasks: number;
  task0InitialMse: number;
  plainFinalMse: number;
  ogpFinalMse: number;
  plainFinalCos: number;
  ogpFinalCos: number;
  forgettingReductionPct: number;
  ogpProtectedBasisCount: number;
  avgOgpProjectedRatio: number;
  curve: OgpTrajectoryPoint[];
  passed: boolean;
}

export interface IndexScalePoint {
  n: number;
  linearLatencyUs: number;
  hnswLatencyUs: number;
  linearVisited: number;
  hnswVisited: number;
  recallPct: number;
}

export interface TorusIndexScaleReport {
  indexedEntries: number;
  torusDim: number;
  queryCount: number;
  linearAvgLatencyUs: number;
  hnswAvgLatencyUs: number;
  speedupRatio: number;
  linearAvgVisited: number;
  hnswAvgVisited: number;
  visitReductionPct: number;
  top1RecallPct: number;
  partitionedAvgVisited: number;
  partitionedSpeedupRatio: number;
  scaleCurve: IndexScalePoint[];
  passed: boolean;
}

export interface WalDurabilityReport {
  mutationCount: number;
  fullJsonTotalKb: number;
  walTotalKb: number;
  writeAmplificationReductionPct: number;
  fullJsonAvgWriteMs: number;
  walAvgAppendMs: number;
  writeLatencySpeedup: number;
  expectedRecoveredEntries: number;
  actualRecoveredEntries: number;
  replayedWalRecords: number;
  corruptedTailLinesSkipped: number;
  walBytesAfterCompaction: number;
  losslessRecovery: boolean;
  passed: boolean;
}

export interface ScaleMemoryV4Report {
  runId: string;
  timestamp: number;
  durationMs: number;
  totalPillars: number;
  passedPillars: number;
  allPassed: boolean;
  tenantLora: TenantLoraIsolationReport;
  hopeOgp: OgpAntiForgettingReport;
  torusIndex: TorusIndexScaleReport;
  walDurability: WalDurabilityReport;
}

export interface ConcurrencyTimelineSpan {
  id: string;
  kind: 'slow' | 'fast' | string;
  startMs: number;
  endMs: number;
  latencyMs: number;
}

export interface HeadOfLineReport {
  simulatedOracleDelayMs: number;
  concurrentSlowCalls: number;
  concurrentFastPathA: number;
  concurrentMetricsReads: number;
  legacyPathAP50Ms: number;
  legacyPathAP95Ms: number;
  legacyPathAMaxMs: number;
  decoupledPathAP50Ms: number;
  decoupledPathAP95Ms: number;
  decoupledPathAMaxMs: number;
  pathAP95ReductionPct: number;
  pathAP95Speedup: number;
  legacyMetricsP95Ms: number;
  decoupledMetricsP95Ms: number;
  metricsP95Speedup: number;
  legacyTimeline: ConcurrencyTimelineSpan[];
  decoupledTimeline: ConcurrencyTimelineSpan[];
  passed: boolean;
}

export interface ParallelThroughputReport {
  concurrentSlowRequests: number;
  simulatedOracleDelayMs: number;
  legacyWallMs: number;
  decoupledWallMs: number;
  legacyRps: number;
  decoupledRps: number;
  throughputSpeedup: number;
  peakConcurrentInFlight: number;
  passed: boolean;
}

export interface MixedConcurrencyStressReport {
  totalRequests: number;
  tenantCount: number;
  correctResponses: number;
  crossTenantLeaks: number;
  avgLockWaitUs: number;
  avgLockHoldUs: number;
  maxLockHoldUs: number;
  rwReadAcquisitions: number;
  rwWriteAcquisitions: number;
  ioTimeUnlockedMs: number;
  ioUnlockedRatioPct: number;
  passed: boolean;
}

export interface ConcurrencyBenchmarkReport {
  runId: string;
  timestamp: number;
  durationMs: number;
  totalPillars: number;
  passedPillars: number;
  allPassed: boolean;
  holBlocking: HeadOfLineReport;
  parallelThroughput: ParallelThroughputReport;
  mixedStress: MixedConcurrencyStressReport;
}

export type HybridTestCategory =
  | 'zero_overlap_paraphrase'
  | 'cross_lingual_paraphrase'
  | 'zero_overlap_causal_hit'
  | 'negation_flip_trap'
  | 'numeric_boundary_trap'
  | 'causal_order_trap';

export interface HybridCategorySummary {
  category: HybridTestCategory;
  label: string;
  expectsLocalHit: boolean;
  totalCases: number;
  denseOnlyPassed: number;
  denseOnlyFalseHits: number;
  rffV3Passed: number;
  rffV3FalseHits: number;
  hybridV6Passed: number;
  hybridV6FalseHits: number;
  denseOnlyRate: number;
  rffV3Rate: number;
  hybridV6Rate: number;
}

export interface HybridCaseResult {
  id: string;
  domainLabel: string;
  category: HybridTestCategory;
  categoryLabel: string;
  expectsLocalHit: boolean;
  query: string;
  expectedConclusion: string;
  denseMaxCos: number;
  denseOnlyHit: boolean;
  denseOnlyPassed: boolean;
  denseOnlyFalseHit: boolean;
  rffV3Route: RouteTier;
  rffV3Passed: boolean;
  rffV3FalseHit: boolean;
  hybridV6Route: RouteTier;
  hybridV6Passed: boolean;
  hybridV6FalseHit: boolean;
  hybridV6MatchedProto: string | null;
  hybridV6DistilledRegime: string | null;
}

export interface HybridSemanticBenchmarkReport {
  runId: string;
  timestamp: number;
  durationMs: number;
  denseEmbedDim: number;
  fhrrDim: number;
  seedQueries: number;
  totalCases: number;
  paraphraseCases: number;
  trapCases: number;
  denseOnlyAccuracy: number;
  denseOnlyParaphraseRecall: number;
  denseOnlyFalseHitRate: number;
  denseOnlyFalseHits: number;
  rffV3Accuracy: number;
  rffV3ParaphraseRecall: number;
  rffV3ZeroOverlapRecall: number;
  rffV3CrossLingualRecall: number;
  rffV3FalseHitRate: number;
  rffV3FalseHits: number;
  hybridV6Accuracy: number;
  hybridV6ParaphraseRecall: number;
  hybridV6ZeroOverlapRecall: number;
  hybridV6CrossLingualRecall: number;
  hybridV6FalseHitRate: number;
  hybridV6FalseHits: number;
  recallLiftPctPoints: number;
  onlineAlignedTerms: number;
  allPassed: boolean;
  byCategory: HybridCategorySummary[];
  cases: HybridCaseResult[];
}




