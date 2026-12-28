/**
 * Canonical TypeScript data schemas & runtime contracts for football_sim (SPEC v2.1).
 */

export type PlayerId = string; // /^[a-zA-Z0-9_-]+$/
export type TeamId = 'HOME' | 'AWAY';

export type BrainSpeciesId =
  | 'rule_utility'       // 学院规则
  | 'cmaes_linear'       // 演化 CMA
  | 'cmaes_mlp'          // 深度演化 (Phase 2)
  | 'sparse_growth_rnn'  // 生长 RNN
  | 'nca_local_field';   // 元胞 NCA

export type FormationRoles = {
  '1-2-1': 'GK' | 'CB' | 'LW' | 'RW' | 'ST';
  '2-2': 'GK' | 'LD' | 'RD' | 'LF' | 'RF';
  '2-1-1': 'GK' | 'LD' | 'RD' | 'CAM' | 'ST';
  '3-1': 'GK' | 'LCB' | 'CB' | 'RCB' | 'ST';
};
export type FormationId = keyof FormationRoles;
export type RoleId = FormationRoles[FormationId];

export type FormationSelection = {
  [F in FormationId]: {
    formation: F;
    lineup: Record<FormationRoles[F], PlayerId>;
  };
}[FormationId];

export interface OutfieldStats {
  pace: number;      // 速度 [20..95]
  stamina: number;   // 体能 [20..95]
  agility: number;   // 敏捷 [20..95]
  control: number;   // 控球 [20..95]
  power: number;     // 力量 [20..95]
  accuracy: number;  // 精度 [20..95]
}

export interface GkStats {
  reflex: number;       // 反应 [20..95]
  positioning: number;  // 站位 [20..95]
  rush: number;         // 出击 [20..95]
  distribution: number; // 开球 [20..95]
  physical: number;     // 对抗 [20..95]
  stamina: number;      // 体能 [20..95]
}

export interface PlaystyleZ {
  verticality: number; // 纵深传球 [-1..+1]
  teamwork: number;    // 独狼(-1) <-> 团队(+1)
  aggression: number;  // 逼抢侵略 [-1..+1]
  forwardRuns: number; // 前插意识 [-1..+1]
}

interface PlayerBase {
  id: PlayerId;
  name: string;
  age: number;
  retirementAge: number;       // 34..36
  tier: 1 | 2 | 3 | 4;
  initialBudget: number;
  archetypeTag: string;
  brainSpecies: BrainSpeciesId;
  brainGenomeId?: string;
  /** Optional trainable on-ball technical skills [0..1] (defaults to 0.35 if omitted) */
  skills?: {
    dribbleBeat: number;
    wallPass: number;
  };
  careerGrowthUsed: number;    // 0..18
  careerDecline: number;       // >= 0
  preMatchFitness: number;     // 0.60..1.00
  contractValue: number;
  weeklyWage: number;
  academyRescue: boolean;
  scouted: boolean;
}

export type OutfieldPlayer = PlayerBase & {
  position: 'OUTFIELD';
  stats: OutfieldStats;
  potentialCap: OutfieldStats;
  style: PlaystyleZ;
};

export type GkPlayer = PlayerBase & {
  position: 'GK';
  stats: GkStats;
  potentialCap: GkStats;
};

export type Player = OutfieldPlayer | GkPlayer;

export interface MatchConfig {
  durationTicks: number;          // default 7200 (120s @ 60Hz)
  halfTicks?: number;             // default durationTicks / 2
  stamina: {
    enabled: boolean;             // toggleable module
    capErosionEnabled: boolean;
  };
  recordFrames?: boolean;
  frameStride?: number;           // default 2 (30fps capture)
  mirrorLateral?: boolean;        // for CRN mirrored symmetry verification
}

export interface TrainingConfig {
  weeklySlots: number;            // default 2
  fitnessCostEnabled: boolean;    // toggleable pre-match fitness cost
}

export interface LinearBrainWeights {
  version: 'v2_sparse_linear';
  featureSchemaVersion: 1;
  outfield: {
    biases: readonly number[];    // exact length 10
    weights: readonly number[];   // exact length 44
    urgency: number;              // 1 float
  };
  gk: {
    biases: readonly number[];    // exact length 3
    weights: readonly number[];   // exact length 9
  };
}

export interface DirectControlOutput {
  moveVec: readonly [number, number]; // desired velocity vector in team-local frame (clamped by 60Hz physics)
  kickIntent?: { dirX: number; dirY: number; powerRatio: number }; // team-local dir, powerRatio in [0.2, 1.0]
  shield?: boolean;
}

export interface Vec2 {
  x: number;
  y: number;
}

export type BallPhase = 'CONTROLLED' | 'IN_FLIGHT' | 'LOOSE' | 'RESTART' | 'DEAD';

export interface PossessionState {
  phase: BallPhase;
  ownerId: PlayerId | null;
  controllingTeam: TeamId | null;
  lastTouchTeam: TeamId | null;
  lastTouchPlayerId: PlayerId | null;
  prevTouchPlayerId: PlayerId | null;
  prevTouchTeam: TeamId | null;
  prevTouchTick: number;
  intendedReceiverId: PlayerId | null;
  flightId: number;
  kickLockPlayerId: PlayerId | null;
  kickLockUntilTick: number;
}

export type GkMode = 'POSITION' | 'RUSH' | 'REACTING' | 'DIVING' | 'RECOVERING' | 'HOLDING';

export type RestartType = 'KICKOFF' | 'KICKIN' | 'CORNER' | 'GOALKICK';
export type RestartPhase = 'LIVE' | 'DEAD' | 'PLACE' | 'RESTART_KICK';

export interface RestartState {
  phase: RestartPhase;
  type: RestartType | null;
  team: TeamId | null;
  spotX: number;
  spotY: number;
  takerSlot: number;
  untilTick: number;
}

export type TeamPhase = 'ATTACK' | 'DEFEND';
export type MentalityId = 'PARK_THE_BUS' | 'BALANCED' | 'ALL_OUT_ATTACK';
export type ShoutId = 'HIGH_PRESS' | 'COUNTER_BLOCK' | 'WING_OVERLOAD';

export interface ActiveShout {
  id: ShoutId;
  activatedAtTick: number;
  expiresAtTick: number;
}

export interface PendingPhase {
  desiredPhase: TeamPhase;
  applyAtTick: number;
}

export type OutfieldActionType =
  | 'Shoot'
  | 'PassFeet'
  | 'PassLead'
  | 'Dribble'
  | 'ShieldBall'
  | 'SupportShort'
  | 'RunIntoSpace'
  | 'HoldAnchor'
  | 'Press'
  | 'Mark'
  | 'InterceptLane'
  | 'CoverDepth'
  | 'RecoverAnchor';

export type GkActionType =
  | 'PositionBisect'
  | 'RushOut1v1'
  | 'SweepClear'
  | 'DistributeShort'
  | 'DistributeLong';

export type ActionType = OutfieldActionType | GkActionType;

export interface CandidateAction {
  actionKey: string;
  type: ActionType;
  phase: 'ON_BALL' | 'OFF_BALL' | 'DEFEND' | 'GK_OFF_BALL' | 'GK_ON_BALL';
  /** World-space destination for movement or pass/shot target */
  targetX: number;
  targetY: number;
  /** Target player slot (if pass/mark/press/support) */
  targetSlot?: number;
  /** Planned kick speed (shared identically between evaluation & execution) */
  plannedKickSpeed?: number;
  /** Planned arrival time in seconds */
  plannedTravelTime?: number;
  /** Action-specific objective feature vector (exact length per action type) */
  features: number[];
  /** Auxiliary fields for fixed-polarity playstyle interactions */
  ballProgress?: number;
  actorProgress?: number;
  /** Optional technical maneuver metadata (1v1 beat / 1-2 wall pass / cutback escape) */
  isBeatDefender?: boolean;
  isWallPassInit?: boolean;
  wallRunTargetX?: number;
  wallRunTargetY?: number;
  skillBonus?: number;
}

export interface ActionCommitment {
  actionKey: string;
  action: CandidateAction;
  startedAtTick: number;
  minimumUntilTick: number;
  threatThresholdCrossed: boolean;
}

export interface DerivedPhysicsProfile {
  baseSpeed: number;
  aMax: number;
  omegaMax: number;
  dribbleMul: number;
  captureRadius: number;
  controlHat: number;
  agilityHat: number;
  powerHat: number;
  accuracyHat: number;
  staminaHat: number;
  kickMax: number;
  kickScatterBase: number;
  eMax: number;
  staminaRecoveryRate: number;
  cooldownScale: number; // used when stamina.enabled === false (Recovery Composure)
  // GK-only derived fields
  isGk: boolean;
  gkReflexDelay: number;
  gkHandReach: number;
  gkPosNoise: number;
  gkPhysicalHat: number;
}

export interface PlayerRuntime {
  slotIndex: number; // 0..9 canonical (0..4 HOME with 0=GK; 5..9 AWAY with 5=GK)
  team: TeamId;
  role: RoleId;
  player: Player;
  phys: DerivedPhysicsProfile;
  x: number;
  y: number;
  vx: number;
  vy: number;
  heading: number; // radians in world space
  energy: number;
  energyCap: number;
  inLowEnergyRecovery: boolean;
  // Cooldowns & temporary states (physics tick stamps)
  tackleCooldownUntil: number;
  staggerUntil: number;
  stumbleUntil: number;
  newOwnerProtectUntil: number;
  recaptureLockUntil: number;
  shieldActive: boolean;
  shieldStartTick: number;
  shieldCooldownUntil: number;
  // Corner/stall anti-freeze tracking & 1v1 beat / 1-2 wall-pass runtime states
  carrierHoldTicks: number;
  carrierStallTicks: number;
  wrongFootedUntil: number;
  dribbleBurstUntil: number;
  dribbleBurstDirX: number;
  dribbleBurstDirY: number;
  beatCooldownUntil: number;
  wallPassState: {
    role: 'PASSER' | 'WALL';
    partnerSlot: number;
    expiresAtTick: number;
    runTargetX: number;
    runTargetY: number;
  } | null;
  // Pass wind-up state (for PassLead pair-chemistry trigger)
  pendingPass: {
    action: CandidateAction;
    createdAtTick: number;
    executeAtTick: number;
    receiverSlot: number;
    receiverTriggerTick: number;
  } | null;
  // GK state machine
  gkMode: GkMode;
  gkModeUntilTick: number;
  gkLastReactedFlightId: number;
  gkHoldStartTick: number;
  gkDiveTargetX: number;
  gkDiveTargetY: number;
  // Decision / brain runtime
  decisionAcc: number;
  commitment: ActionCommitment | null;
  directOutput: DirectControlOutput | null;
  // Tactical assignment from Layer 1
  anchorX: number;
  anchorY: number;
  isCoverOwner: boolean;
  isPrimaryPresser: boolean;
  pressAllowed: boolean;
  markedOppSlot: number;
  forcedAction: 'NONE' | 'RECEIVE' | 'CHASE_LOOSE';
  forcedTargetX: number;
  forcedTargetY: number;
  // Per-match player telemetry
  goals: number;
  assists: number;
  shots: number;
  shotsOnTarget: number;
  passesAttempted: number;
  passesCompleted: number;
  keyPasses: number;
  interceptions: number;
  turnovers: number;
  cornerDwellTicks: number;
  activeTicks: number;
  sumAnchorDev: number;
  zeroEnergyStreakTicks: number;
  maxZeroEnergyStreakTicks: number;
  dribbleBeatsAttempted: number;
  dribbleBeatsWon: number;
  wallPassesCompleted: number;
}

export interface BallRuntime {
  x: number;
  y: number;
  vx: number;
  vy: number;
}

export interface TeamRuntimeState {
  team: TeamId;
  formation: FormationId;
  mentality: MentalityId;
  mastery: number;
  phase: TeamPhase;
  pendingPhase: PendingPhase | null;
  anchorDriftX: number;
  anchorDriftY: number;
  shoutsLeft: number;
  activeShout: ActiveShout | null;
  shoutCooldownUntil: number;
  subsUsed: number;
  subbedOutIds: PlayerId[];
  score: number;
  kPressEff: number;
  kCoverEff: number;
  freeRadius: number;
  tetherStrength: number;
}

export interface DecisionContext {
  tick: number;
  activeClockTick: number;
  durationTicks: number;
  matchSeed: number;
  mirrorLateral: boolean;
  actor: PlayerRuntime;
  allPlayers: readonly PlayerRuntime[];
  ball: BallRuntime;
  possession: PossessionState;
  ownTeam: TeamRuntimeState;
  oppTeam: TeamRuntimeState;
  pairChemistry: Readonly<Record<string, number>>;
  staminaEnabled: boolean;
}

export interface IPlayerBrain {
  readonly species: BrainSpeciesId;
  readonly mode: 'ACTION_SCORING' | 'DIRECT_CONTROL';
  readonly cadenceHz: number;
  readonly paramCount: number;
  reset?(matchSeed: number, slotIndex: number): void;
  scoreCandidates?(
    ctx: DecisionContext,
    candidates: readonly CandidateAction[],
    style?: PlaystyleZ
  ): { chosenActionKey: string; scores: readonly number[] };
  computeDirectControl?(
    ctx: DecisionContext,
    style?: PlaystyleZ
  ): DirectControlOutput;
}

export interface MatchEvent {
  tick: number;
  activeTick: number;
  type:
    | 'GOAL'
    | 'SHOT'
    | 'SAVE'
    | 'TACKLE'
    | 'PASS'
    | 'INTERCEPT'
    | 'RESTART'
    | 'SHOUT'
    | 'TACTIC'
    | 'SUB'
    | 'DRIBBLE_BEAT'
    | 'WALL_PASS'
    | 'HALFTIME'
    | 'FULLTIME';
  team?: TeamId;
  actorId?: PlayerId;
  targetId?: PlayerId;
  detail?: string;
}

export interface MatchFrame {
  tick: number;
  activeTick: number;
  ballX: number;
  ballY: number;
  ballPhase: BallPhase;
  ownerSlot: number;
  homeScore: number;
  awayScore: number;
  players: Array<{
    slot: number;
    x: number;
    y: number;
    heading: number;
    energyRatio: number;
    action?: string;
  }>;
}

export interface SpeciesTelemetry {
  species: BrainSpeciesId;
  matchesPlayed: number;
  wins: number;
  draws: number;
  losses: number;
  elo: number;
  goals: number;
  assists: number;
  shots: number;
  shotsOnTarget: number;
  passesAttempted: number;
  passesCompleted: number;
  keyPasses: number;
  interceptions: number;
  turnovers: number;
  cornerDwellTicks: number;
  totalActiveTicks: number;
  sumAnchorDevMeters: number;
  avgComputeMsPerTick: number;
  p95ComputeMsPerTick: number;
  paramCount: number;
}

export interface MatchState {
  seed: number;
  config: MatchConfig;
  tick: number;
  activeTick: number;
  half: 1 | 2;
  finished: boolean;
  ball: BallRuntime;
  possession: PossessionState;
  restart: RestartState;
  home: TeamRuntimeState;
  away: TeamRuntimeState;
  players: PlayerRuntime[];
  pairChemistry: Record<string, number>;
  events: MatchEvent[];
  frames: MatchFrame[];
  // Telemetry accumulators
  looseBallTicks: number;
  stoppedLooseBallTicks: number;
  maxStoppedLooseStreak: number;
  currentStoppedLooseStreak: number;
  deadlockDetected: boolean;
  nanDetected: boolean;
  speciesComputeTimesMs: Record<BrainSpeciesId, number[]>;
}

export interface MatchResult {
  seed: number;
  homeScore: number;
  awayScore: number;
  totalTicks: number;
  activeTicks: number;
  events: MatchEvent[];
  frames: MatchFrame[];
  speciesTelemetry: Record<BrainSpeciesId, SpeciesTelemetry>;
  diagnostics: {
    totalShots: number;
    shotsOnTarget: number;
    saves: number;
    passesAttempted: number;
    passesCompleted: number;
    tacklesWon: number;
    cornerDwellRatio: number;
    maxStoppedLooseStreak: number;
    deadlockDetected: boolean;
    nanDetected: boolean;
    homeAvgDefLineX: number;
    awayAvgDefLineX: number;
    homeWingTouchRatio: number;
    awayWingTouchRatio: number;
    homePressDistAvg: number;
  };
  finalState: MatchState;
}

export interface Scenario {
  id: string;
  controlledSide: TeamId;
  durationTicks: number;
  objective: 'GOAL_DIFF' | 'SAVE_RATE' | 'MATCH_RESULT';
  matchConfig: MatchConfig;
  homeFormation: FormationId;
  awayFormation: FormationId;
  homeMentality?: MentalityId;
  awayMentality?: MentalityId;
  homePlayers: Player[]; // length 5 (index 0 = GK) or subset for micro-drills
  awayPlayers: Player[];
  homeMastery?: number;
  awayMastery?: number;
  pairChemistry?: Record<string, number>;
  /** Optional custom initial placement override for micro-drills (1v0, 2v1, 2v2+GK, open-goal, etc.) */
  customInit?: (state: MatchState) => void;
}

export interface SeasonState {
  schemaVersion: 1;
  seed: number;
  clubName: string;
  division: 1 | 2 | 3;
  season: number;
  week: number;
  phase: 'PREPARATION' | 'LEAGUE_MATCH' | 'SETTLEMENT' | 'OFFSEASON';
  coins: number;
  weeklyWageLiability: number;
  lastSettledWeekId: string | null;
  roster: Player[];
  activeTactics: FormationSelection;
  bench: PlayerId[];
  pairChemistry: Record<string, number>;
  formationMastery: Record<FormationId, number>;
  market: {
    listings: Player[];
    frozenPlayerId: PlayerId | null;
    rerollsUsed: number;
    scoutedPlayerIds: PlayerId[];
  };
  training: {
    slotsLeft: number;
    participantsThisWeek: PlayerId[];
    settledDrillIds: string[];
  };
  fixtures: Array<{ week: number; homeTeamId: string; awayTeamId: string; played: boolean; score?: [number, number] }>;
  standings: Array<{ teamId: string; name: string; pts: number; gf: number; ga: number; played: number }>;
  aiClubs: Array<{ teamId: string; name: string; seed: number; formation: FormationId; roster: Player[] }>;
}

export function pairChemKey(idA: PlayerId, idB: PlayerId): string {
  return idA < idB ? `${idA}|${idB}` : `${idB}|${idA}`;
}

export function getPairChem(map: Readonly<Record<string, number>>, idA: PlayerId, idB: PlayerId): number {
  return map[pairChemKey(idA, idB)] ?? 0;
}

export function validateBrainWeights(w: LinearBrainWeights): void {
  if (w.version !== 'v2_sparse_linear' || w.featureSchemaVersion !== 1) {
    throw new Error(`Unsupported brain weight version: ${w.version}`);
  }
  if (w.outfield.biases.length !== 10) {
    throw new Error(`Expected 10 outfield biases, got ${w.outfield.biases.length}`);
  }
  if (w.outfield.weights.length !== 44) {
    throw new Error(`Expected 44 outfield weights, got ${w.outfield.weights.length}`);
  }
  if (w.gk.biases.length !== 3) {
    throw new Error(`Expected 3 GK biases, got ${w.gk.biases.length}`);
  }
  if (w.gk.weights.length !== 9) {
    throw new Error(`Expected 9 GK weights, got ${w.gk.weights.length}`);
  }
  const all = [
    ...w.outfield.biases,
    ...w.outfield.weights,
    w.outfield.urgency,
    ...w.gk.biases,
    ...w.gk.weights,
  ];
  for (let i = 0; i < all.length; i++) {
    if (!Number.isFinite(all[i])) {
      throw new Error(`Non-finite weight at index ${i}: ${all[i]}`);
    }
  }
}
