/**
 * Action-Grouped Sparse Linear Utility Brain (SPEC v2.1 Section 4.3):
 * - Exact 67 trainable floats:
 *   Outfield: 10 biases + 44 action-specific weights + 1 urgency weight = 55
 *   GK:       3 biases + 9 action-specific weights = 12
 * - Fixed-polarity 4D Playstyle interactions (0.25 * sum_k z_k g_k(s, a))
 * - Serves both `rule_utility` (Exp A handcrafted) and `cmaes_linear` (Exp B evolved)
 */

import { ACTION_RISK_DIRECTION, computeGameUrgency } from '../actions';
import {
  type BrainSpeciesId,
  type CandidateAction,
  type DecisionContext,
  type GkActionType,
  type IPlayerBrain,
  type LinearBrainWeights,
  type OutfieldActionType,
  type PlaystyleZ,
  validateBrainWeights,
} from '../types';

/**
 * Outfield bias & weight offset table (matches SPEC 4.2 & 4.3 exactly).
 * Reference actions (bias fixed at 0): ShieldBall, HoldAnchor, RecoverAnchor.
 */
const OUTFIELD_LAYOUT: Record<OutfieldActionType, { biasIdx: number; wOffset: number; wLen: number }> = {
  Shoot:         { biasIdx: 0, wOffset: 0,  wLen: 5 },
  PassFeet:      { biasIdx: 1, wOffset: 5,  wLen: 6 },
  PassLead:      { biasIdx: 2, wOffset: 11, wLen: 6 },
  Dribble:       { biasIdx: 3, wOffset: 17, wLen: 5 },
  ShieldBall:    { biasIdx: -1, wOffset: 22, wLen: 1 }, // ref bias = 0
  SupportShort:  { biasIdx: 4, wOffset: 23, wLen: 4 },
  RunIntoSpace:  { biasIdx: 5, wOffset: 27, wLen: 4 },
  HoldAnchor:    { biasIdx: -1, wOffset: 31, wLen: 0 }, // ref bias = 0
  Press:         { biasIdx: 6, wOffset: 31, wLen: 3 },
  Mark:          { biasIdx: 7, wOffset: 34, wLen: 3 },
  InterceptLane: { biasIdx: 8, wOffset: 37, wLen: 4 },
  CoverDepth:    { biasIdx: 9, wOffset: 41, wLen: 3 },
  RecoverAnchor: { biasIdx: -1, wOffset: 44, wLen: 0 }, // ref bias = 0
};

/**
 * GK bias & weight offset table (exact 3 biases + 9 weights = 12 floats).
 * Reference actions (bias fixed at 0, 0 weights): PositionBisect, SweepClear.
 */
const GK_LAYOUT: Record<GkActionType, { biasIdx: number; wOffset: number; wLen: number }> = {
  PositionBisect:  { biasIdx: -1, wOffset: 0, wLen: 0 },
  RushOut1v1:      { biasIdx: 0,  wOffset: 0, wLen: 3 },
  SweepClear:      { biasIdx: -1, wOffset: 3, wLen: 0 },
  DistributeShort: { biasIdx: 1,  wOffset: 3, wLen: 3 },
  DistributeLong:  { biasIdx: 2,  wOffset: 6, wLen: 3 },
};

/**
 * Handcrafted Exp A baseline (67 floats) calibrated for authentic 5v5 football.
 */
export const DEFAULT_HANDCRAFTED_WEIGHTS: LinearBrainWeights = {
  version: 'v2_sparse_linear',
  featureSchemaVersion: 1,
  outfield: {
    // [Shoot, PassFeet, PassLead, Dribble, SupportShort, RunIntoSpace, Press, Mark, InterceptLane, CoverDepth]
    biases: [1.32, 0.14, 0.34, 0.42, 0.35, 0.35, 1.15, 0.48, 0.42, 0.55],
    weights: [
      // Shoot (5): shotAngleOpen, shotDistNorm, gkCoverage, execFeasibility, blockMargin
      3.25, -1.72, -0.90, 0.90, 1.05,
      // PassFeet (6): ballProgress, passMargin, receiverSpace, execFeasibility, coverFraction, pairChem
      1.65, 1.25, 0.85, 0.45, 0.15, 0.18,
      // PassLead (6): ballProgress, passMargin, receiverSpace, execFeasibility, coverFraction, pairChem
      1.85, 1.25, 1.05, 0.55, 0.12, 0.22,
      // Dribble (5): actorProgress, destSpace, closingMargin, actorAnchorDev, pressureExposure
      1.95, 1.15, 1.25, -0.10, -1.45,
      // ShieldBall (1): pressureExposure
      -0.45,
      // SupportShort (4): destSpace, supportDistNorm, actorAnchorDev, pairChem
      0.95, -0.55, -0.55, 0.18,
      // RunIntoSpace (4): actorProgress, destSpace, arrivalMargin, actorAnchorDev
      1.35, 1.05, 0.85, -0.65,
      // Press (3): etaToCarrierNorm, approachAlign, actorAnchorDev
      -1.35, 0.45, -0.35,
      // Mark (3): oppThreat, markDistNorm, actorAnchorDev
      0.95, -0.75, -0.45,
      // InterceptLane (4): defArrivalAdv, laneThreat, etaNorm, actorAnchorDev
      1.15, 0.85, -0.60, -0.45,
      // CoverDepth (3): goalSideCov, threatDistNorm, actorAnchorDev
      1.15, -0.55, -0.40,
    ],
    urgency: 0.70,
  },
  gk: {
    // [RushOut1v1, DistributeShort, DistributeLong]
    biases: [-0.30, 0.45, 0.35],
    weights: [
      // RushOut1v1 (3): rushMargin, attackerGoalDist, openAngleThreat
      1.45, -0.80, 0.40,
      // DistributeShort (3): passMargin, receiverSpace, receiverProgress
      1.35, 1.00, 0.35,
      // DistributeLong (3): passMargin, receiverSpace, receiverProgress
      1.25, 1.10, 0.90,
    ],
  },
};

export const STYLE_SCALE = 0.25;

/**
 * Fixed-polarity 4D Playstyle interaction term (SPEC 4.3 & P1-02).
 */
export function computeStyleBonus(action: CandidateAction, style?: PlaystyleZ): number {
  if (!style) return 0;
  const t = action.type;
  const isPass = t === 'PassFeet' || t === 'PassLead';
  const gVert = isPass ? (action.ballProgress ?? 0) : 0;
  const gTeam =
    (isPass ? 1.0 : 0.0) -
    (t === 'Shoot' ? 0.5 : 0.0) -
    (t === 'Dribble' ? 0.7 : 0.0);
  const gAggr =
    (t === 'Press' ? 1.0 : 0.0) +
    (t === 'InterceptLane' ? 0.6 : 0.0) -
    (t === 'CoverDepth' ? 0.7 : 0.0);
  const gRuns =
    (t === 'RunIntoSpace' ? Math.max(0, action.actorProgress ?? 0) : 0.0) -
    (t === 'SupportShort' ? 0.7 : 0.0);

  return STYLE_SCALE * (
    style.verticality * gVert +
    style.teamwork * gTeam +
    style.aggression * gAggr +
    style.forwardRuns * gRuns
  );
}

/**
 * Flattens LinearBrainWeights into a 67-element Float64 vector for CMA-ES.
 */
export function flattenBrainWeights(w: LinearBrainWeights): number[] {
  return [
    ...w.outfield.biases,
    ...w.outfield.weights,
    w.outfield.urgency,
    ...w.gk.biases,
    ...w.gk.weights,
  ];
}

/**
 * Unflattens a 67-element vector back into validated LinearBrainWeights.
 */
export function unflattenBrainWeights(vec: readonly number[]): LinearBrainWeights {
  if (vec.length !== 67) throw new Error(`Expected 67 weights, got ${vec.length}`);
  const w: LinearBrainWeights = {
    version: 'v2_sparse_linear',
    featureSchemaVersion: 1,
    outfield: {
      biases: vec.slice(0, 10),
      weights: vec.slice(10, 54),
      urgency: vec[54],
    },
    gk: {
      biases: vec.slice(55, 58),
      weights: vec.slice(58, 67),
    },
  };
  validateBrainWeights(w);
  return w;
}

export class ActionGroupedUtilityBrain implements IPlayerBrain {
  readonly species: BrainSpeciesId;
  readonly mode = 'ACTION_SCORING' as const;
  readonly cadenceHz = 8;
  readonly paramCount = 67;
  private readonly w: LinearBrainWeights;

  constructor(species: 'rule_utility' | 'cmaes_linear' | 'cmaes_mlp' = 'rule_utility', weights?: LinearBrainWeights) {
    this.species = species;
    this.w = weights ?? DEFAULT_HANDCRAFTED_WEIGHTS;
    validateBrainWeights(this.w);
  }

  scoreCandidates(
    ctx: DecisionContext,
    candidates: readonly CandidateAction[],
    style?: PlaystyleZ
  ): { chosenActionKey: string; scores: readonly number[] } {
    if (candidates.length === 0) {
      throw new Error('Zero legal candidate actions provided to ActionGroupedUtilityBrain');
    }

    const uGame = computeGameUrgency(ctx);
    const scores = new Array<number>(candidates.length);
    let bestIdx = 0;
    let bestQ = -1e18;

    const isGk = ctx.actor.phys.isGk;
    for (let i = 0; i < candidates.length; i++) {
      const a = candidates[i];
      let q = 0;

      if (isGk) {
        const lay = GK_LAYOUT[a.type as GkActionType];
        if (lay) {
          if (lay.biasIdx >= 0) q += this.w.gk.biases[lay.biasIdx];
          for (let j = 0; j < lay.wLen; j++) {
            q += this.w.gk.weights[lay.wOffset + j] * (a.features[j] ?? 0);
          }
        }
        q += this.w.outfield.urgency * 0.5 * uGame * ACTION_RISK_DIRECTION[a.type];
      } else {
        const lay = OUTFIELD_LAYOUT[a.type as OutfieldActionType];
        if (lay) {
          if (lay.biasIdx >= 0) q += this.w.outfield.biases[lay.biasIdx];
          for (let j = 0; j < lay.wLen; j++) {
            q += this.w.outfield.weights[lay.wOffset + j] * (a.features[j] ?? 0);
          }
        }
        q += this.w.outfield.urgency * uGame * ACTION_RISK_DIRECTION[a.type];
        q += computeStyleBonus(a, style);
        if (a.skillBonus) q += a.skillBonus;
      }

      scores[i] = q;
      if (q > bestQ) {
        bestQ = q;
        bestIdx = i;
      }
    }

    return { chosenActionKey: candidates[bestIdx].actionKey, scores };
  }
}
