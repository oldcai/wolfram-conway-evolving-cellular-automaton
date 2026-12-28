/**
 * `sparse_growth_rnn` (`生长 RNN`) — Direct-Control Sparse Growing tanh RNN (SPEC v2.1 Section 4.4).
 * Uses the exact same sparse genome schema (`conns[]`, `b_h`, `b_o`, `num_hidden`)
 * as this repo's `evolve_jepa_v2.py` / `champion_t4.json`, routed cleanly through
 * the identical 60 Hz football physics engine.
 */

import { PITCH_HALF_L, clamp, dist2 } from '../ball';
import { toTeamLocal } from '../physics';
import type { DecisionContext, DirectControlOutput, IPlayerBrain, PlaystyleZ } from '../types';

export interface SparseConn {
  src: string; // 'in:k' | 'h:k'
  dst: string; // 'h:k' | 'out:k'
  w: number;
}

export interface SparseRnnGenome {
  in_dim: number;  // 14
  out_dim: number; // 5: [moveX, moveY, kickTrigger, kickAimY, kickPower]
  num_hidden: number;
  b_h: number[];
  b_o: number[];
  conns: SparseConn[];
}

/**
 * Compact 4H / 26C (35-float) starter football genome grown/structured in repo sparse RNN format:
 * - H0: Attack ball carrier drive (has_ball -> drive toward opp goal & open flank)
 * - H1: Loose-ball / defending ball chase gated by anchor pull
 * - H2: Shooting window detector (has_ball & close to goal)
 * - H3: Pressure pass trigger (has_ball & opp close & mate forward)
 */
export const DEFAULT_FOOTBALL_SPARSE_GENOME: SparseRnnGenome = {
  in_dim: 14,
  out_dim: 5,
  num_hidden: 4,
  b_h: [-0.2, 0.1, -1.1, -0.7],
  b_o: [0.0, 0.0, -0.55, 0.0, 0.65],
  conns: [
    // H0: has_ball gate
    { src: 'in:3', dst: 'h:0', w: 2.8 },
    { src: 'h:0', dst: 'h:0', w: 0.35 },
    // H1: off-ball chase vs anchor blend
    { src: 'in:3', dst: 'h:1', w: -2.2 },
    { src: 'in:4', dst: 'h:1', w: -0.9 },
    { src: 'in:2', dst: 'h:1', w: -1.4 },
    // H2: in shooting range (has_ball + close to opp goal)
    { src: 'in:3', dst: 'h:2', w: 2.1 },
    { src: 'in:5', dst: 'h:2', w: -2.6 },
    // H3: pressured with teammate ahead
    { src: 'in:3', dst: 'h:3', w: 1.8 },
    { src: 'in:11', dst: 'h:3', w: -1.2 },
    { src: 'in:9', dst: 'h:3', w: 1.1 },

    // Direct & hidden -> moveX (out:0)
    { src: 'in:0', dst: 'out:0', w: 2.4 },  // ball_dx
    { src: 'in:5', dst: 'out:0', w: 1.5 },  // goal_dx
    { src: 'in:7', dst: 'out:0', w: 1.1 },  // anchor_dx
    { src: 'h:0', dst: 'out:0', w: 1.6 },   // push forward with ball
    { src: 'h:1', dst: 'out:0', w: 0.5 },

    // Direct & hidden -> moveY (out:1)
    { src: 'in:1', dst: 'out:1', w: 2.4 },  // ball_dy
    { src: 'in:6', dst: 'out:1', w: 0.7 },  // goal_dy
    { src: 'in:8', dst: 'out:1', w: 1.0 },  // anchor_dy
    { src: 'in:12', dst: 'out:1', w: -0.55 }, // evade nearest opp laterally

    // Kick trigger (out:2)
    { src: 'h:2', dst: 'out:2', w: 2.8 },   // shoot when close
    { src: 'h:3', dst: 'out:2', w: 1.6 },   // pass under pressure
    { src: 'in:3', dst: 'out:2', w: 0.4 },

    // Kick aim offset Y (out:3)
    { src: 'in:6', dst: 'out:3', w: 1.6 },  // goal_dy
    { src: 'in:10', dst: 'out:3', w: 0.8 }, // mate_dy
    { src: 'h:3', dst: 'out:3', w: 0.4 },

    // Kick power (out:4)
    { src: 'h:2', dst: 'out:4', w: 1.5 },
  ],
};

export class SparseGrowthRnnBrain implements IPlayerBrain {
  readonly species = 'sparse_growth_rnn' as const;
  readonly mode = 'DIRECT_CONTROL' as const;
  readonly cadenceHz = 15;
  readonly paramCount: number;

  private readonly genome: SparseRnnGenome;
  private readonly hDim: number;
  private readonly wIO: Float32Array[];
  private readonly wIH: Float32Array[];
  private readonly wHH: Float32Array[];
  private readonly wHO: Float32Array[];
  private hState: Float32Array;

  constructor(genome: SparseRnnGenome = DEFAULT_FOOTBALL_SPARSE_GENOME) {
    this.genome = genome;
    this.hDim = genome.num_hidden;
    this.paramCount = genome.conns.length + genome.b_h.length + genome.b_o.length;
    this.wIO = Array.from({ length: genome.out_dim }, () => new Float32Array(genome.in_dim));
    this.wIH = Array.from({ length: this.hDim }, () => new Float32Array(genome.in_dim));
    this.wHH = Array.from({ length: this.hDim }, () => new Float32Array(this.hDim));
    this.wHO = Array.from({ length: genome.out_dim }, () => new Float32Array(this.hDim));

    for (const c of genome.conns) {
      const [st, siStr] = c.src.split(':');
      const [dt, diStr] = c.dst.split(':');
      const si = parseInt(siStr, 10);
      const di = parseInt(diStr, 10);
      if (st === 'in' && dt === 'out' && di < genome.out_dim && si < genome.in_dim) this.wIO[di][si] += c.w;
      else if (st === 'in' && dt === 'h' && di < this.hDim && si < genome.in_dim) this.wIH[di][si] += c.w;
      else if (st === 'h' && dt === 'h' && di < this.hDim && si < this.hDim) this.wHH[di][si] += c.w;
      else if (st === 'h' && dt === 'out' && di < genome.out_dim && si < this.hDim) this.wHO[di][si] += c.w;
    }
    this.hState = new Float32Array(this.hDim);
  }

  reset(): void {
    this.hState.fill(0);
  }

  computeDirectControl(ctx: DecisionContext, style?: PlaystyleZ): DirectControlOutput {
    const actor = ctx.actor;
    const team = actor.team;
    const [ax, ay] = toTeamLocal(team, actor.x, actor.y);
    const [bx, by] = toTeamLocal(team, ctx.ball.x, ctx.ball.y);
    const [ancX, ancY] = toTeamLocal(team, actor.anchorX, actor.anchorY);

    const hasBall = ctx.possession.ownerId === actor.player.id;
    const teamHasBall = ctx.possession.controllingTeam === team;

    // Nearest forward/open teammate & nearest opponent in team-local frame
    let mateDx = 0;
    let mateDy = 0;
    let bestMateScore = -1e9;
    let oppDx = 1.0;
    let oppDy = 0;
    let minOppD = 1e9;

    for (let i = 0; i < ctx.allPlayers.length; i++) {
      const o = ctx.allPlayers[i];
      if (o.slotIndex === actor.slotIndex) continue;
      const [ox, oy] = toTeamLocal(team, o.x, o.y);
      const d = dist2(ax, ay, ox, oy);
      if (o.team === team && !o.phys.isGk) {
        const sc = (ox - ax) * 0.5 - Math.abs(d - 8.0) * 0.2;
        if (sc > bestMateScore) {
          bestMateScore = sc;
          mateDx = clamp((ox - ax) / 16.0, -1, 1);
          mateDy = clamp((oy - ay) / 12.0, -1, 1);
        }
      } else if (o.team !== team) {
        if (d < minOppD) {
          minOppD = d;
          oppDx = clamp((ox - ax) / 10.0, -1, 1);
          oppDy = clamp((oy - ay) / 10.0, -1, 1);
        }
      }
    }

    const ballDx = clamp((bx - ax) / 14.0, -1, 1);
    const ballDy = clamp((by - ay) / 12.0, -1, 1);
    const ballDist = clamp(Math.hypot(bx - ax, by - ay) / 20.0, 0, 1);
    const goalDx = clamp((PITCH_HALF_L - ax) / 24.0, -1, 1);
    const goalDy = clamp((0 - ay) / 12.0, -1, 1);
    const anchorDx = clamp((ancX - ax) / 14.0, -1, 1);
    const anchorDy = clamp((ancY - ay) / 12.0, -1, 1);

    const x = new Float32Array([
      ballDx,
      ballDy,
      ballDist,
      hasBall ? 1.0 : -1.0,
      teamHasBall ? 1.0 : -1.0,
      goalDx,
      goalDy,
      anchorDx,
      anchorDy,
      mateDx,
      mateDy,
      oppDx,
      oppDy,
      1.0,
    ]);

    // Exact sparse tanh RNN forward pass
    const hNew = new Float32Array(this.hDim);
    for (let i = 0; i < this.hDim; i++) {
      let s = this.genome.b_h[i] ?? 0;
      const wi = this.wIH[i];
      const wh = this.wHH[i];
      for (let j = 0; j < this.genome.in_dim; j++) s += wi[j] * x[j];
      for (let j = 0; j < this.hDim; j++) s += wh[j] * this.hState[j];
      hNew[i] = Math.tanh(s);
    }
    this.hState = hNew;

    const y = new Float32Array(this.genome.out_dim);
    for (let o = 0; o < this.genome.out_dim; o++) {
      let s = this.genome.b_o[o] ?? 0;
      const wio = this.wIO[o];
      const who = this.wHO[o];
      for (let j = 0; j < this.genome.in_dim; j++) s += wio[j] * x[j];
      for (let j = 0; j < this.hDim; j++) s += who[j] * hNew[j];
      y[o] = Math.tanh(s);
    }

    // GK specialization when GK runs sparse_growth_rnn
    if (actor.phys.isGk) {
      const gkMoveX = clamp((ancX - ax) * 0.4, -1, 1);
      const gkMoveY = clamp((ancY - ay) * 0.5, -1, 1);
      if (hasBall) {
        return {
          moveVec: [0, 0],
          kickIntent: { dirX: 1.0, dirY: clamp(mateDy, -0.6, 0.6), powerRatio: 0.85 },
        };
      }
      return { moveVec: [gkMoveX, gkMoveY] };
    }

    // Apply subtle playstyle modulation on movement & pass/shoot bias
    const sRuns = style?.forwardRuns ?? 0;
    const sTeam = style?.teamwork ?? 0;
    const sAggr = style?.aggression ?? 0;

    let mvX = y[0] + (teamHasBall && !hasBall ? 0.2 * sRuns : 0) + (!teamHasBall ? 0.15 * sAggr * ballDx : 0);
    let mvY = y[1];

    // Primary presser closes directly onto opponent carrier (zero lateral evasion from nearby off-ball blockers!)
    if (!teamHasBall && actor.isPrimaryPresser) {
      const bNorm = Math.hypot(bx - ax, by - ay) || 1;
      mvX = (bx - ax) / bNorm;
      mvY = (by - ay) / bNorm;
    }

    // Respect cover leash softly when defending
    if (actor.isCoverOwner && !teamHasBall && ax > ancX + 2.5) {
      mvX = Math.min(mvX, -0.6);
    }

    // Corner/byline escape & central cutback pass when stalled or deep in a corner
    let kickIntent: DirectControlOutput['kickIntent'];
    const inCornerOrStalled = hasBall && ((ax > 14.0 && Math.abs(ay) > 7.0) || actor.carrierStallTicks > 60);
    if (inCornerOrStalled) {
      // Look for an open central teammate for a cutback pass first
      let cutMateX = 0;
      let cutMateY = 0;
      let hasCutMate = false;
      let bestCutSc = -1e9;
      for (let i = 0; i < ctx.allPlayers.length; i++) {
        const o = ctx.allPlayers[i];
        if (o.team !== team || o.slotIndex === actor.slotIndex || o.phys.isGk) continue;
        const [ox, oy] = toTeamLocal(team, o.x, o.y);
        const dM = dist2(ax, ay, ox, oy);
        if (dM < 2.2 || dM > 16.0) continue;
        const sc = (Math.abs(ay) - Math.abs(oy)) * 0.9 + (ox >= 6.0 ? 2.5 : 0) - dM * 0.1;
        if (sc > bestCutSc) {
          bestCutSc = sc;
          cutMateX = ox;
          cutMateY = oy;
          hasCutMate = true;
        }
      }
      if (hasCutMate) {
        const pdx = cutMateX - ax;
        const pdy = cutMateY - ay;
        kickIntent = {
          dirX: pdx,
          dirY: pdy,
          powerRatio: clamp(0.50 + Math.hypot(pdx, pdy) / 22.0, 0.50, 0.92),
        };
      } else {
        // Drive decisively inward away from corner dead-end
        mvX = ax > 13.5 ? -0.55 : 0.55;
        mvY = ay >= 0 ? -0.90 : 0.90;
      }
    } else if (hasBall && (y[2] > 0.12 - 0.15 * sTeam || PITCH_HALF_L - ax <= 11.5)) {
      const inShotRange = PITCH_HALF_L - ax <= 16.0;
      if (inShotRange && sTeam < 0.5) {
        kickIntent = {
          dirX: Math.max(0.4, PITCH_HALF_L - ax),
          dirY: clamp(-ay + y[3] * 1.6, -2.0, 2.0),
          powerRatio: clamp(0.88 + 0.12 * y[4], 0.80, 1.0),
        };
      } else if (mateDx > -0.15 && Math.hypot(mateDx, mateDy) > 0.1) {
        kickIntent = {
          dirX: mateDx,
          dirY: mateDy,
          powerRatio: clamp(0.55 + 0.35 * Math.hypot(mateDx, mateDy), 0.45, 0.92),
        };
      } else if (inShotRange) {
        kickIntent = {
          dirX: PITCH_HALF_L - ax,
          dirY: -ay,
          powerRatio: 0.95,
        };
      }
    }

    return {
      moveVec: [clamp(mvX, -1, 1), clamp(mvY, -1, 1)],
      kickIntent,
    };
  }
}
