/**
 * `nca_local_field` (`元胞 NCA`) — 9x9 Egocentric 8-Channel 4-Step Moore Neural Cellular Automaton
 * (SPEC v2.1 Section 4.4, direct lineage of repo `evolve_arc_nca_v2.py` & `wolfram_conway_sandbox.html`).
 *
 * Grid: 9x9 cells centered at (4, 4), cell size 2.0m x 2.0m (18m x 18m tactical neighborhood),
 * rotated into team-local (X, Y) frame (+col = toward opponent goal).
 * Channels (8):
 *   ch0: ball_presence
 *   ch1: teammate_presence
 *   ch2: opponent_presence (wave insulator / obstacle!)
 *   ch3: opp_goal_gradient (sharp beacon inside attacking third)
 *   ch4: tactical_anchor_pull
 *   ch5: out_of_bounds_wall (insulator!)
 *   ch6: attack_pass_wave (diffusing chemical wave 0: open lanes to goal/teammates)
 *   ch7: threat_space_wave (diffusing chemical wave 1: ball-chase / defensive recovery)
 */

import { PITCH_HALF_L, PITCH_HALF_W, clamp, dist2 } from '../ball';
import { toTeamLocal } from '../physics';
import type { DecisionContext, DirectControlOutput, IPlayerBrain, PlaystyleZ } from '../types';

export const NCA_GRID_N = 9;
export const NCA_CENTER = 4;
export const NCA_CELL_M = 2.0;
export const NCA_CHANNELS = 8;
export const NCA_STEPS = 4;

export interface NcaRuleParams {
  w6_self: number;
  w6_cardMax: number;
  w6_diagMax: number;
  w6_goalSrc: number;
  w6_mateSrc: number;
  w6_oppBlock: number;
  w6_wallBlock: number;
  w7_self: number;
  w7_cardMax: number;
  w7_diagMax: number;
  w7_ballSrc: number;
  w7_anchorSrc: number;
  w7_oppThreat: number;
  w7_wallBlock: number;
  kickThreshold: number;
  gradGain: number;
}

export const DEFAULT_NCA_RULE: NcaRuleParams = {
  w6_self: 0.25,
  w6_cardMax: 0.78,
  w6_diagMax: 0.35,
  w6_goalSrc: 1.55,
  w6_mateSrc: 0.60,
  w6_oppBlock: -1.85, // opponent cells insulate/damp attack wave (like green walls in 00d62c1b)
  w6_wallBlock: -1.60,
  w7_self: 0.25,
  w7_cardMax: 0.76,
  w7_diagMax: 0.30,
  w7_ballSrc: 1.65,
  w7_anchorSrc: 0.60,
  w7_oppThreat: 0.35,
  w7_wallBlock: -1.40,
  kickThreshold: 0.20,
  gradGain: 3.4,
};

export class NcaLocalFieldBrain implements IPlayerBrain {
  readonly species = 'nca_local_field' as const;
  readonly mode = 'DIRECT_CONTROL' as const;
  readonly cadenceHz = 10;
  readonly paramCount = 16;

  private readonly rule: NcaRuleParams;
  // Reusable flat buffers (zero GC allocation per tick)
  private readonly grid = new Float32Array(NCA_GRID_N * NCA_GRID_N * NCA_CHANNELS);
  private readonly nextW6 = new Float32Array(NCA_GRID_N * NCA_GRID_N);
  private readonly nextW7 = new Float32Array(NCA_GRID_N * NCA_GRID_N);

  constructor(rule: NcaRuleParams = DEFAULT_NCA_RULE) {
    this.rule = rule;
  }

  reset(): void {
    this.grid.fill(0);
  }

  private stampChannel(lx: number, ly: number, actorLx: number, actorLy: number, ch: number, val: number): void {
    const col = Math.round((lx - actorLx) / NCA_CELL_M) + NCA_CENTER;
    const row = Math.round((ly - actorLy) / NCA_CELL_M) + NCA_CENTER;
    if (col >= 0 && col < NCA_GRID_N && row >= 0 && row < NCA_GRID_N) {
      const idx = (row * NCA_GRID_N + col) * NCA_CHANNELS + ch;
      this.grid[idx] = Math.min(1.0, this.grid[idx] + val);
    }
  }

  computeDirectControl(ctx: DecisionContext, style?: PlaystyleZ): DirectControlOutput {
    const actor = ctx.actor;
    const team = actor.team;
    const [ax, ay] = toTeamLocal(team, actor.x, actor.y);
    const [bx, by] = toTeamLocal(team, ctx.ball.x, ctx.ball.y);
    const [ancX, ancY] = toTeamLocal(team, actor.anchorX, actor.anchorY);
    const hasBall = ctx.possession.ownerId === actor.player.id;
    const teamHasBall = ctx.possession.controllingTeam === team;

    // 1) Stamp fresh egocentric 9x9 sensory channels (ch0..ch5) & reset chemical waves (ch6..ch7)
    this.grid.fill(0);
    for (let r = 0; r < NCA_GRID_N; r++) {
      const cellLy = ay + (r - NCA_CENTER) * NCA_CELL_M;
      for (let c = 0; c < NCA_GRID_N; c++) {
        const cellLx = ax + (c - NCA_CENTER) * NCA_CELL_M;
        const base = (r * NCA_GRID_N + c) * NCA_CHANNELS;
        // ch5: out-of-bounds wall (plus deep corner damping)
        if (Math.abs(cellLx) > PITCH_HALF_L - 0.6 || Math.abs(cellLy) > PITCH_HALF_W - 0.6) {
          this.grid[base + 5] = 1.0;
        }
        // ch3: opponent goal beacon (strong directional pull toward opponent goal mouth)
        const dGoal = Math.hypot(PITCH_HALF_L - cellLx, 0 - cellLy);
        this.grid[base + 3] = Math.pow(clamp(1.0 - dGoal / 38.0, 0, 1), 1.4);
      }
    }

    // Stamp ball (ch0), tactical anchor (ch4), teammates (ch1), opponents (ch2)
    this.stampChannel(bx, by, ax, ay, 0, 1.0);
    this.stampChannel(ancX, ancY, ax, ay, 4, 1.0);

    let bestMateX = 0;
    let bestMateY = 0;
    let bestMateScore = -1e9;
    let minOppDist = 99;
    for (let i = 0; i < ctx.allPlayers.length; i++) {
      const o = ctx.allPlayers[i];
      if (o.slotIndex === actor.slotIndex) continue;
      const [ox, oy] = toTeamLocal(team, o.x, o.y);
      if (o.team === team) {
        this.stampChannel(ox, oy, ax, ay, 1, 1.0);
        if (!o.phys.isGk) {
          const dM = dist2(ax, ay, ox, oy);
          const sc = (ox - ax) * 0.7 - Math.abs(dM - 9.0) * 0.15;
          if (sc > bestMateScore && dM > 2.0) {
            bestMateScore = sc;
            bestMateX = ox;
            bestMateY = oy;
          }
        }
      } else {
        this.stampChannel(ox, oy, ax, ay, 2, 1.0);
        const dO = dist2(ax, ay, ox, oy);
        if (dO < minOppDist) minOppDist = dO;
      }
    }

    // 2) Run T = 4 Moore-neighborhood chemical-wave diffusion steps
    const rP = this.rule;
    for (let step = 0; step < NCA_STEPS; step++) {
      for (let r = 0; r < NCA_GRID_N; r++) {
        for (let c = 0; c < NCA_GRID_N; c++) {
          const cellIdx = r * NCA_GRID_N + c;
          const base = cellIdx * NCA_CHANNELS;
          const ch0 = this.grid[base + 0];
          const ch1 = this.grid[base + 1];
          const ch2 = this.grid[base + 2];
          const ch3 = this.grid[base + 3];
          const ch4 = this.grid[base + 4];
          const ch5 = this.grid[base + 5];
          const ch6 = this.grid[base + 6];
          const ch7 = this.grid[base + 7];

          let cMax6 = 0;
          let dMax6 = 0;
          let cMax7 = 0;
          let dMax7 = 0;

          for (let dr = -1; dr <= 1; dr++) {
            const nr = r + dr;
            if (nr < 0 || nr >= NCA_GRID_N) continue;
            for (let dc = -1; dc <= 1; dc++) {
              if (dr === 0 && dc === 0) continue;
              const nc = c + dc;
              if (nc < 0 || nc >= NCA_GRID_N) continue;
              const nBase = (nr * NCA_GRID_N + nc) * NCA_CHANNELS;
              const n6 = this.grid[nBase + 6];
              const n7 = this.grid[nBase + 7];
              if (dr === 0 || dc === 0) {
                if (n6 > cMax6) cMax6 = n6;
                if (n7 > cMax7) cMax7 = n7;
              } else {
                if (n6 > dMax6) dMax6 = n6;
                if (n7 > dMax7) dMax7 = n7;
              }
            }
          }

          const u6 =
            rP.w6_self * ch6 +
            rP.w6_cardMax * cMax6 +
            rP.w6_diagMax * dMax6 +
            rP.w6_goalSrc * ch3 +
            rP.w6_mateSrc * ch1 +
            rP.w6_oppBlock * ch2 +
            rP.w6_wallBlock * ch5;

          const u7 =
            rP.w7_self * ch7 +
            rP.w7_cardMax * cMax7 +
            rP.w7_diagMax * dMax7 +
            rP.w7_ballSrc * ch0 +
            rP.w7_anchorSrc * ch4 +
            rP.w7_oppThreat * ch2 +
            rP.w7_wallBlock * ch5;

          this.nextW6[cellIdx] = Math.tanh(u6);
          this.nextW7[cellIdx] = Math.tanh(u7);
        }
      }

      for (let i = 0; i < NCA_GRID_N * NCA_GRID_N; i++) {
        const base = i * NCA_CHANNELS;
        this.grid[base + 6] = this.nextW6[i];
        this.grid[base + 7] = this.nextW7[i];
      }
    }

    // 3) Read central finite-difference spatial gradients (∇ch6, ∇ch7) at center cell (4, 4)
    const idxL = (NCA_CENTER * NCA_GRID_N + (NCA_CENTER - 1)) * NCA_CHANNELS;
    const idxR = (NCA_CENTER * NCA_GRID_N + (NCA_CENTER + 1)) * NCA_CHANNELS;
    const idxU = ((NCA_CENTER - 1) * NCA_GRID_N + NCA_CENTER) * NCA_CHANNELS;
    const idxD = ((NCA_CENTER + 1) * NCA_GRID_N + NCA_CENTER) * NCA_CHANNELS;

    const grad6X = (this.grid[idxR + 6] - this.grid[idxL + 6]) * 0.5;
    const grad6Y = (this.grid[idxD + 6] - this.grid[idxU + 6]) * 0.5;
    const grad7X = (this.grid[idxR + 7] - this.grid[idxL + 7]) * 0.5;
    const grad7Y = (this.grid[idxD + 7] - this.grid[idxU + 7]) * 0.5;

    // GK mode
    if (actor.phys.isGk) {
      if (hasBall) {
        const passX = bestMateScore > -1e8 ? bestMateX - ax : 14.0;
        const passY = bestMateScore > -1e8 ? bestMateY - ay : clamp(grad6Y * 6.0, -5.0, 5.0);
        return {
          moveVec: [0, 0],
          kickIntent: { dirX: passX, dirY: passY, powerRatio: 0.86 },
        };
      }
      return {
        moveVec: [clamp((ancX - ax) * 0.5, -1, 1), clamp((ancY - ay) * 0.55, -1, 1)],
      };
    }

    // Blend attack-wave gradient (ch6) vs ball/anchor-wave gradient (ch7) + playstyle
    const sRuns = style?.forwardRuns ?? 0;
    const sTeam = style?.teamwork ?? 0;
    const sAggr = style?.aggression ?? 0;
    const wAttack = hasBall ? 0.90 : (teamHasBall ? 0.65 + 0.18 * sRuns : 0.12);
    const wDef = 1.0 - wAttack;

    // Goal-line / long-range beacon when ball or anchor is outside the 18x18m local window
    const toGoalX = clamp((PITCH_HALF_L - ax) / 18.0, 0, 1);
    const toGoalY = clamp((0 - ay) / 12.0, -1, 1);
    const toBallX = clamp((bx - ax) / 12.0, -1, 1);
    const toBallY = clamp((by - ay) / 10.0, -1, 1);
    const toAncX = clamp((ancX - ax) / 12.0, -1, 1);
    const toAncY = clamp((ancY - ay) / 10.0, -1, 1);

    let mvX = (wAttack * grad6X + wDef * grad7X) * rP.gradGain;
    let mvY = (wAttack * grad6Y + wDef * grad7Y) * rP.gradGain;

    if (hasBall) {
      // Carry ball along open attack wave toward opponent goal
      mvX += toGoalX * 0.65;
      mvY += toGoalY * 0.35;
    } else if (!teamHasBall) {
      // Press ball directly when assigned as primary presser (immune to nearby off-ball blocker wave insulation!)
      if (actor.isPrimaryPresser) {
        const bNorm = Math.hypot(bx - ax, by - ay) || 1;
        mvX = (bx - ax) / bNorm;
        mvY = (by - ay) / bNorm;
      } else {
        const ballInOwnHalf = bx < 2.0;
        const pressWeight = (actor.pressAllowed || (ballInOwnHalf && dist2(ax, ay, bx, by) < 9.0))
          ? 0.72 + 0.20 * sAggr
          : 0.25;
        mvX += toBallX * pressWeight + toAncX * (0.50 - pressWeight * 0.25);
        mvY += toBallY * pressWeight + toAncY * (0.50 - pressWeight * 0.25);
      }
    } else {
      // Off-ball support & forward channel runs
      mvX += toAncX * 0.45 + 0.25 * (0.3 + sRuns);
      mvY += toAncY * 0.45;
    }

    if (actor.isCoverOwner && !teamHasBall && ax > ancX + 2.5) {
      mvX = Math.min(mvX, -0.65);
    }

    // Kick readout: corner/stall escape & cutback, shoot inside 16m, or wave-guided forward pass
    let kickIntent: DirectControlOutput['kickIntent'];
    if (hasBall) {
      const inCornerOrStalled = (ax > 14.0 && Math.abs(ay) > 7.0) || actor.carrierStallTicks > 60;
      const distGoal = Math.hypot(PITCH_HALF_L - ax, -ay);
      const centerBase = (NCA_CENTER * NCA_GRID_N + NCA_CENTER) * NCA_CHANNELS;
      const localWave = this.grid[centerBase + 6];
      const aimCornerY = ay >= 0 ? -1.68 : 1.68;

      if (inCornerOrStalled) {
        // Prefer central cutback pass; otherwise drive squarely inward out of corner
        let cutX = 0;
        let cutY = 0;
        let hasCut = false;
        let bestCut = -1e9;
        for (let i = 0; i < ctx.allPlayers.length; i++) {
          const o = ctx.allPlayers[i];
          if (o.team !== team || o.slotIndex === actor.slotIndex || o.phys.isGk) continue;
          const [ox, oy] = toTeamLocal(team, o.x, o.y);
          const dM = dist2(ax, ay, ox, oy);
          if (dM < 2.2 || dM > 16.0) continue;
          const sc = (Math.abs(ay) - Math.abs(oy)) * 0.9 + (ox >= 6.0 ? 2.5 : 0) - dM * 0.1;
          if (sc > bestCut) {
            bestCut = sc;
            cutX = ox;
            cutY = oy;
            hasCut = true;
          }
        }
        if (hasCut) {
          const pdx = cutX - ax;
          const pdy = cutY - ay;
          kickIntent = {
            dirX: pdx,
            dirY: pdy,
            powerRatio: clamp(0.50 + Math.hypot(pdx, pdy) / 22.0, 0.50, 0.92),
          };
        } else {
          mvX = ax > 13.5 ? -0.55 : 0.55;
          mvY = ay >= 0 ? -0.90 : 0.90;
        }
      } else if (distGoal <= 16.5 && (localWave > rP.kickThreshold - 0.25 || distGoal <= 13.0)) {
        kickIntent = {
          dirX: PITCH_HALF_L - ax,
          dirY: aimCornerY - ay,
          powerRatio: 0.98,
        };
      } else if ((minOppDist < 3.6 || sTeam > 0.25) && bestMateScore > -1e8 && bestMateX > ax - 1.5) {
        // Wave-guided forward pass to open teammate
        const pdx = bestMateX - ax;
        const pdy = bestMateY - ay;
        const pd = Math.hypot(pdx, pdy);
        kickIntent = {
          dirX: pdx,
          dirY: pdy,
          powerRatio: clamp(0.45 + pd / 24.0, 0.45, 0.92),
        };
      }
    }

    return {
      moveVec: [clamp(mvX, -1, 1), clamp(mvY, -1, 1)],
      kickIntent,
    };
  }
}
