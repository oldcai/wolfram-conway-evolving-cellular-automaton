/**
 * Stateless, CRN-safe deterministic PRNG (SplitMix32 event-keyed hashing).
 * Guarantees zero RNG desync across divergent match trajectories.
 */

export const enum RandomEventType {
  KICK_SCATTER = 1,
  FIRST_TOUCH = 2,
  TACKLE_DUEL = 3,
  GK_CATCH = 4,
  PASS_LEAD_NOISE = 5,
  ANCHOR_DRIFT = 6,
  RESTART_NOISE = 7,
  TIE_BREAK = 8,
  DRIBBLE_BEAT = 9,
}

export interface RandomKey {
  matchSeed: number;
  tick: number;
  actorSlot: number;
  targetSlot: number;
  eventType: RandomEventType;
  drawIndex: number;
}

function mix32(x: number): number {
  let z = (x | 0) + 0x9e3779b9;
  z = Math.imul(z ^ (z >>> 16), 0x85ebca6b);
  z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35);
  return (z ^ (z >>> 16)) >>> 0;
}

export function hashKeyToUint32(key: RandomKey): number {
  let h = mix32(key.matchSeed | 0);
  h = mix32(h ^ (key.tick | 0));
  h = mix32(h ^ ((key.actorSlot & 0xff) | ((key.targetSlot & 0xff) << 8) | ((key.eventType & 0xff) << 16) | ((key.drawIndex & 0xff) << 24)));
  return h >>> 0;
}

/**
 * Returns a deterministic uniform float strictly in (0, 1) — never 0 or 1 (safe for Math.log).
 */
export function hashToUnitFloat(key: RandomKey): number {
  const h = hashKeyToUint32(key);
  return (h + 0.5) / 4294967296;
}

/**
 * Box-Muller standard normal sample using drawIndex and drawIndex + 1.
 */
export function hashToGaussian(key: RandomKey, clampSigma = 2.5): number {
  const u1 = hashToUnitFloat(key);
  const u2 = hashToUnitFloat({ ...key, drawIndex: key.drawIndex + 1 });
  const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  if (z > clampSigma) return clampSigma;
  if (z < -clampSigma) return -clampSigma;
  return z;
}

/**
 * 2D independent standard normal pair using drawIndex and drawIndex + 1.
 */
export function hashToGaussian2D(key: RandomKey, clampSigma = 3.0): [number, number] {
  const u1 = hashToUnitFloat(key);
  const u2 = hashToUnitFloat({ ...key, drawIndex: key.drawIndex + 1 });
  const r = Math.sqrt(-2.0 * Math.log(u1));
  const theta = 2.0 * Math.PI * u2;
  let gx = r * Math.cos(theta);
  let gy = r * Math.sin(theta);
  if (gx > clampSigma) gx = clampSigma;
  else if (gx < -clampSigma) gx = -clampSigma;
  if (gy > clampSigma) gy = clampSigma;
  else if (gy < -clampSigma) gy = -clampSigma;
  return [gx, gy];
}
