/**
 * Pluggable Multi-Algorithm Player Brain contract & species badge metadata (SPEC v2.1 Section 4.4).
 */

import type { BrainSpeciesId, IPlayerBrain } from '../types';

export type { BrainSpeciesId, DirectControlOutput, IPlayerBrain } from '../types';

export interface BrainSpeciesMeta {
  id: BrainSpeciesId;
  badgeZh: string;
  mode: 'ACTION_SCORING' | 'DIRECT_CONTROL';
  defaultCadenceHz: number;
  description: string;
}

export const BRAIN_SPECIES_META: Record<BrainSpeciesId, BrainSpeciesMeta> = {
  rule_utility: {
    id: 'rule_utility',
    badgeZh: '学院规则',
    mode: 'ACTION_SCORING',
    defaultCadenceHz: 8,
    description: 'Handcrafted 67-float Action-Grouped Linear Utility baseline (Exp A)',
  },
  cmaes_linear: {
    id: 'cmaes_linear',
    badgeZh: '演化 CMA',
    mode: 'ACTION_SCORING',
    defaultCadenceHz: 8,
    description: 'Offline Full CMA-ES 67-float Action-Grouped Linear Utility (Exp B)',
  },
  cmaes_mlp: {
    id: 'cmaes_mlp',
    badgeZh: '深度演化',
    mode: 'ACTION_SCORING',
    defaultCadenceHz: 8,
    description: 'Compact nonlinear MLP action scorer (Phase 2)',
  },
  sparse_growth_rnn: {
    id: 'sparse_growth_rnn',
    badgeZh: '生长 RNN',
    mode: 'DIRECT_CONTROL',
    defaultCadenceHz: 15,
    description: '0H/0C sparse growing tanh RNN direct controller (repo evolve_jepa lineage)',
  },
  nca_local_field: {
    id: 'nca_local_field',
    badgeZh: '元胞 NCA',
    mode: 'DIRECT_CONTROL',
    defaultCadenceHz: 10,
    description: '9x9 egocentric 8-channel 4-step Moore Neural Cellular Automaton (repo evolve_arc_nca lineage)',
  },
};

export function createBrainPlaceholder(species: BrainSpeciesId): IPlayerBrain {
  throw new Error(`Use registry.createPlayerBrain('${species}')`);
}
