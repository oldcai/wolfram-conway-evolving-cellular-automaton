/**
 * Pluggable Brain Registry — instantiates any player's algorithm species cleanly (SPEC v2.1 Section 4.4).
 */

import type { BrainSpeciesId, IPlayerBrain, LinearBrainWeights } from '../types';
import { DEFAULT_NCA_RULE, NcaLocalFieldBrain, type NcaRuleParams } from './nca_field';
import { DEFAULT_FOOTBALL_SPARSE_GENOME, SparseGrowthRnnBrain, type SparseRnnGenome } from './sparse_rnn';
import { ActionGroupedUtilityBrain, DEFAULT_HANDCRAFTED_WEIGHTS } from './utility';

export interface BrainRegistryOverrides {
  cmaesLinearWeights?: LinearBrainWeights;
  ruleUtilityWeights?: LinearBrainWeights;
  sparseRnnGenome?: SparseRnnGenome;
  ncaRule?: NcaRuleParams;
}

export function createPlayerBrain(
  species: BrainSpeciesId,
  overrides: BrainRegistryOverrides = {}
): IPlayerBrain {
  switch (species) {
    case 'rule_utility':
      return new ActionGroupedUtilityBrain('rule_utility', overrides.ruleUtilityWeights ?? DEFAULT_HANDCRAFTED_WEIGHTS);
    case 'cmaes_linear':
      return new ActionGroupedUtilityBrain('cmaes_linear', overrides.cmaesLinearWeights ?? DEFAULT_HANDCRAFTED_WEIGHTS);
    case 'cmaes_mlp':
      // Phase 2 placeholder falls back safely to cmaes_linear weights until MLP weights are shipped
      return new ActionGroupedUtilityBrain('cmaes_mlp', overrides.cmaesLinearWeights ?? DEFAULT_HANDCRAFTED_WEIGHTS);
    case 'sparse_growth_rnn':
      return new SparseGrowthRnnBrain(overrides.sparseRnnGenome ?? DEFAULT_FOOTBALL_SPARSE_GENOME);
    case 'nca_local_field':
      return new NcaLocalFieldBrain(overrides.ncaRule ?? DEFAULT_NCA_RULE);
  }
}
