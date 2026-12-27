export const TIERS = ['simple', 'standard', 'complex', 'reasoning', 'advanced_reasoning'] as const;
export type Tier = (typeof TIERS)[number];

export const TIER_LABELS: Readonly<Record<Tier, string>> = {
  simple: 'Simple',
  standard: 'Standard',
  complex: 'Complex',
  reasoning: 'Reasoning',
  advanced_reasoning: 'Advanced Reasoning',
};

export const TIER_DESCRIPTIONS: Readonly<Record<Tier, string>> = {
  simple: 'Heartbeats, greetings, and low-cost tasks that any model can handle.',
  standard: 'General-purpose requests that need a good balance of quality and cost.',
  complex: 'Tasks requiring high quality, nuance, or multi-step reasoning.',
  reasoning: 'Advanced reasoning, planning, and critical decision-making.',
  advanced_reasoning:
    'Opt-in frontier model, and specialist topics such as carbothermic processing.',
};
