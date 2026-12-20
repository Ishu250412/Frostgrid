// Hex values for Recharts (SVG needs real colours). Keep in sync with @theme in index.css.
export const COLORS = {
  bg: '#211D29',
  card: '#332C3E',
  raised: '#3D354A',
  grid: '#4A4256',
  text: '#ECE6F2',
  muted: '#A79DB5',
  accent: '#D5A6B8',
  warn: '#E9B872',
  ice: '#C4D5E4',
  greedy: '#9C8DBA',
  alert: '#F0626E',
};

// Fixed colour per strategy (follows the entity, never its rank).
export const STRATEGY_COLORS = {
  uncontrolled: COLORS.ice,
  greedy: COLORS.greedy,
  milp: COLORS.accent,
};

// A slot whose safe load is at or above this share of capacity (but not over it) is "near capacity".
export const NEAR_CAPACITY_SHARE = 0.9;
