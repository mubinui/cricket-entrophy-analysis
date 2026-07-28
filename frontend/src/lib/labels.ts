// One place for plain-language wording, so every chart says the same thing.

export const UNPREDICTABILITY_EXPLAINER =
  'Unpredictability score: 0 = every ball ends the same way, 1 = the outcome is impossible to guess. It measures variety, not quality.'

export const OUTCOME_LABELS: Record<string, string> = {
  dot: 'Dot ball (no run)',
  '1': '1 run',
  '2': '2 runs',
  '3': '3 runs',
  '4': 'Four',
  '6': 'Six',
  W: 'Out',
}

// compact forms for legends (long labels wrap into the chart title)
export const OUTCOME_LABELS_SHORT: Record<string, string> = {
  dot: 'Dot ball',
  '1': '1 run',
  '2': '2 runs',
  '3': '3 runs',
  '4': 'Four',
  '6': 'Six',
  W: 'Out',
}

export const PHASE_LABELS: Record<string, string> = {
  powerplay: 'Powerplay (start)',
  middle: 'Middle overs',
  death: 'Death overs (end)',
  new_ball: 'New ball',
  old_ball: 'Old ball',
  R: 'Right-handers',
  L: 'Left-handers',
  pace: 'Fast bowling',
  spin: 'Spin bowling',
  T20: 'T20',
  ODI: 'One-day (ODI)',
}

export function contextLabel(ctx: string): string {
  return PHASE_LABELS[ctx] ?? ctx
}
