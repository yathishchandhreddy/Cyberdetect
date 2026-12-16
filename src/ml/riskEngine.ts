import type { RiskBreakdown, RiskLevel } from '../types/ids.ts';

const SEVERITY_TABLE: { match: RegExp; weight: number }[] = [
  { match: /infiltration|heartbleed|bot/i, weight: 1.0 },
  { match: /ddos|dos/i, weight: 0.9 },
  { match: /web\s*attack|sql\s*injection|xss/i, weight: 0.85 },
  { match: /patator|brute\s*force|ssh|ftp/i, weight: 0.8 },
  { match: /port\s*scan/i, weight: 0.65 },
  { match: /^benign$/i, weight: 0.05 },
];

export function getAttackFamilySeverity(predictedLabel: string): number {
  for (const entry of SEVERITY_TABLE) {
    if (entry.match.test(predictedLabel)) {
      return entry.weight;
    }
  }
  return /^benign$/i.test(predictedLabel.trim()) ? 0.05 : 0.75;
}

export function assessThreatRisk(params: {
  predictedLabel: string;
  attackProbability: number;
  isolationScore: number;
  isDriftActive: boolean;
}): RiskBreakdown {
  const { predictedLabel, attackProbability, isolationScore, isDriftActive } = params;
  const clampedProb = Math.min(1, Math.max(0, attackProbability));
  const clampedIso = Math.min(1, Math.max(0, isolationScore));
  const severityWeight = getAttackFamilySeverity(predictedLabel);
  const driftPenalty = isDriftActive ? 0.08 : 0;

  // Deterministic composite score on [0, 100]
  const rawComposite =
    0.5 * clampedProb +
    0.25 * clampedIso +
    0.25 * severityWeight * (0.35 + 0.65 * clampedProb) +
    driftPenalty;

  const score = Math.round(Math.min(100, Math.max(0, rawComposite * 100)));

  let level: RiskLevel = 'Low';
  let recommendedAction = 'Log flow and continue passive monitoring';

  if (score >= 80) {
    level = 'Critical';
    recommendedAction = 'Block source IP, isolate target host, and escalate incident';
  } else if (score >= 60) {
    level = 'High';
    recommendedAction = 'Rate-limit traffic, inspect payload, and notify Tier-2 SOC';
  } else if (score >= 35) {
    level = 'Medium';
    recommendedAction = 'Flag session for analyst triage and correlate adjacent flows';
  }

  return {
    score,
    level,
    supervisedAttackProbability: Number(clampedProb.toFixed(4)),
    isolationAnomalyScore: Number(clampedIso.toFixed(4)),
    attackSeverityWeight: Number(severityWeight.toFixed(4)),
    driftPenalty: Number(driftPenalty.toFixed(4)),
    recommendedAction,
  };
}
