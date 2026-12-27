/**
 * Specialist topics that go straight to the Advanced Reasoning tier.
 * A term rule, not a model: the list can be replaced by a JSON array of strings in
 * advanced-terms.json next to the database (or MANIFEST_ADVANCED_TERMS_FILE).
 */
import { readFileSync, statSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { hasWordBoundaryMatch } from './overrides';
import { extractUserTexts } from './text-extractor';
import { ScorerInput } from './types';

/** Matched whole-word and case-insensitively. */
export const DEFAULT_ADVANCED_TERMS: readonly string[] = [
  'carbothermic',
  'carbothermal',
  'carbothermically',
  'carbothermally',
  'magsonic',
  'carbothermal reduction',
  'carbon reduction of magnesia',
  'carbon reduction of mgo',
  'magnesium vapour quenching',
  'magnesium vapor quenching',
  'supersonic quench',
  'supersonic nozzle',
  'mg reversion',
  'magnesium reversion',
];

/**
 * A follow-up continues the previous question: a short message that opens like one ("and ...",
 * "what about ..."), or a very short one pointing back ("is that viable?"). Length alone is not
 * enough: many new questions are short.
 */
const FOLLOW_UP_OPENING =
  /^(and|but|so|also|why|what about|how about|what if|tell me more|more detail|go on|continue|elaborate|expand|explain (that|this|more|further))\b/;
const POINTS_BACK = /\b(it|its|that|this|they|them|those|these)\b/;

/** Opening a message with the model's name asks for it. Notes the gateway prepends are skipped. */
const ASKS_BY_NAME = /^(\[[^\]]*\]\s*)*fable\b/;

function isFollowUp(text: string): boolean {
  if (text.length >= 80) return false;
  return FOLLOW_UP_OPENING.test(text) || (text.length <= 40 && POINTS_BACK.test(text));
}

let cache: { path: string; mtime: number; terms: readonly string[] } | null = null;

function termsFile(): string | null {
  if (process.env['MANIFEST_ADVANCED_TERMS_FILE'])
    return process.env['MANIFEST_ADVANCED_TERMS_FILE'];
  const db = process.env['MANIFEST_DB_PATH'];
  return db ? join(dirname(db), 'advanced-terms.json') : null;
}

/** The term list from the override file, or the defaults when it is absent or unreadable. */
export function advancedTerms(): readonly string[] {
  const path = termsFile();
  if (!path) return DEFAULT_ADVANCED_TERMS;
  try {
    const mtime = statSync(path).mtimeMs;
    if (cache?.path === path && cache.mtime === mtime) return cache.terms;
    const parsed: unknown = JSON.parse(readFileSync(path, 'utf8'));
    if (!Array.isArray(parsed)) return DEFAULT_ADVANCED_TERMS;
    const terms = parsed.filter((t): t is string => typeof t === 'string' && t.trim() !== '');
    cache = { path, mtime, terms };
    return terms;
  } catch {
    return DEFAULT_ADVANCED_TERMS;
  }
}

/**
 * True when an agent call (one carrying tools) is about a specialist topic. Only user
 * messages are read: system prompts name these topics as background and must not count.
 */
export function matchesAdvancedTopic(
  messages: ScorerInput['messages'],
  tools: unknown[] | undefined,
): boolean {
  if (!tools || tools.length === 0) return false;
  const texts = extractUserTexts(messages);
  const terms = advancedTerms();
  for (let i = texts.length - 1; i >= 0; i--) {
    const text = texts[i].text.trim().toLowerCase();
    if (ASKS_BY_NAME.test(text) || terms.some((term) => hasWordBoundaryMatch(text, term)))
      return true;
    if (!isFollowUp(text)) return false;
  }
  return false;
}
