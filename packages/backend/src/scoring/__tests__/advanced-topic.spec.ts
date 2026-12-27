import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DEFAULT_ADVANCED_TERMS, matchesAdvancedTopic } from '../advanced-topic';

const tools = [{ type: 'function', function: { name: 'x' } }];
const ask = (...texts: string[]) => texts.map((content) => ({ role: 'user', content }));

describe('matchesAdvancedTopic', () => {
  afterEach(() => delete process.env['MANIFEST_ADVANCED_TERMS_FILE']);

  it.each(DEFAULT_ADVANCED_TERMS)('matches "%s"', (term) => {
    expect(matchesAdvancedTopic(ask(`Tell me about ${term.toUpperCase()} today`), tools)).toBe(
      true,
    );
  });

  it('does not match magnesium alone', () => {
    expect(matchesAdvancedTopic(ask('What is the magnesium price this week?'), tools)).toBe(false);
  });

  it('ignores system prompts, assistant text and tool output', () => {
    const messages = [
      { role: 'system', content: 'Magnium commercialises MagSonic' },
      { role: 'assistant', content: 'carbothermal' },
      { role: 'tool', content: 'carbothermic' },
      { role: 'user', content: 'Check my calendar' },
    ];
    expect(matchesAdvancedTopic(messages, tools)).toBe(false);
  });

  it('stays on the topic through a long tool loop', () => {
    const loop = Array.from({ length: 40 }, () => ({ role: 'tool', content: 'ok' }));
    expect(matchesAdvancedTopic([...ask('Model the MagSonic yield'), ...loop], tools)).toBe(true);
  });

  it('keeps short follow-ups but drops the topic on a long new request', () => {
    expect(matchesAdvancedTopic(ask('MagSonic yield?', 'and cost?', 'why?'), tools)).toBe(true);
    const long =
      'Now please draft a detailed email to the accountant about the quarterly invoices and payroll.';
    expect(matchesAdvancedTopic(ask('MagSonic yield?', long), tools)).toBe(false);
  });

  it.each([
    'Prove that the square root of 2 is irrational, step by step.',
    'What is on my calendar tomorrow?',
    'thanks!',
  ])('does not carry the topic into a new short message: "%s"', (next) => {
    expect(matchesAdvancedTopic(ask('MagSonic yield?', next), tools)).toBe(false);
  });

  it.each(['and the yield?', 'what about energy use?', 'is that viable?', 'tell me more'])(
    'carries the topic into a follow-up: "%s"',
    (next) => expect(matchesAdvancedTopic(ask('MagSonic yield?', next), tools)).toBe(true),
  );

  it.each([
    'Fable, plan my week',
    'fable: why is the sky blue?',
    '[Replying to: "hi"]\n\nFABLE check this',
  ])('matches a message that opens with the model name: "%s"', (text) =>
    expect(matchesAdvancedTopic(ask(text), tools)).toBe(true),
  );

  it.each(['Tell me a fable about a fox', 'Fables are short stories', 'Is Fable expensive?'])(
    'does not match the name elsewhere: "%s"',
    (text) => expect(matchesAdvancedTopic(ask(text), tools)).toBe(false),
  );

  it('ignores calls without tools, such as summaries and titles', () => {
    expect(matchesAdvancedTopic(ask('carbothermic'), undefined)).toBe(false);
  });

  it('reads a replacement list from the terms file', () => {
    const file = join(mkdtempSync(join(tmpdir(), 'terms-')), 'advanced-terms.json');
    writeFileSync(file, JSON.stringify(['zirconium']));
    process.env['MANIFEST_ADVANCED_TERMS_FILE'] = file;
    expect(matchesAdvancedTopic(ask('zirconium'), tools)).toBe(true);
    expect(matchesAdvancedTopic(ask('carbothermic'), tools)).toBe(false);
  });
});
