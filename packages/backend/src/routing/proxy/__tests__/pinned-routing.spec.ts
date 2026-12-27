import { ProxyService } from '../proxy.service';
import { ResolveService } from '../../resolve/resolve.service';

const tools = [{ type: 'function' }];
const user = (content: string) => [{ role: 'user', content }];

describe('pinned routing', () => {
  const resolveForTier = jest.fn(async (_agent: string, tier: string) => ({
    tier,
    model: 'card-model',
  }));
  const service = Object.assign(Object.create(ProxyService.prototype), {
    resolveService: { resolveForTier },
  });
  const pinned = (opts: object, text = 'hello') =>
    service.resolvePinned('agent', { body: { tools }, ...opts }, user(text));

  beforeEach(() => resolveForTier.mockClear());

  it('honours the model override for Advanced Reasoning only', async () => {
    const opts = { forcedModel: 'openai/gpt-6.3-astra' };
    expect((await pinned({ ...opts, forcedTier: 'advanced_reasoning' })).model).toBe(
      'openai/gpt-6.3-astra',
    );
    expect((await pinned({ ...opts, forcedTier: 'complex' })).model).toBe('card-model');
  });

  it('ignores an unknown tier and leaves scoring to decide', async () => {
    expect(await pinned({ forcedTier: 'nonsense' })).toBeNull();
  });

  it('sends specialist topics to Advanced Reasoning', async () => {
    const result = await pinned({}, 'Explain carbothermic reduction');
    expect(result).toMatchObject({ tier: 'advanced_reasoning', reason: 'advanced_topic' });
  });

  it('lets a pinned tier win over a topic', async () => {
    expect((await pinned({ forcedTier: 'standard' }, 'carbothermic')).tier).toBe('standard');
  });
});

describe('Advanced Reasoning without a chosen model', () => {
  const rows = (advanced: string | null) => [
    { tier: 'reasoning', override_model: 'opus', override_provider: 'openrouter' },
    { tier: 'advanced_reasoning', override_model: advanced, override_provider: 'openrouter' },
  ];
  const resolve = (advanced: string | null) =>
    Object.assign(Object.create(ResolveService.prototype), {
      tierService: { getTiers: async () => rows(advanced) },
      providerKeyService: {
        getEffectiveModel: async (_a: string, row: { override_model: string }) =>
          row.override_model,
        getAuthType: async () => 'api_key',
      },
    }).resolveForTier('agent', 'advanced_reasoning');

  it('is answered by the Reasoning model', async () => {
    expect((await resolve(null)).model).toBe('opus');
  });

  it('uses its own model once one is chosen', async () => {
    expect((await resolve('fable')).model).toBe('fable');
  });
});
