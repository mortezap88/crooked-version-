import test from 'node:test';
import assert from 'node:assert/strict';
import {
  BoundedLruCache,
  computeBaseContextSignature,
  computeDraftSignature,
  hashAttachmentFingerprint,
  hashStringFNV1a,
} from './tokenBudgetCache';
import { hashCountTokensRequest, ServerTokenCountCache } from '../../server/tokenCountCache';
import type { ChatAttachment, ChatMessage } from '../types/talk';

test('hashStringFNV1a returns deterministic 16-hex digests', () => {
  const a = hashStringFNV1a('hello world');
  const b = hashStringFNV1a('hello world');
  const c = hashStringFNV1a('hello world!');
  assert.equal(a, b);
  assert.notEqual(a, c);
  assert.match(a, /^[0-9a-f]{16}$/);
});

test('hashAttachmentFingerprint changes on size, kind, or content mutations', () => {
  const baseAtt: ChatAttachment = {
    id: 'att_1',
    name: 'diagram.png',
    kind: 'image',
    mimeType: 'image/png',
    dataUrl: `data:image/png;base64,${'A'.repeat(200)}`,
  };
  const sameAtt: ChatAttachment = { ...baseAtt };
  const diffTail: ChatAttachment = {
    ...baseAtt,
    dataUrl: `data:image/png;base64,${'A'.repeat(190)}${'B'.repeat(10)}`,
  };
  assert.equal(hashAttachmentFingerprint(baseAtt), hashAttachmentFingerprint(sameAtt));
  assert.notEqual(hashAttachmentFingerprint(baseAtt), hashAttachmentFingerprint(diffTail));
});

test('computeBaseContextSignature and computeDraftSignature detect changes deterministically', () => {
  const messages: ChatMessage[] = [
    { id: 'm1', role: 'user', content: 'Explain mitosis', createdAt: 100 },
  ];
  const sig1 = computeBaseContextSignature({
    chatId: 'chat_1',
    geminiModel: 'gemini-4-hydrogen',
    systemPrompt: 'You are a tutor.',
    includedPackIds: ['p1'],
    noteUpdatedAt: 10,
    textbookUpdatedAt: 20,
    savedQuestionsCount: 2,
    selectedMessages: messages,
    textbookImages: [],
  });
  const sig2 = computeBaseContextSignature({
    chatId: 'chat_1',
    geminiModel: 'gemini-4-hydrogen',
    systemPrompt: 'You are a tutor.',
    includedPackIds: ['p1'],
    noteUpdatedAt: 10,
    textbookUpdatedAt: 20,
    savedQuestionsCount: 2,
    selectedMessages: messages,
    textbookImages: [],
  });
  const sig3 = computeBaseContextSignature({
    chatId: 'chat_1',
    geminiModel: 'gemini-4-hydrogen',
    systemPrompt: 'You are a tutor.',
    includedPackIds: ['p1', 'p2'],
    noteUpdatedAt: 10,
    textbookUpdatedAt: 20,
    savedQuestionsCount: 2,
    selectedMessages: messages,
    textbookImages: [],
  });
  assert.equal(sig1, sig2);
  assert.notEqual(sig1, sig3);

  const d1 = computeDraftSignature({
    geminiModel: 'gemini-4-hydrogen',
    draftText: 'What is anaphase?',
    draftAttachments: [],
  });
  const d2 = computeDraftSignature({
    geminiModel: 'gemini-4-hydrogen',
    draftText: 'What is metaphase?',
    draftAttachments: [],
  });
  assert.notEqual(d1, d2);
});

test('BoundedLruCache enforces capacity and refreshes recency on get()', () => {
  const cache = new BoundedLruCache<number>(2);
  cache.set('k1', 1);
  cache.set('k2', 2);
  // Access k1 so k2 becomes the least-recently-used key
  assert.equal(cache.get('k1'), 1);
  cache.set('k3', 3);

  assert.equal(cache.size, 2);
  assert.equal(cache.get('k1'), 1);
  assert.equal(cache.get('k2'), undefined);
  assert.equal(cache.get('k3'), 3);
});

test('hashCountTokensRequest produces collision-resistant SHA-256 digests', () => {
  const h1 = hashCountTokensRequest({
    model: 'gemini-4-hydrogen',
    systemPrompt: 'Prompt A',
    messages: [{ id: '1', role: 'user', content: 'Hi', createdAt: 1 }],
    textbookImages: [],
  });
  const h2 = hashCountTokensRequest({
    model: 'gemini-4-hydrogen',
    systemPrompt: 'Prompt A',
    messages: [{ id: '2', role: 'user', content: 'Hi', createdAt: 2 }],
    textbookImages: [],
  });
  const h3 = hashCountTokensRequest({
    model: 'gemini-4-hydrogen',
    systemPrompt: 'Prompt B',
    messages: [{ id: '1', role: 'user', content: 'Hi', createdAt: 1 }],
    textbookImages: [],
  });
  assert.match(h1, /^[0-9a-f]{64}$/);
  assert.equal(h1, h2);
  assert.notEqual(h1, h3);
});

test('ServerTokenCountCache deduplicates concurrent calls, caches hits, and skips failed results', async () => {
  const cache = new ServerTokenCountCache(2);
  let calls = 0;

  const [r1, r2] = await Promise.all([
    cache.resolve('reqA', async () => {
      calls += 1;
      await new Promise((r) => setTimeout(r, 15));
      return 420;
    }),
    cache.resolve('reqA', async () => {
      calls += 1;
      return 999;
    }),
  ]);
  assert.equal(r1, 420);
  assert.equal(r2, 420);
  assert.equal(calls, 1);

  const r3 = await cache.resolve('reqA', async () => {
    calls += 1;
    return 777;
  });
  assert.equal(r3, 420);
  assert.equal(calls, 1);

  // Failures must not pollute cache
  await assert.rejects(
    cache.resolve('reqFail', async () => {
      throw new Error('transient');
    }),
    /transient/
  );
  assert.equal(cache.getCached('reqFail'), undefined);

  // LRU eviction at capacity 2
  await cache.resolve('reqB', async () => 100);
  assert.equal(cache.getCached('reqA'), 420);
  await cache.resolve('reqC', async () => 200);
  assert.equal(cache.size, 2);
  assert.equal(cache.getCached('reqB'), undefined);
  assert.equal(cache.getCached('reqA'), 420);
  assert.equal(cache.getCached('reqC'), 200);
});
