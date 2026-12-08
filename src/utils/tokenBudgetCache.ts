import type { ChatAttachment, ChatMessage, GeminiModel } from '../types/talk';

/**
 * Computes a fast, deterministic 64-bit FNV-1a hex digest for a string
 * without retaining large payloads in memory.
 */
export function hashStringFNV1a(input: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < input.length; i++) {
    const code = input.charCodeAt(i);
    h1 ^= code;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= code + i;
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  return `${(h1 >>> 0).toString(16).padStart(8, '0')}${(h2 >>> 0).toString(16).padStart(8, '0')}`;
}

export function hashAttachmentFingerprint(att: ChatAttachment): string {
  const dataLen = att.dataUrl ? att.dataUrl.length : 0;
  const dataSample =
    dataLen > 128
      ? `${att.dataUrl!.slice(0, 64)}:${att.dataUrl!.slice(-64)}`
      : att.dataUrl || '';
  const textLen = att.textContent ? att.textContent.length : 0;
  const textHash = att.textContent ? hashStringFNV1a(att.textContent) : '';
  return `${att.id}|${att.kind}|${att.mimeType}|${dataLen}:${hashStringFNV1a(dataSample)}|${textLen}:${textHash}`;
}

export function computeBaseContextSignature(params: {
  chatId: string;
  geminiModel: GeminiModel;
  systemPrompt: string;
  includedPackIds: string[];
  noteUpdatedAt: number;
  textbookUpdatedAt: number;
  savedQuestionsCount: number;
  selectedMessages: ChatMessage[];
  textbookImages: ChatAttachment[];
}): string {
  const msgFingerprints = params.selectedMessages.map((m) => {
    const attPrint = (m.attachments || []).map(hashAttachmentFingerprint).join(',');
    return `${m.id}:${m.role}:${m.content.length}:${hashStringFNV1a(m.content)}:${attPrint}`;
  });
  const imgFingerprints = params.textbookImages.map(hashAttachmentFingerprint);
  const raw = JSON.stringify({
    chatId: params.chatId,
    model: params.geminiModel,
    sysLen: params.systemPrompt.length,
    sysHash: hashStringFNV1a(params.systemPrompt),
    packIds: params.includedPackIds,
    noteUpdated: params.noteUpdatedAt,
    tbUpdated: params.textbookUpdatedAt,
    qCount: params.savedQuestionsCount,
    msgs: msgFingerprints,
    imgs: imgFingerprints,
  });
  return hashStringFNV1a(raw);
}

export function computeDraftSignature(params: {
  geminiModel: GeminiModel;
  draftText: string;
  draftAttachments: ChatAttachment[];
}): string {
  const raw = JSON.stringify({
    model: params.geminiModel,
    textLen: params.draftText.length,
    textHash: hashStringFNV1a(params.draftText),
    atts: params.draftAttachments.map(hashAttachmentFingerprint),
  });
  return hashStringFNV1a(raw);
}

/**
 * Bounded LRU cache storing lightweight metadata/numbers only.
 */
export class BoundedLruCache<V> {
  private readonly maxEntries: number;
  private readonly map = new Map<string, V>();

  constructor(maxEntries = 32) {
    this.maxEntries = Math.max(1, maxEntries);
  }

  get(key: string): V | undefined {
    const val = this.map.get(key);
    if (val === undefined) return undefined;
    // Refresh recency
    this.map.delete(key);
    this.map.set(key, val);
    return val;
  }

  set(key: string, value: V): void {
    if (this.map.has(key)) {
      this.map.delete(key);
    } else if (this.map.size >= this.maxEntries) {
      const oldestKey = this.map.keys().next().value;
      if (oldestKey !== undefined) {
        this.map.delete(oldestKey);
      }
    }
    this.map.set(key, value);
  }

  has(key: string): boolean {
    return this.map.has(key);
  }

  get size(): number {
    return this.map.size;
  }

  clear(): void {
    this.map.clear();
  }
}

export const clientTokenCountCache = new BoundedLruCache<number>(48);
