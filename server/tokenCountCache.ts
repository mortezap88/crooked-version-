import { createHash } from 'node:crypto';
import type { ChatAttachment, ChatMessage, GeminiModel } from '../src/types/talk.ts';

/**
 * Hashes a count-tokens payload incrementally using SHA-256 without storing
 * large message/image payloads in memory.
 */
export function hashCountTokensRequest(params: {
  model: GeminiModel;
  systemPrompt: string;
  messages: ChatMessage[];
  textbookImages: ChatAttachment[];
}): string {
  const hash = createHash('sha256');
  hash.update(params.model);
  hash.update('\0');
  hash.update(String(params.systemPrompt.length));
  hash.update(':');
  hash.update(params.systemPrompt);
  hash.update('\0M:');
  hash.update(String(params.messages.length));
  for (const m of params.messages) {
    hash.update('\0');
    hash.update(m.role || '');
    hash.update(':');
    hash.update(m.content || '');
    if (Array.isArray(m.attachments)) {
      for (const att of m.attachments) {
        hash.update('|A:');
        hash.update(att.kind || '');
        hash.update(':');
        hash.update(att.name || '');
        hash.update(':');
        hash.update(att.mimeType || '');
        hash.update(':');
        hash.update(att.textContent || '');
        hash.update(':');
        hash.update(att.dataUrl || '');
      }
    }
  }
  hash.update('\0T:');
  hash.update(String(params.textbookImages.length));
  for (const img of params.textbookImages) {
    hash.update('\0');
    hash.update(img.mimeType || '');
    hash.update(':');
    hash.update(img.caption || '');
    hash.update(':');
    hash.update(String(img.pageNumber ?? ''));
    hash.update(':');
    hash.update(img.dataUrl || '');
  }
  return hash.digest('hex');
}

export class ServerTokenCountCache {
  private readonly maxEntries: number;
  private readonly values = new Map<string, number>();
  private readonly inFlight = new Map<string, Promise<number>>();

  constructor(maxEntries = 64) {
    this.maxEntries = Math.max(1, maxEntries);
  }

  getCached(key: string): number | undefined {
    const hit = this.values.get(key);
    if (hit === undefined) return undefined;
    this.values.delete(key);
    this.values.set(key, hit);
    return hit;
  }

  setCached(key: string, totalTokens: number): void {
    if (this.values.has(key)) {
      this.values.delete(key);
    } else if (this.values.size >= this.maxEntries) {
      const oldest = this.values.keys().next().value;
      if (oldest !== undefined) {
        this.values.delete(oldest);
      }
    }
    this.values.set(key, totalTokens);
  }

  async resolve(key: string, compute: () => Promise<number>): Promise<number> {
    const cached = this.getCached(key);
    if (cached !== undefined) {
      return cached;
    }
    const pending = this.inFlight.get(key);
    if (pending) {
      return pending;
    }
    const promise = compute()
      .then((total) => {
        this.setCached(key, total);
        return total;
      })
      .finally(() => {
        this.inFlight.delete(key);
      });
    this.inFlight.set(key, promise);
    return promise;
  }

  get size(): number {
    return this.values.size;
  }
}

export const serverTokenCountCache = new ServerTokenCountCache(64);
