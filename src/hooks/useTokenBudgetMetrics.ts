import { useEffect, useMemo, useRef, useState } from 'react';
import { talkApi } from '../api/talkClient';
import type {
  ChatAttachment,
  ChatMemory,
  ChatMessage,
  GeminiModel,
  NoteData,
  StoredQuestion,
  TextbookData,
  TokenUsageSnapshot,
} from '../types/talk';
import {
  computeNextRequestTokenBreakdown,
  GEMINI_CONTEXT_WINDOW_TOKENS,
} from '../utils/memoryEngine';
import {
  clientTokenCountCache,
  computeBaseContextSignature,
  computeDraftSignature,
} from '../utils/tokenBudgetCache';

export interface TokenBudgetMetrics {
  displayTotalTokens: number;
  maxTokens: number;
  usagePct: number;
  isSyncingTokens: boolean;
  isExactCount: boolean;
  effectiveDraftTokens: number;
  tokenBreakdown: ReturnType<typeof computeNextRequestTokenBreakdown>;
  lastReplyUsage: TokenUsageSnapshot | null;
  webSearchArmed: boolean;
}

export function useTokenBudgetMetrics(params: {
  chatId: string;
  messages: ChatMessage[];
  savedQuestions: StoredQuestion[];
  note: NoteData;
  memory: ChatMemory;
  textbook: TextbookData;
  geminiModel: GeminiModel;
  draftText: string;
  draftAttachments: ChatAttachment[];
  webSearchArmed: boolean;
}): TokenBudgetMetrics {
  const {
    chatId,
    messages,
    savedQuestions,
    note,
    memory,
    textbook,
    geminiModel,
    draftText,
    draftAttachments,
    webSearchArmed,
  } = params;

  const [exactBaseTokens, setExactBaseTokens] = useState<number | null>(null);
  const [exactDraftTokens, setExactDraftTokens] = useState<number | null>(null);
  const [isSyncingTokens, setIsSyncingTokens] = useState(false);

  const tokenBreakdown = useMemo(
    () =>
      computeNextRequestTokenBreakdown({
        memory,
        note,
        textbook,
        questions: savedQuestions,
        messages,
        draftText,
        draftAttachments,
      }),
    [memory, note, textbook, savedQuestions, messages, draftText, draftAttachments]
  );

  const breakdownRef = useRef(tokenBreakdown);
  breakdownRef.current = tokenBreakdown;

  const lastReplyUsage = useMemo(() => {
    for (let i = messages.length - 1; i >= 0; i--) {
      const m = messages[i];
      if (m.role === 'assistant' && !m.memoryStage && m.tokenUsage) {
        return m.tokenUsage;
      }
    }
    return null;
  }, [messages]);

  const baseContextSignature = useMemo(
    () =>
      computeBaseContextSignature({
        chatId,
        geminiModel,
        systemPrompt: tokenBreakdown.assembledBase.systemPrompt,
        includedPackIds: tokenBreakdown.assembledBase.includedPackIds,
        noteUpdatedAt: note.updatedAt,
        textbookUpdatedAt: textbook.updatedAt,
        savedQuestionsCount: savedQuestions.length,
        selectedMessages: tokenBreakdown.assembledBase.selectedMessages,
        textbookImages: tokenBreakdown.assembledBase.textbookImagesForLatestUser,
      }),
    [
      chatId,
      geminiModel,
      tokenBreakdown.assembledBase.systemPrompt,
      tokenBreakdown.assembledBase.includedPackIds,
      note.updatedAt,
      textbook.updatedAt,
      savedQuestions.length,
      tokenBreakdown.assembledBase.selectedMessages,
      tokenBreakdown.assembledBase.textbookImagesForLatestUser,
    ]
  );

  useEffect(() => {
    if (!chatId) {
      setExactBaseTokens(null);
      setIsSyncingTokens(false);
      return;
    }

    const cacheKey = `base:${baseContextSignature}`;
    const cached = clientTokenCountCache.get(cacheKey);
    if (cached !== undefined) {
      setExactBaseTokens(cached);
      setIsSyncingTokens(false);
      return;
    }

    let cancelled = false;
    const controller = new AbortController();
    setExactBaseTokens(null);

    const timer = setTimeout(async () => {
      const latestBase = breakdownRef.current.assembledBase;
      setIsSyncingTokens(true);
      try {
        const res = await talkApi.countTokens(
          {
            systemPrompt: latestBase.systemPrompt,
            messages: latestBase.selectedMessages,
            textbookImages: latestBase.textbookImagesForLatestUser,
          },
          { signal: controller.signal }
        );
        if (!cancelled) {
          clientTokenCountCache.set(cacheKey, res.totalTokens);
          setExactBaseTokens(res.totalTokens);
        }
      } catch {
        // Fallback smoothly to live local breakdown estimate
      } finally {
        if (!cancelled) setIsSyncingTokens(false);
      }
    }, 450);

    return () => {
      cancelled = true;
      clearTimeout(timer);
      controller.abort();
    };
  }, [baseContextSignature, chatId]);

  const draftSignature = useMemo(
    () =>
      computeDraftSignature({
        geminiModel,
        draftText,
        draftAttachments,
      }),
    [geminiModel, draftText, draftAttachments]
  );

  useEffect(() => {
    const draftMsg = breakdownRef.current.draftMessage;
    if (!draftMsg) {
      setExactDraftTokens(0);
      return;
    }

    const cacheKey = `draft:${draftSignature}`;
    const cached = clientTokenCountCache.get(cacheKey);
    if (cached !== undefined) {
      setExactDraftTokens(cached);
      return;
    }

    let cancelled = false;
    const controller = new AbortController();
    setExactDraftTokens(null);

    const timer = setTimeout(async () => {
      const latestDraft = breakdownRef.current.draftMessage;
      if (!latestDraft) return;
      try {
        const res = await talkApi.countTokens(
          {
            systemPrompt: '',
            messages: [latestDraft],
            textbookImages: [],
          },
          { signal: controller.signal }
        );
        if (!cancelled) {
          clientTokenCountCache.set(cacheKey, res.totalTokens);
          setExactDraftTokens(res.totalTokens);
        }
      } catch {
        // Fallback smoothly to local estimate
      }
    }, 550);

    return () => {
      cancelled = true;
      clearTimeout(timer);
      controller.abort();
    };
  }, [draftSignature]);

  const effectiveBaseTokens = exactBaseTokens ?? tokenBreakdown.estimatedBaseTokens;
  const effectiveDraftTokens = exactDraftTokens ?? tokenBreakdown.estimatedDraftTokens;
  const displayTotalTokens = effectiveBaseTokens + effectiveDraftTokens;
  const isExactCount = exactBaseTokens !== null && exactDraftTokens !== null;
  const usagePct = Math.min(100, (displayTotalTokens / GEMINI_CONTEXT_WINDOW_TOKENS) * 100);

  return {
    displayTotalTokens,
    maxTokens: GEMINI_CONTEXT_WINDOW_TOKENS,
    usagePct,
    isSyncingTokens,
    isExactCount,
    effectiveDraftTokens,
    tokenBreakdown,
    lastReplyUsage,
    webSearchArmed,
  };
}
