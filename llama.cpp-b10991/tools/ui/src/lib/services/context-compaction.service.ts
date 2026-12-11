/**
 * ContextCompactionService - automatic context compaction (Build 40)
 *
 * When a conversation has used 95% of the model context window, the older half
 * of the history is condensed into one structured summary by the model itself
 * and the recent turns are kept verbatim. The full history stays in the
 * database and in the chat view; only what is sent to the server changes.
 *
 * The compaction record (summary + cut-off message id) is persisted per
 * conversation in localStorage, so a reload keeps the compacted view.
 */

import { API_CHAT, STORAGE_APP_NAME } from '$lib/constants';
import { MessageRole } from '$lib/enums';
import { t, tVar } from '$lib/i18n';
import type { ApiChatMessageContentPart, ApiChatMessageData, DatabaseMessage } from '$lib/types';
import { getJsonHeaders } from '$lib/utils/api-headers';
import { toast } from 'svelte-sonner';

const COMPACTION_STORAGE_KEY_PREFIX = `${STORAGE_APP_NAME}.contextCompaction.`;

/** compact when this share of the context window is in use */
export const COMPACTION_TRIGGER_RATIO = 0.95;
/** tokens of recent history kept verbatim (Pi-style keepRecentTokens) */
const KEEP_RECENT_MIN_TOKENS = 256;
const KEEP_RECENT_MAX_TOKENS = 20000;
const SUMMARY_MAX_TOKENS = 1024;
const MESSAGE_CHAR_LIMIT = 6000;
const TOAST_ID = 'context-compaction';

const SUMMARY_HEADER =
	'[Summary of the earlier conversation - older messages were compressed automatically to save context]';

const SUMMARY_SYSTEM_PROMPT =
	'You compress conversation context. Summarize the transcript below so that another ' +
	'assistant can continue the work without the original messages. Keep every fact that ' +
	'matters: the user goal and preferences, constraints, decisions and their reasons, ' +
	'file paths, commands, code identifiers, tool results, errors, the current state and ' +
	'open questions. Be dense and factual, drop small talk and repetition, never invent ' +
	'anything. Reply with the summary only, without a preamble.';

interface CompactionRecord {
	/** id of the newest message folded into the summary */
	cutoffId: string;
	summary: string;
	/** how many times this conversation has been compacted */
	count: number;
	savedTokens: number;
	updatedAt: number;
}

type CompactableMessage = {
	role: string;
	content: unknown;
	id?: string;
};

export class ContextCompactionService {
	// ---------------------------------------------------------------------
	// persistence
	// ---------------------------------------------------------------------

	private static recordKey(convId: string): string {
		return COMPACTION_STORAGE_KEY_PREFIX + convId;
	}

	static getRecord(convId: string): CompactionRecord | null {
		if (!convId || typeof localStorage === 'undefined') return null;

		try {
			const raw = localStorage.getItem(ContextCompactionService.recordKey(convId));

			if (!raw) return null;

			const parsed = JSON.parse(raw) as Partial<CompactionRecord>;

			if (!parsed || typeof parsed.summary !== 'string' || !parsed.summary.trim()) return null;
			if (typeof parsed.cutoffId !== 'string' || !parsed.cutoffId) return null;

			return {
				count: parsed.count ?? 0,
				cutoffId: parsed.cutoffId,
				savedTokens: parsed.savedTokens ?? 0,
				summary: parsed.summary,
				updatedAt: parsed.updatedAt ?? 0
			};
		} catch {
			return null;
		}
	}

	static saveRecord(convId: string, record: CompactionRecord): void {
		if (!convId || typeof localStorage === 'undefined') return;

		try {
			localStorage.setItem(ContextCompactionService.recordKey(convId), JSON.stringify(record));
		} catch (error) {
			console.warn('[ContextCompaction] failed to persist the summary:', error);
		}
	}

	static clearRecord(convId: string): void {
		if (!convId || typeof localStorage === 'undefined') return;

		try {
			localStorage.removeItem(ContextCompactionService.recordKey(convId));
		} catch {
			/* ignore */
		}
	}

	// ---------------------------------------------------------------------
	// request shaping
	// ---------------------------------------------------------------------

	/**
	 * Replaces the already summarized part of the history with one summary
	 * message. Messages without an id (already API-shaped) and histories whose
	 * cut-off message is gone are returned untouched.
	 */
	static apply<T extends CompactableMessage>(convId: string, messages: T[]): (T | ApiChatMessageData)[] {
		const record = ContextCompactionService.getRecord(convId);

		if (!record) return messages;

		if (!messages.some((msg) => typeof msg?.id === 'string')) return messages;

		const cutoffIdx = messages.findIndex((msg) => msg?.id === record.cutoffId);

		if (cutoffIdx < 0) {
			ContextCompactionService.clearRecord(convId);

			return messages;
		}

		const systemMessages = messages
			.slice(0, cutoffIdx + 1)
			.filter((msg) => msg.role === MessageRole.SYSTEM);
		const recent = messages.slice(cutoffIdx + 1);
		const summaryMessage: ApiChatMessageData = {
			content: `${SUMMARY_HEADER}\n\n${record.summary}`,
			role: MessageRole.USER
		};

		return [...systemMessages, summaryMessage, ...recent];
	}

	// ---------------------------------------------------------------------
	// automatic compaction
	// ---------------------------------------------------------------------

	/**
	 * Compacts the conversation when its last request used at least 95% of the
	 * context window. Returns true when a new summary was written.
	 */
	static async maybeCompact(
		convId: string,
		messages: DatabaseMessage[],
		model: string | null | undefined,
		totalContext: number
	): Promise<boolean> {
		if (!convId || !totalContext || totalContext <= 0 || messages.length < 4) return false;

		const used = ContextCompactionService.lastUsage(messages);

		if (used < totalContext * COMPACTION_TRIGGER_RATIO) return false;

		const record = ContextCompactionService.getRecord(convId);
		const effective = ContextCompactionService.apply(convId, messages) as (DatabaseMessage &
			CompactableMessage)[];
		const firstIdx = effective.findIndex((msg) => msg.role !== MessageRole.SYSTEM);

		if (firstIdx < 0) return false;

		const keepRecent = Math.min(
			KEEP_RECENT_MAX_TOKENS,
			Math.max(KEEP_RECENT_MIN_TOKENS, Math.floor(totalContext * 0.25))
		);

		let cutoff = effective.length;
		let kept = 0;

		while (cutoff > firstIdx) {
			const tokens = ContextCompactionService.roughTokens(
				ContextCompactionService.messageText(effective[cutoff - 1])
			);

			if (kept + tokens > keepRecent && effective.length - cutoff >= 2) break;

			kept += tokens;
			cutoff--;
		}

		// the kept window starts at a user turn, never in the middle of a tool exchange
		while (cutoff > firstIdx && effective[cutoff]?.role !== MessageRole.USER) cutoff--;

		if (cutoff <= firstIdx + 1) return false;

		const older = effective.slice(firstIdx, cutoff);
		const cutoffId = older[older.length - 1]?.id;

		if (!cutoffId) return false;

		toast.loading(t('Compressing context...'), { duration: Infinity, id: TOAST_ID });

		try {
			const summary = await ContextCompactionService.summarizeMessages(older, model, totalContext);

			if (!summary) throw new Error('empty summary');

			const count = (record?.count ?? 0) + 1;
			const preview: ApiChatMessageData[] = [
				...effective.slice(0, firstIdx),
				{ content: `${SUMMARY_HEADER}\n\n${summary}`, role: MessageRole.USER },
				...effective.slice(cutoff)
			];
			const after = await ContextCompactionService.countTokens(
				preview
					.map((msg) => `${msg.role}: ${ContextCompactionService.messageText(msg)}`)
					.join('\n\n')
			);
			const savedTokens = Math.max(0, used - after);

			ContextCompactionService.saveRecord(convId, {
				count,
				cutoffId,
				savedTokens,
				summary,
				updatedAt: Date.now()
			});

			toast.success(tVar('Done, compressed {n} tokens', { n: savedTokens }), {
				description: tVar('This conversation has been compacted {m} times', { m: count }),
				id: TOAST_ID
			});

			return true;
		} catch (error) {
			console.warn('[ContextCompaction] compaction failed:', error);
			toast.error(t('Context compaction failed'), { id: TOAST_ID });

			return false;
		}
	}

	// ---------------------------------------------------------------------
	// helpers
	// ---------------------------------------------------------------------

	/** tokens in context after the last generation (prompt + cache + output) */
	private static lastUsage(messages: DatabaseMessage[]): number {
		for (let i = messages.length - 1; i >= 0; i--) {
			const timings = messages[i]?.timings;

			if (!timings) continue;

			return (timings.prompt_n ?? 0) + (timings.cache_n ?? 0) + (timings.predicted_n ?? 0);
		}

		return 0;
	}

	private static messageText(msg: { content?: unknown } | undefined): string {
		const content = msg?.content;

		if (typeof content === 'string') return content;

		if (Array.isArray(content)) {
			return (content as ApiChatMessageContentPart[])
				.filter((part) => typeof part?.text === 'string')
				.map((part) => part.text ?? '')
				.join('');
		}

		return '';
	}

	private static roughTokens(text: string): number {
		return Math.ceil(text.length / 4);
	}

	private static clampMessageText(text: string, limit = MESSAGE_CHAR_LIMIT): string {
		return text.length > limit ? `${text.slice(0, limit)}\n[...truncated...]` : text;
	}

	// exact count through /tokenize, rough estimate when the endpoint is unavailable
	private static async countTokens(text: string): Promise<number> {
		if (!text) return 0;

		try {
			const resp = await fetch('./tokenize', {
				body: JSON.stringify({ content: text }),
				headers: getJsonHeaders(),
				method: 'POST'
			});

			if (resp.ok) {
				const data = (await resp.json()) as { tokens?: unknown };

				if (Array.isArray(data?.tokens)) return data.tokens.length;
			}
		} catch {
			/* fall through to the estimate */
		}

		return ContextCompactionService.roughTokens(text);
	}

	private static async summarize(
		text: string,
		model: string | null | undefined,
		maxTokens: number
	): Promise<string> {
		const body: Record<string, unknown> = {
			max_tokens: maxTokens,
			messages: [
				{ content: SUMMARY_SYSTEM_PROMPT, role: MessageRole.SYSTEM },
				{ content: text, role: MessageRole.USER }
			],
			stream: false,
			temperature: 0
		};

		if (model) body.model = model;

		const resp = await fetch(API_CHAT.COMPLETIONS, {
			body: JSON.stringify(body),
			headers: getJsonHeaders(),
			method: 'POST'
		});

		if (!resp.ok) {
			throw new Error(`summarization request failed with HTTP ${resp.status}`);
		}

		const data = (await resp.json()) as {
			choices?: { message?: { content?: unknown } }[];
		};
		const content = data?.choices?.[0]?.message?.content;

		if (typeof content !== 'string' || !content.trim()) {
			throw new Error('the model returned an empty summary');
		}

		return content.trim();
	}

	/** map-reduce the older messages into a single summary that fits the window */
	private static async summarizeMessages(
		older: CompactableMessage[],
		model: string | null | undefined,
		totalContext: number
	): Promise<string> {
		const chunkBudget = Math.max(256, Math.floor(totalContext / 2) - 256);
		const maxTokens = Math.max(128, Math.min(SUMMARY_MAX_TOKENS, Math.floor(totalContext / 8)));
		const textLimit = Math.max(512, Math.min(MESSAGE_CHAR_LIMIT, chunkBudget * 4));
		const chunks: string[] = [];
		let chunk = '';
		let chunkTokens = 0;

		for (const msg of older) {
			const text = ContextCompactionService.clampMessageText(
				ContextCompactionService.messageText(msg),
				textLimit
			);

			if (!text) continue;

			const line = `${msg.role}: ${text}\n\n`;
			const tokens = ContextCompactionService.roughTokens(line);

			if (chunk && chunkTokens + tokens > chunkBudget) {
				chunks.push(chunk);
				chunk = '';
				chunkTokens = 0;
			}

			chunk += line;
			chunkTokens += tokens;
		}

		if (chunk) chunks.push(chunk);

		let summaries: string[] = [];

		for (const part of chunks) {
			summaries.push(await ContextCompactionService.summarize(part, model, maxTokens));
		}

		while (summaries.length > 1) {
			const merged: string[] = [];

			for (let i = 0; i < summaries.length; i += 2) {
				if (i + 1 < summaries.length) {
					merged.push(
						await ContextCompactionService.summarize(
							`${summaries[i]}\n\n${summaries[i + 1]}`,
							model,
							maxTokens
						)
					);
				} else {
					merged.push(summaries[i]);
				}
			}

			summaries = merged;
		}

		return summaries[0] ?? '';
	}
}
