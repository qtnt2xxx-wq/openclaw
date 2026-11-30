import { createHash } from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import type { OpenClawConfig } from "openclaw/plugin-sdk/config-contracts";
import { truncateUtf16Safe } from "openclaw/plugin-sdk/memory-core-host-engine-foundation";
import {
  loadMemorySessionMetadataBatchAsync,
  sessionPathForFile,
  statSessionEntry,
  streamSessionEntry,
  type SessionEntryPage,
  type SessionTranscriptCorpusEntry,
} from "openclaw/plugin-sdk/memory-core-host-engine-sessions";
import type { MemorySearchResult } from "openclaw/plugin-sdk/memory-core-host-runtime-files";
import {
  formatMemoryDreamingDay,
  resolveMemoryDreamingWorkspaces,
} from "openclaw/plugin-sdk/memory-core-host-status";
import {
  appendRegularFile,
  assertNoSymlinkParentsSync,
  root,
} from "openclaw/plugin-sdk/security-runtime";
import {
  asNullableRecord,
  normalizeTrimmedStringList,
  uniqueStrings,
} from "openclaw/plugin-sdk/string-coerce-runtime";
import {
  SESSION_INGESTION_MAX_TRACKED_MESSAGES_PER_SESSION,
  type SessionIngestionFileState,
} from "./dreaming-ingestion-state.js";
import { normalizeMemoryCoreWorkspaceKey } from "./dreaming-state.js";
import { captureMemoryMutationAuthority } from "./memory-mutation-authority.js";
import { getMemoryWorkspaceMaintenance } from "./memory-workspace-files.js";

export const SESSION_CORPUS_RELATIVE_DIR = path.join("memory", ".dreams", "session-corpus");
export const SESSION_INGESTION_SCORE = 0.58;
export const SESSION_INGESTION_MAX_MESSAGES_PER_SWEEP = 240;
const SESSION_INGESTION_MAX_MESSAGES_PER_FILE = 80;
const SESSION_INGESTION_MIN_MESSAGES_PER_FILE = 12;
const SESSION_INGESTION_MIN_SNIPPET_CHARS = 12;
const SESSION_INGESTION_MAX_SNIPPET_CHARS = 280;
const SESSION_INGESTION_MAX_TRACKED_SCOPES = 2048;
type BuildSessionEntryOptions = NonNullable<Parameters<typeof streamSessionEntry>[1]>;

export type SessionEntryOrigin = {
  agentId: string;
  sessionId: string;
  sessionKey?: string;
};

export type SessionAdmissionPolicy = {
  hookExternalContentSources: string[];
  channels: string[];
  chatTypes: string[];
};

export type SessionIngestionMessage = {
  day: string;
  snippet: string;
  rendered: string;
  provenance: NonNullable<MemorySearchResult["provenance"]>;
  sessionOrigin?: SessionEntryOrigin;
};

export type SessionIngestionSource = {
  agentId: string;
  absolutePath: string;
  foreign: boolean;
  contentRevision?: string;
  sessionPath: string;
  stateKey: string;
  scope: string;
  releaseScope?: string;
  buildOptions: BuildSessionEntryOptions;
  sessionOrigin?: SessionEntryOrigin;
};

export type SessionIngestionCandidate = SessionIngestionMessage & {
  contentIndex: number;
  releaseHash?: string;
  hash: string;
  lineNumber: number;
  scope: string;
  stateKey: string;
};

export type TrackedSessionOffset = { contentIndex: number; releaseHash?: string };
export type RecoveredSessionEntry = { contentIndex: number; backfillOwned: boolean };

type SessionIngestionScan = {
  status: "absent" | "excluded" | "unavailable" | "unchanged" | "scanned";
  candidates: SessionIngestionCandidate[];
  fileState?: SessionIngestionFileState;
  progressBlockIndex?: number;
  trackedOffsets?: Map<string, TrackedSessionOffset>;
  legacyEntries?: Map<string, RecoveredSessionEntry>;
  scannedEndIndex: number;
};

type DayDisposition = "include" | "skip" | "block";

export function resolveSessionAgentsForWorkspace(params: {
  cfg: OpenClawConfig;
  workspaceDir: string;
}): string[] {
  const { cfg, workspaceDir } = params;
  const target = normalizeMemoryCoreWorkspaceKey(workspaceDir);
  const workspaces = resolveMemoryDreamingWorkspaces(cfg);
  const match = workspaces.find(
    (entry) => normalizeMemoryCoreWorkspaceKey(entry.workspaceDir) === target,
  );
  if (!match) {
    return [];
  }
  return uniqueStrings(match.agentIds.filter((agentId) => agentId.trim().length > 0)).toSorted();
}

export function resolveSessionIngestionFileCap(sourceCount: number): number {
  return Math.min(
    SESSION_INGESTION_MAX_MESSAGES_PER_FILE,
    Math.max(
      SESSION_INGESTION_MIN_MESSAGES_PER_FILE,
      Math.ceil(SESSION_INGESTION_MAX_MESSAGES_PER_SWEEP / Math.max(1, sourceCount)),
    ),
  );
}

function buildSessionScope(agentId: string, sessionId: string): string {
  return `${agentId}:${sessionId}`;
}

function sessionPathFromCorpus(entry: SessionTranscriptCorpusEntry): string {
  return entry.transcriptSource === "sqlite"
    ? path.join("sessions", entry.agentId, entry.sessionId).replace(/\\/g, "/")
    : sessionPathForFile(entry.sessionFile);
}

export function sessionIngestionSourceFromCorpus(
  entry: SessionTranscriptCorpusEntry,
  purpose: "dreaming" | "backfill",
): SessionIngestionSource | null {
  const sessionPath = sessionPathFromCorpus(entry);
  if (
    entry.sessionKind !== "interactive" ||
    (purpose === "dreaming"
      ? entry.artifactKind !== "active-session" ||
        /\.checkpoint\..+\.jsonl$/i.test(path.basename(entry.sessionFile))
      : entry.generatedByDreamingNarrative || entry.generatedByCronRun)
  ) {
    return null;
  }
  const canonical =
    entry.transcriptSource === "sqlite" || entry.artifactKind === "archive-artifact";
  const legacyScope = buildSessionScope(entry.agentId, entry.sessionId);
  const scope = canonical
    ? buildSessionScope(entry.agentId, path.posix.join("sessions", entry.agentId, entry.sessionId))
    : legacyScope;
  return {
    agentId: entry.agentId,
    absolutePath: entry.sessionFile,
    foreign: false,
    contentRevision: entry.contentRevision,
    sessionPath,
    stateKey: `${entry.agentId}:${sessionPath}`,
    scope,
    sessionOrigin: {
      agentId: entry.agentId,
      sessionId: entry.sessionId,
      ...(entry.sessionKey ? { sessionKey: entry.sessionKey } : {}),
    },
    ...(entry.artifactKind === "archive-artifact" ? { releaseScope: legacyScope } : {}),
    buildOptions: {
      sessionKind: "interactive",
      ...(entry.transcriptSource === "sqlite"
        ? { agentId: entry.agentId, sessionId: entry.sessionId }
        : {}),
      ...(entry.sessionKey ? { sessionKey: entry.sessionKey } : {}),
      ...(entry.storePath ? { storePath: entry.storePath } : {}),
      ...(entry.updatedAtMs !== undefined ? { updatedAtMs: entry.updatedAtMs } : {}),
      ...(entry.generatedByDreamingNarrative ? { generatedByDreamingNarrative: true } : {}),
      ...(entry.generatedByCronRun ? { generatedByCronRun: true } : {}),
    },
  };
}

export function resolveAdmissionPolicy(
  pluginConfig?: Record<string, unknown>,
): SessionAdmissionPolicy | undefined {
  const exclusions = asNullableRecord(
    asNullableRecord(pluginConfig?.memoryPolicy)?.excludeSessions,
  );
  if (!exclusions) {
    return undefined;
  }
  const policy = {
    hookExternalContentSources: normalizeTrimmedStringList(exclusions.hookExternalContentSources),
    channels: normalizeTrimmedStringList(exclusions.channels),
    chatTypes: normalizeTrimmedStringList(exclusions.chatTypes),
  };
  return Object.values(policy).some((entries) => entries.length > 0) ? policy : undefined;
}

export async function sessionExclusionReasons(
  sources: readonly SessionIngestionSource[],
  policy: SessionAdmissionPolicy | undefined,
  forgottenSessionIds: ReadonlySet<string>,
): Promise<ReadonlyMap<SessionIngestionSource, string>> {
  const reasons = new Map<SessionIngestionSource, string>();
  const scopes = new Map<
    string,
    {
      agentId: string;
      storePath?: string;
      sessions: Array<{ source: SessionIngestionSource; sessionId: string; sessionKey?: string }>;
    }
  >();
  for (const source of sources) {
    if (!source.sessionOrigin) {
      continue;
    }
    const { agentId, sessionId, sessionKey } = source.sessionOrigin;
    if (forgottenSessionIds.has(sessionId)) {
      reasons.set(source, "forgotten");
      continue;
    }
    if (!policy) {
      continue;
    }
    const storePath = source.buildOptions.storePath;
    const key = JSON.stringify([agentId, storePath]);
    const scope = scopes.get(key);
    const session = { source, sessionId, sessionKey };
    if (scope) {
      scope.sessions.push(session);
    } else {
      scopes.set(key, { agentId, storePath, sessions: [session] });
    }
  }
  if (!policy) {
    return reasons;
  }
  // Resolve each store as one batch before applying its exclusion policy.
  for (const scope of scopes.values()) {
    const metadata = new Map(
      (
        await loadMemorySessionMetadataBatchAsync({
          agentId: scope.agentId,
          storePath: scope.storePath,
          sessions: scope.sessions.map(({ sessionId, sessionKey }) => ({ sessionId, sessionKey })),
        })
      ).map((entry) => [entry.sessionId, entry]),
    );
    for (const { source, sessionId, sessionKey } of scope.sessions) {
      const entry = metadata.get(sessionId);
      if (!entry || (sessionKey !== undefined && entry.sessionKey !== sessionKey)) {
        continue;
      }
      const reason =
        entry.hookExternalContentSource &&
        policy.hookExternalContentSources.includes(entry.hookExternalContentSource)
          ? `hookExternalContentSource:${entry.hookExternalContentSource}`
          : entry.channel && policy.channels.includes(entry.channel)
            ? `channel:${entry.channel}`
            : entry.chatType && policy.chatTypes.includes(entry.chatType)
              ? `chatType:${entry.chatType}`
              : undefined;
      if (reason) {
        reasons.set(source, reason);
      }
    }
  }
  return reasons;
}

export function sessionIngestionStateKeyFromCorpus(entry: SessionTranscriptCorpusEntry): string {
  return `${entry.agentId}:${sessionPathFromCorpus(entry)}`;
}

export function foreignSessionIngestionSource(
  agentId: string,
  archiveFile: string,
): SessionIngestionSource {
  const absolutePath = path.resolve(archiveFile);
  const normalizedPath = absolutePath.replaceAll("\\", "/");
  return {
    agentId,
    absolutePath,
    foreign: true,
    sessionPath: sessionPathForFile(absolutePath),
    stateKey: `session-backfill:${normalizedPath}`,
    scope: `archive:${agentId}:${normalizedPath}`,
    buildOptions: { sessionKind: "interactive" },
  };
}

function normalizeSessionCorpusSnippet(value: string): string {
  return truncateUtf16Safe(value.replace(/\s+/g, " ").trim(), SESSION_INGESTION_MAX_SNIPPET_CHARS);
}

function hashSessionMessageId(value: string): string {
  return createHash("sha1").update(value).digest("hex");
}

async function statSessionSource(source: SessionIngestionSource) {
  if (source.buildOptions.agentId && source.buildOptions.storePath) {
    try {
      const stat = await statSessionEntry(source.absolutePath, source.buildOptions);
      return stat
        ? {
            mtimeMs: Math.floor(Math.max(0, stat.revisionMs ?? stat.mtimeMs)),
            size: Math.floor(stat.size),
          }
        : null;
    } catch {
      return undefined;
    }
  }
  const stat = await fs.stat(source.absolutePath).catch((error: unknown) => {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") {
      return null;
    }
    throw error;
  });
  return stat
    ? { mtimeMs: Math.floor(Math.max(0, stat.mtimeMs)), size: Math.floor(stat.size) }
    : null;
}

export async function scanSessionIngestionSource(params: {
  source: SessionIngestionSource;
  previous?: SessionIngestionFileState;
  seenMessages: Record<string, string[]>;
  timezone?: string;
  maxCandidates?: number;
  verifyContent?: boolean;
  releaseAliases?: boolean;
  readBackfillPositions?: () => Promise<
    ReadonlyMap<string, readonly { stateKey: string; contentIndex: number }[]>
  >;
  acceptProvenance?: (provenance: SessionIngestionMessage["provenance"]) => boolean;
  classifyDay: (day: string) => DayDisposition;
}): Promise<SessionIngestionScan> {
  const emptyScan = (
    status: SessionIngestionScan["status"],
    fileState?: SessionIngestionFileState,
  ): SessionIngestionScan => ({
    status,
    candidates: [],
    ...(fileState ? { fileState } : {}),
    scannedEndIndex: fileState?.lastContentLine ?? 0,
  });
  const fingerprint = await statSessionSource(params.source);
  if (fingerprint === null) {
    return emptyScan("absent");
  }
  // Live sweeps keep their metadata fast path. It never updates the witness;
  // backfill independently verifies the full export even if stat is unchanged.
  if (
    !params.verifyContent &&
    fingerprint &&
    params.previous?.mtimeMs === fingerprint.mtimeMs &&
    params.previous.size === fingerprint.size &&
    params.previous.contentHash.length > 0 &&
    params.previous.lastContentLine >= params.previous.lineCount
  ) {
    return emptyScan("unchanged", params.previous);
  }
  const previous = params.previous?.contentHash ? params.previous : undefined;
  const startIndex = previous?.lastContentLine ?? 0;
  const first = await scanSessionEntryLines(params, startIndex, previous);
  if (!first) {
    // Tolerant readers collapse transient failures to null. The stat boundary
    // above owns absence, so retain any prior checkpoint here.
    return emptyScan("unavailable", params.previous);
  }
  const { summary } = first;
  const fileFingerprint = {
    mtimeMs: Math.floor(Math.max(0, summary.revisionMs ?? summary.mtimeMs)),
    size: Math.floor(Math.max(0, summary.size)),
  };
  const terminalState = {
    ...fileFingerprint,
    contentHash: summary.hash.trim(),
    ...(first.entryIdsHash ? { entryIdsHash: first.entryIdsHash } : {}),
    lineCount: summary.lineCount,
    lastContentLine: summary.lineCount,
  };
  if (summary.generatedByDreamingNarrative || summary.generatedByCronRun) {
    return emptyScan("excluded", terminalState);
  }
  const sameSnapshot =
    previous !== undefined &&
    previous.lineCount === summary.lineCount &&
    previous.contentHash === summary.hash &&
    previous.mtimeMs === fileFingerprint.mtimeMs &&
    previous.size === fileFingerprint.size;
  const renderedPrefixMatches =
    previous !== undefined &&
    (summary.lineCount === previous.lineCount ? summary.hash : summary.prefixHash) ===
      previous.contentHash;
  // Resume through live-owned lines even after cache eviction, but never treat
  // equal rendered text in a replacement database as the old entry identity.
  const prefixMatches =
    renderedPrefixMatches &&
    (previous.entryIdsHash
      ? previous.entryIdsHash ===
        (summary.lineCount === previous.lineCount ? first.entryIdsHash : first.prefixEntryIdsHash)
      : sameSnapshot || params.source.foreign);
  // A digest proves continuity, not who owned older receipts. A live sweep may
  // have saved it without ever reading the release's backfill journal.
  const legacyEntries =
    prefixMatches && (sameSnapshot || previous?.entryIdsHash) ? first.legacyEntries : undefined;
  if (
    sameSnapshot &&
    prefixMatches &&
    previous.lastContentLine >= summary.lineCount &&
    !legacyEntries?.size &&
    first.entryIdsHash === previous.entryIdsHash
  ) {
    return emptyScan("unchanged", previous);
  }
  let scan = first;
  if (!prefixMatches && startIndex > 0 && summary.lineCount > 0) {
    const rescan = await scanSessionEntryLines(params, 0);
    // A transcript that changed between both reads retries from its checkpoint next sweep.
    if (
      !rescan ||
      rescan.summary.hash !== summary.hash ||
      rescan.entryIdsHash !== first.entryIdsHash
    ) {
      return emptyScan("unavailable", params.previous);
    }
    scan = rescan;
  }
  return {
    status: "scanned",
    candidates: scan.candidates,
    fileState: { ...terminalState, lastContentLine: scan.scannedEndIndex },
    ...(scan.progressBlockIndex !== undefined
      ? { progressBlockIndex: scan.progressBlockIndex }
      : {}),
    trackedOffsets: scan.trackedOffsets,
    legacyEntries,
    scannedEndIndex: scan.scannedEndIndex,
  };
}

/** Streams one export, collecting candidates from `startIndex`, with no transcript text retained. */
async function scanSessionEntryLines(
  params: Parameters<typeof scanSessionIngestionSource>[0],
  startIndex: number,
  previous?: SessionIngestionFileState,
) {
  const storedHashes = new Set(params.seenMessages[params.source.scope] ?? []);
  const releasedScope = params.source.releaseScope ?? params.source.scope;
  const releasedHashes =
    releasedScope === params.source.scope
      ? storedHashes
      : new Set(params.seenMessages[releasedScope] ?? []);
  const start = () => ({
    ids: params.source.foreign ? undefined : createHash("sha256"),
    prefixEntryIdsHash: undefined as string | undefined,
    seen: new Set<string>(),
    legacyEntries: new Map<string, RecoveredSessionEntry>(),
    liveMatches: new Map<string, string | null>(),
    lastSourceLine: -1,
    part: 0,
    candidates: new Array<SessionIngestionCandidate>(),
    trackedOffsets: new Map<string, TrackedSessionOffset>(),
    progressBlockIndex: undefined as number | undefined,
    scannedEndIndex: startIndex,
  });
  let state = start();
  const recoverLegacy = previous && params.readBackfillPositions !== undefined;
  let positions: Awaited<ReturnType<NonNullable<typeof params.readBackfillPositions>>> | undefined;
  const scanLine = (index: number, page: SessionEntryPage, offset: number) => {
    const entryId = page.entryIds?.[offset];
    if (state.ids) {
      // JSON frames null/missing IDs and escapes embedded newlines. Cover every exported
      // line, even when date selection or a cap leaves the consumption cursor behind.
      state.ids.update(JSON.stringify(entryId ?? null) + "\n");
      if (index + 1 === previous?.lineCount) {
        state.prefixEntryIdsHash = state.ids.copy().digest("base64url");
      }
    }
    const lineNumber = page.lineMap[offset] ?? index + 1;
    state.part = state.lastSourceLine === lineNumber ? state.part + 1 : 0;
    state.lastSourceLine = lineNumber;
    const checkLegacy = recoverLegacy && index < previous.lineCount;
    if (index < startIndex && !checkLegacy) {
      return;
    }
    if (params.maxCandidates !== undefined && state.candidates.length >= params.maxCandidates) {
      return;
    }
    // Lines arrive in order; candidates stop at the first line after the cap.
    state.scannedEndIndex = Math.max(state.scannedEndIndex, index + 1);
    const line = page.lines[offset] ?? "";
    const snippet = normalizeSessionCorpusSnippet(line);
    if (snippet.length < SESSION_INGESTION_MIN_SNIPPET_CHARS) {
      return;
    }
    const timestampMs = page.messageTimestampsMs[offset] ?? 0;
    const parsedProvenance = page.lineProvenance[offset]!;
    // Foreign JSONL is caller-controlled; only canonical stores authenticate provenance.
    const provenance = params.source.foreign
      ? { ...parsedProvenance, originClass: "untrusted" as const }
      : parsedProvenance;
    if (params.acceptProvenance && !params.acceptProvenance(provenance)) {
      return;
    }
    const hash = hashSessionMessageId(
      JSON.stringify(
        entryId
          ? [params.source.scope, entryId, state.part, line]
          : [params.source.stateKey, lineNumber, state.part, line],
      ),
    );
    const basis = timestampMs > 0 ? `ts:${Math.floor(timestampMs)}` : `line:${lineNumber}`;
    const releaseHash =
      params.releaseAliases || checkLegacy
        ? hashSessionMessageId(`${releasedScope}\n${basis}\n${snippet}`)
        : undefined;
    if (checkLegacy && positions && releaseHash && !storedHashes.has(hash)) {
      const journal = positions.get(releaseHash);
      if (
        journal?.some(
          (receipt) =>
            receipt.stateKey === params.source.stateKey && receipt.contentIndex === index,
        )
      ) {
        state.legacyEntries.set(hash, { contentIndex: index, backfillOwned: true });
      } else if (
        !journal &&
        params.source.buildOptions.sessionId &&
        releasedHashes.has(releaseHash)
      ) {
        // A live-only receipt has no exact offset. Use its verified prefix only if
        // this source has a single possible position, never an arriving sibling.
        const prior = state.liveMatches.get(releaseHash);
        if (prior) {
          state.legacyEntries.delete(prior);
        }
        if (prior === undefined && index < startIndex) {
          state.legacyEntries.set(hash, { contentIndex: index, backfillOwned: false });
          state.liveMatches.set(releaseHash, hash);
        } else {
          state.liveMatches.set(releaseHash, null);
        }
      }
    }
    if (index < startIndex) {
      return;
    }
    // Date limits defer unstaged entries, not ones that a completed apply already owns.
    if (storedHashes.has(hash) || positions?.has(hash)) {
      if (!state.trackedOffsets.has(hash)) {
        state.trackedOffsets.set(hash, { contentIndex: index, releaseHash });
      }
      return;
    }
    // Rendered provenance already falls back to the export's activity time.
    const day = formatMemoryDreamingDay(timestampMs || provenance.observedAt, params.timezone);
    const disposition = params.classifyDay(day);
    if (disposition !== "include") {
      if (disposition === "block") {
        state.progressBlockIndex ??= index;
      }
      return;
    }
    if (state.seen.has(hash)) {
      return;
    }
    state.candidates.push({
      contentIndex: index,
      ...(releaseHash ? { releaseHash } : {}),
      day,
      hash,
      lineNumber,
      provenance,
      rendered: truncateUtf16Safe(
        `[${params.source.agentId}/${params.source.sessionPath}#L${lineNumber}] ${snippet}`,
        SESSION_INGESTION_MAX_SNIPPET_CHARS + 64,
      ),
      scope: params.source.scope,
      stateKey: params.source.stateKey,
      snippet,
      ...(params.source.sessionOrigin ? { sessionOrigin: params.source.sessionOrigin } : {}),
    });
    state.seen.add(hash);
  };
  const summary = await streamSessionEntry(
    params.source.absolutePath,
    { ...params.source.buildOptions, includeEntryIds: true },
    {
      ...(previous ? { prefixLineCount: previous.lineCount } : {}),
      async onPage(page) {
        if (recoverLegacy || page.startLine + page.lines.length > startIndex) {
          positions ??= await params.readBackfillPositions?.();
        }
        for (let offset = 0; offset < page.lines.length; offset++) {
          scanLine(page.startLine + offset, page, offset);
        }
      },
      onReset() {
        state = start();
      },
    },
  );
  if (!summary) {
    return null;
  }
  // A checkpoint beyond the export's end scanned nothing and clamps to its line count.
  state.scannedEndIndex = Math.min(state.scannedEndIndex, summary.lineCount);
  return { summary, ...state, entryIdsHash: state.ids?.digest("base64url") };
}

export function mergeTrackedMessageHashes(existing: string[], additions: string[]): string[] {
  const merged = [...new Set([...existing, ...additions])];
  return merged.slice(-SESSION_INGESTION_MAX_TRACKED_MESSAGES_PER_SESSION);
}

export function trimTrackedSessionScopes(seenMessages: Record<string, string[]>) {
  const keep = new Set(
    Object.keys(seenMessages).toSorted().slice(-SESSION_INGESTION_MAX_TRACKED_SCOPES),
  );
  return Object.fromEntries(Object.entries(seenMessages).filter(([scope]) => keep.has(scope)));
}

export async function appendSessionCorpusLines(params: {
  workspaceDir: string;
  day: string;
  lines: SessionIngestionMessage[];
}): Promise<Array<MemorySearchResult & { sessionOrigin?: SessionEntryOrigin }>> {
  if (params.lines.length === 0) {
    return [];
  }
  const relativePath = path.posix.join("memory", ".dreams", "session-corpus", `${params.day}.txt`);
  const absolutePath = path.join(
    params.workspaceDir,
    SESSION_CORPUS_RELATIVE_DIR,
    `${params.day}.txt`,
  );
  const content = `${params.lines.map((entry) => entry.rendered).join("\n")}\n`;
  const files = getMemoryWorkspaceMaintenance(params.workspaceDir);
  const assertCurrent = captureMemoryMutationAuthority();
  assertCurrent?.();
  const existingLines = files
    ? await files.appendCorpus(absolutePath, content, assertCurrent)
    : await appendSessionCorpusText(absolutePath, content);
  return params.lines.map((entry, index) => ({
    path: relativePath,
    startLine: existingLines + index + 1,
    endLine: existingLines + index + 1,
    score: SESSION_INGESTION_SCORE,
    snippet: entry.snippet,
    source: "memory",
    provenance: entry.provenance,
    ...(entry.sessionOrigin ? { sessionOrigin: entry.sessionOrigin } : {}),
  }));
}

/** Native file append; session admission and checkpoints stay with the caller. */
export async function appendSessionCorpusText(filePath: string, content: string): Promise<number> {
  const assertCurrent = captureMemoryMutationAuthority();
  assertCurrent?.();
  await fs.mkdir(path.dirname(filePath), { recursive: true });
  const existing = await fs.readFile(filePath, "utf-8").catch((error: unknown) => {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") {
      return "";
    }
    throw error;
  });
  const normalized = existing.replace(/\r\n/g, "\n");
  const existingLines = normalized
    ? (normalized.endsWith("\n") ? normalized.slice(0, -1) : normalized).split("\n").length
    : 0;
  if (assertCurrent) {
    const assertAppendCurrent = () => {
      assertCurrent();
      assertNoSymlinkParentsSync({
        rootDir: path.parse(path.resolve(filePath)).root,
        targetPath: path.dirname(filePath),
        allowMissing: false,
        allowRootChildSymlink: true,
        requireDirectories: true,
        messagePrefix: "Refusing to append under",
      });
    };
    assertAppendCurrent();
    const directory = await root(path.dirname(filePath), {
      hardlinks: "reject",
      symlinks: "reject",
      mode: 0o600,
      assertBeforeMutation: assertAppendCurrent,
    });
    await directory.append(path.basename(filePath), content, {
      assertBeforeMutation: assertAppendCurrent,
      durable: false,
    });
  } else {
    await appendRegularFile({ filePath, content, rejectSymlinkParents: true });
  }
  return existingLines;
}
