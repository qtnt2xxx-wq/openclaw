import fs from "node:fs/promises";
import path from "node:path";
import { resolveMemoryLightDreamingConfig } from "openclaw/plugin-sdk/memory-core-host-status";
import {
  captureRuntimeConfigAsyncReader,
  clearConfigCache,
  clearRuntimeConfigSnapshot,
} from "openclaw/plugin-sdk/runtime-config-snapshot";
import { appendSessionTranscriptMessagesByIdentity } from "openclaw/plugin-sdk/session-transcript-runtime";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ingestDreamingPhaseSignals } from "./dreaming-phases.js";
import { readBackfillPositions } from "./session-backfill-lifecycle.js";
import { runSessionBackfill } from "./session-backfill.js";
import { seedCanonicalTranscript } from "./session-ingestion.test-support.js";
import { createMemoryCoreTestHarness, dreamingTestState } from "./test-helpers.js";

const harness = createMemoryCoreTestHarness();
const key = "main:sessions/main/s";
let workspaceDir: string;
beforeEach(async () => {
  workspaceDir = await harness.createTempWorkspace("backfill-append-");
  vi.stubEnv("OPENCLAW_STATE_DIR", path.join(workspaceDir, "state"));
  vi.stubEnv("OPENCLAW_CONFIG_PATH", path.join(workspaceDir, "openclaw.json"));
  await captureRuntimeConfigAsyncReader()();
});
afterEach(() => {
  vi.unstubAllEnvs();
  clearRuntimeConfigSnapshot();
  clearConfigCache();
});

const apply = (from?: string) =>
  runSessionBackfill({ agentId: "main", workspaceDir, timezone: "UTC", apply: true, from });
const state = () => dreamingTestState.readSessionIngestionState(workspaceDir);
const ownerMessage = (content: string, timestamp = "2026-02-01T10:00:00.000Z") => ({
  role: "user" as const,
  content,
  timestamp,
  owner: true,
});

describe("backfill after a SQLite append", () => {
  it("keeps the consumed prefix across a date-filtered append", async () => {
    await seedCanonicalTranscript("s", [
      ownerMessage("Keep the January pressure reading.", "2026-01-15T12:00:00.000Z"),
    ]);
    expect((await apply()).candidateCount).toBe(1);
    expect((await state()).files[key]).toMatchObject({ lineCount: 1, lastContentLine: 1 });
    await seedCanonicalTranscript("s", [ownerMessage("Keep the February pressure reading.")]);
    expect((await apply("2026-02-01")).candidateCount).toBe(1);
    expect((await state()).files[key]).toMatchObject({ lineCount: 2, lastContentLine: 2 });
  });

  it("does not replay or adopt an evicted live turn after an ordinary append", async () => {
    const first = ownerMessage("Leave the live-only pressure reading in place.");
    const session = await seedCanonicalTranscript("s", [first]);
    const cfg = { agents: { defaults: { workspace: workspaceDir }, entries: { main: {} } } };
    await ingestDreamingPhaseSignals({
      cfg,
      workspaceDir,
      config: resolveMemoryLightDreamingConfig({ cfg }),
      nowMs: Date.parse(first.timestamp),
      logger: console,
    });
    const corpus = async () =>
      (
        await fs.readFile(
          path.join(workspaceDir, "memory/.dreams/session-corpus/2026-02-01.txt"),
          "utf8",
        )
      )
        .trimEnd()
        .split("\n");
    const [liveHash] = (await state()).seenMessages[key]!;
    expect(liveHash).toBeTypeOf("string");
    expect(await corpus()).toEqual([expect.stringContaining(first.content)]);

    // The bulk writer assigns distinct IDs; one repeated claim keeps promotion work bounded.
    const filler = {
      role: "assistant",
      content: "Check the reference pressure.",
      timestamp: first.timestamp,
    };
    await appendSessionTranscriptMessagesByIdentity({
      ...session,
      messages: Array.from({ length: 4096 }, () => ({ message: filler })),
    });
    expect((await apply()).candidateCount).toBe(4096);
    const evicted = (await state()).seenMessages[key];
    expect(evicted).toHaveLength(4096);
    expect(evicted).not.toContain(liveHash);
    expect((await readBackfillPositions(workspaceDir)).has(liveHash!)).toBe(false);

    const next = ownerMessage("Record the replacement pressure valve.");
    await seedCanonicalTranscript("s", [next]);
    expect.soft((await apply()).candidateCount).toBe(1);
    const lines = await corpus();
    expect.soft(lines.filter((line) => line.endsWith(first.content))).toHaveLength(1);
    expect.soft(lines.slice(4097)).toEqual([`[main/sessions/main/s#L4099] User: ${next.content}`]);
    expect.soft((await readBackfillPositions(workspaceDir)).has(liveHash!)).toBe(false);
    expect((await apply()).candidateCount).toBe(0);
  });
});
