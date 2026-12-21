// Shots taken after the maps were last saved must be noticed when a project is opened.
import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Project, type CaptureRecord } from "./src/project.ts";

const root = mkdtempSync(join(tmpdir(), "world-scan-test-"));
const previousRoot = process.env.WORLD_SCAN_ROOT;
process.env.WORLD_SCAN_ROOT = root;
afterAll(() => {
  if (previousRoot === undefined) delete process.env.WORLD_SCAN_ROOT;
  else process.env.WORLD_SCAN_ROOT = previousRoot;
  rmSync(root, { recursive: true, force: true });
});

const shot = (id: number) => ({ id, station: 1 }) as CaptureRecord;
const savedList = (slug: string) => join(root, slug, ".world-scan", "maps.json");

async function scan(slug: string, shots: number): Promise<Project> {
  const project = Project.create(slug);
  for (let id = 1; id <= shots; id++) project.state.captures.push(shot(id));
  project.saveState();
  await project.saveMaps();
  return project;
}

test("shots taken since the maps were saved are found, and only those", async () => {
  const project = await scan("later-shots", 3);
  expect(Project.open("later-shots").stale).toBe(false);
  project.state.captures.push(shot(4), shot(5));
  project.saveState();
  const reopened = Project.open("later-shots");
  expect(reopened.stale).toBe(true);
  expect(reopened.missing.map((c) => c.id)).toEqual([4, 5]);
});

test("maps holding deleted shots, or only half replaced, are rebuilt in full", async () => {
  const project = await scan("deleted-shot", 3);
  project.state.captures.splice(1, 1);
  project.saveState();
  const deleted = Project.open("deleted-shot");
  expect([deleted.stale, deleted.missing.length]).toEqual([true, 0]);

  await scan("half-saved", 3);
  writeFileSync(savedList("half-saved"), JSON.stringify({ shots: null }));
  const half = Project.open("half-saved");
  expect([half.stale, half.missing.length]).toEqual([true, 0]);
});

test("a scan from before the list was kept opens as it is, and is tracked from then on", async () => {
  await scan("older", 2);
  rmSync(savedList("older"));
  const project = Project.open("older");
  expect(project.stale).toBe(false);
  project.state.captures.push(shot(3));
  project.saveState();
  expect(Project.open("older").missing.map((c) => c.id)).toEqual([3]);
});
