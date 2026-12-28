/**
 * Production static bundle builder for Cloudflare Worker Static Assets (`football_sim/dist/`).
 * 1. Bundles `web/app.ts` -> `web/bundle.js` (classic IIFE, minified, `file://`-safe)
 * 2. Copies ONLY production runtime assets into clean `dist/`:
 *    - index.html, styles.css, bundle.js
 *    - audio/{kickoff_whistle,fulltime_whistle,goal_roar,ball_kick,gk_save,crowd_ambience}.mp3
 */

import { copyFileSync, mkdirSync, rmSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';

const ROOT_DIR = resolve(import.meta.dir, '..');
const WEB_DIR = join(ROOT_DIR, 'web');
const DIST_DIR = join(ROOT_DIR, 'dist');
const DIST_AUDIO_DIR = join(DIST_DIR, 'audio');

const STATIC_ROOT_FILES = ['index.html', 'styles.css', 'bundle.js'] as const;
const AUDIO_FILES = [
  'kickoff_whistle.mp3',
  'fulltime_whistle.mp3',
  'goal_roar.mp3',
  'ball_kick.mp3',
  'gk_save.mp3',
  'crowd_ambience.mp3',
] as const;

async function main(): Promise<void> {
  // 1) Rebuild classic IIFE minified browser bundle via Bun.build
  const bunRuntime = (globalThis as { Bun?: { build: (opts: Record<string, unknown>) => Promise<{ success: boolean; logs: unknown[] }> } }).Bun;
  if (!bunRuntime) {
    throw new Error('scripts/build_dist.ts must be executed with Bun (`bun run scripts/build_dist.ts`)');
  }

  const buildRes = await bunRuntime.build({
    entrypoints: [join(WEB_DIR, 'app.ts')],
    outdir: WEB_DIR,
    naming: 'bundle.js',
    target: 'browser',
    format: 'iife',
    minify: true,
  });

  if (!buildRes.success) {
    console.error('Bun build failed:', buildRes.logs);
    process.exit(1);
  }

  // 2) Recreate clean dist/ with ONLY production static assets
  rmSync(DIST_DIR, { recursive: true, force: true });
  mkdirSync(DIST_AUDIO_DIR, { recursive: true });

  let totalBytes = 0;
  const manifest: string[] = [];

  for (const file of STATIC_ROOT_FILES) {
    const src = join(WEB_DIR, file);
    const dst = join(DIST_DIR, file);
    copyFileSync(src, dst);
    const size = statSync(dst).size;
    totalBytes += size;
    manifest.push(`  ${file.padEnd(28)} ${(size / 1024).toFixed(1)} KB`);
  }

  for (const file of AUDIO_FILES) {
    const src = join(WEB_DIR, 'audio', file);
    const dst = join(DIST_AUDIO_DIR, file);
    copyFileSync(src, dst);
    const size = statSync(dst).size;
    totalBytes += size;
    manifest.push(`  ${`audio/${file}`.padEnd(28)} ${(size / 1024).toFixed(1)} KB`);
  }

  console.log(`[build_dist] Built clean production dist/ (${manifest.length} files, ${(totalBytes / 1024).toFixed(1)} KB):`);
  console.log(manifest.join('\n'));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
