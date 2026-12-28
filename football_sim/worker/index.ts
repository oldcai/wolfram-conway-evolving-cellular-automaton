/**
 * Cloudflare Worker entrypoint for `https://football.oldcai.com/` (`death-drive-football`).
 * - Routes `/api/health` and `/api/ladder/*` to the global SQLite Durable Object (`LeagueLadderDO`)
 * - Adds permissive CORS headers on `/api/*` so local `file://` & web clients both work seamlessly
 * - Serves static assets (`dist/`) via `env.ASSETS` for all non-`/api/*` routes
 */

import type { CfExecutionContext, WorkerEnv } from './cf_types';
import { LeagueLadderDO } from './league_do';

export { LeagueLadderDO };

const GLOBAL_LADDER_DO_NAME = 'global-ladder-v1';

const CORS_HEADERS: Record<string, string> = {
  'access-control-allow-origin': '*',
  'access-control-allow-methods': 'GET, POST, OPTIONS',
  'access-control-allow-headers': 'Content-Type',
};

function withCors(response: Response): Response {
  const headers = new Headers(response.headers);
  for (const [k, v] of Object.entries(CORS_HEADERS)) {
    headers.set(k, v);
  }
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

export default {
  async fetch(request: Request, env: WorkerEnv, _ctx?: CfExecutionContext): Promise<Response> {
    const url = new URL(request.url);

    if (url.pathname.startsWith('/api/')) {
      if (request.method === 'OPTIONS') {
        return new Response(null, { status: 204, headers: CORS_HEADERS });
      }

      if (url.pathname === '/api/health' && request.method === 'GET') {
        return withCors(
          new Response(
            JSON.stringify({
              ok: true,
              service: 'death-drive-football',
              ladderVersion: 2,
              timestamp: new Date().toISOString(),
            }),
            {
              status: 200,
              headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' },
            }
          )
        );
      }

      if (url.pathname.startsWith('/api/ladder/')) {
        try {
          const id = env.LEAGUE_LADDER.idFromName(GLOBAL_LADDER_DO_NAME);
          const stub = env.LEAGUE_LADDER.get(id);
          const resp = await stub.fetch(request);
          return withCors(resp);
        } catch (err) {
          const message = err instanceof Error ? err.message : 'Internal ladder error';
          return withCors(
            new Response(JSON.stringify({ ok: false, error: message }), {
              status: 500,
              headers: { 'content-type': 'application/json; charset=utf-8' },
            })
          );
        }
      }

      return withCors(
        new Response(JSON.stringify({ ok: false, error: `Unknown API route: ${url.pathname}` }), {
          status: 404,
          headers: { 'content-type': 'application/json; charset=utf-8' },
        })
      );
    }

    if (env.ASSETS) {
      return env.ASSETS.fetch(request);
    }

    return new Response('Static assets binding unavailable', { status: 404 });
  },
};
