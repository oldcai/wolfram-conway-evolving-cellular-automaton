/**
 * Lightweight ambient Cloudflare Workers & Durable Objects (SQLite) type declarations
 * so football_sim stays zero-node_modules with `tsc --noEmit` passing cleanly.
 */

export interface CfSqlStorageCursor<T = Record<string, unknown>> {
  toArray(): T[];
  one?(): T;
}

export interface CfSqlStorage {
  exec<T = Record<string, unknown>>(query: string, ...bindings: unknown[]): CfSqlStorageCursor<T>;
}

export interface CfDurableObjectStorage {
  sql: CfSqlStorage;
}

export interface CfDurableObjectId {
  toString(): string;
}

export interface CfDurableObjectState {
  id: CfDurableObjectId;
  storage: CfDurableObjectStorage;
  blockConcurrencyWhile<T>(fn: () => Promise<T>): Promise<T>;
}

export interface CfDurableObjectStub {
  fetch(input: Request | string, init?: RequestInit): Promise<Response>;
}

export interface CfDurableObjectNamespace {
  idFromName(name: string): CfDurableObjectId;
  get(id: CfDurableObjectId): CfDurableObjectStub;
}

export interface CfFetcher {
  fetch(request: Request): Promise<Response>;
}

export interface CfExecutionContext {
  waitUntil(promise: Promise<unknown>): void;
  passThroughOnException(): void;
}

export interface WorkerEnv {
  LEAGUE_LADDER: CfDurableObjectNamespace;
  ASSETS?: CfFetcher;
}
