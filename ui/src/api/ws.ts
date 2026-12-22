import type { WsEnvelope } from "../types/fit";
import { getTargetNodeId, LOCAL_NODE_ID, subscribeTargetNode } from "./client";

type Listener = (env: WsEnvelope) => void;
export type WsConnectionStatus = "disconnected" | "connecting" | "connected" | "error";

export interface WsStatusSnapshot {
  status: WsConnectionStatus;
  nodeId: string;
  lastCloseCode: number | null;
  lastCloseReason: string | null;
}

type StatusListener = (snapshot: WsStatusSnapshot) => void;

export function buildWsStreamUrl(path = "/ws/stream", nodeId?: string): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const cleanPath = path.startsWith("/") ? path : `/${path}`;
  const resolvedNode = (nodeId ?? getTargetNodeId()) || LOCAL_NODE_ID;
  const base = `${proto}//${window.location.host}${cleanPath}`;
  if (resolvedNode && resolvedNode !== LOCAL_NODE_ID) {
    // Only the non-secret opaque node ID is passed for local proxy routing;
    // authentication credentials are injected server-side via Authorization headers.
    const sep = base.includes("?") ? "&" : "?";
    return `${base}${sep}node=${encodeURIComponent(resolvedNode)}`;
  }
  return base;
}

export class FitWebSocketClient {
  private ws: WebSocket | null = null;
  private listeners = new Set<Listener>();
  private statusListeners = new Set<StatusListener>();
  private stopped = false;
  private reconnectTimer: number | null = null;
  private epoch = 0;
  private statusSnapshot: WsStatusSnapshot = {
    status: "disconnected",
    nodeId: LOCAL_NODE_ID,
    lastCloseCode: null,
    lastCloseReason: null
  };

  constructor() {
    subscribeTargetNode(() => {
      if (!this.stopped) {
        this.reconnect();
      }
    });
  }

  subscribe(fn: Listener): () => void {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  }

  subscribeStatus(fn: StatusListener): () => void {
    this.statusListeners.add(fn);
    fn(this.statusSnapshot);
    return () => {
      this.statusListeners.delete(fn);
    };
  }

  getStatus(): WsStatusSnapshot {
    return this.statusSnapshot;
  }

  private emitStatus(patch: Partial<WsStatusSnapshot>): void {
    this.statusSnapshot = { ...this.statusSnapshot, ...patch };
    for (const fn of this.statusListeners) {
      try {
        fn(this.statusSnapshot);
      } catch {
        // Ignore subscriber error
      }
    }
  }

  connect(): void {
    this.stopped = false;
    this.openSocket();
  }

  reconnect(): void {
    this.stopped = false;
    this.closeCurrentSocket();
    this.openSocket();
  }

  disconnect(): void {
    this.stopped = true;
    this.closeCurrentSocket();
    this.emitStatus({
      status: "disconnected",
      nodeId: getTargetNodeId(),
      lastCloseCode: null,
      lastCloseReason: null
    });
  }

  private closeCurrentSocket(): void {
    this.epoch += 1;
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      const old = this.ws;
      this.ws = null;
      old.onopen = null;
      old.onmessage = null;
      old.onclose = null;
      old.onerror = null;
      try {
        old.close();
      } catch {
        // Ignore close errors
      }
    }
  }

  private openSocket(): void {
    if (this.stopped || this.ws) return;
    const myEpoch = ++this.epoch;
    const nodeId = getTargetNodeId();
    const url = buildWsStreamUrl("/ws/stream", nodeId);
    this.emitStatus({
      status: "connecting",
      nodeId,
      lastCloseCode: null,
      lastCloseReason: null
    });

    const ws = new WebSocket(url);
    this.ws = ws;

    ws.onopen = () => {
      if (myEpoch !== this.epoch) return;
      this.emitStatus({
        status: "connected",
        nodeId,
        lastCloseCode: null,
        lastCloseReason: null
      });
    };

    ws.onmessage = (event) => {
      if (myEpoch !== this.epoch) return;
      try {
        const env = JSON.parse(event.data) as WsEnvelope;
        for (const fn of this.listeners) {
          fn(env);
        }
      } catch {
        // Ignore malformed frame
      }
    };

    ws.onclose = (event) => {
      if (myEpoch !== this.epoch) return;
      this.ws = null;
      const authFailed = event.code === 4401 || event.code === 4403;
      this.emitStatus({
        status: authFailed ? "error" : "disconnected",
        nodeId,
        lastCloseCode: event.code || null,
        lastCloseReason: event.reason || null
      });
      if (!this.stopped && !authFailed) {
        this.reconnectTimer = window.setTimeout(() => {
          this.reconnectTimer = null;
          if (!this.stopped && myEpoch === this.epoch) {
            this.openSocket();
          }
        }, 1800);
      }
    };

    ws.onerror = () => {
      if (myEpoch !== this.epoch) return;
      this.emitStatus({ status: "error", nodeId });
      try {
        ws.close();
      } catch {
        // Ignore
      }
    };
  }
}

export const fitWs = new FitWebSocketClient();
