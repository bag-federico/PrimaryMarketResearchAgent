/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** WebSocket base URL, e.g. ws://127.0.0.1:8000 — bypasses Vite 6.x proxy */
  readonly VITE_WS_BASE?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
