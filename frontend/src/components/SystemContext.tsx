import { createContext, useContext, useEffect, type ReactNode } from "react";
import { api } from "../lib/api";
import type { SystemStatus } from "../lib/types";
import { useApi } from "../lib/useApi";

type Ctx = { system: SystemStatus | null; error: Error | null; reload: () => void };
const SystemCtx = createContext<Ctx>({ system: null, error: null, reload: () => {} });

export function SystemProvider({ children }: { children: ReactNode }) {
  const { data, error, reload } = useApi(api.system);
  // Re-check health every 60 s so the status indicator recovers when the server comes back.
  useEffect(() => {
    const t = setInterval(() => reload(true), 60_000);
    return () => clearInterval(t);
  }, [reload]);
  return <SystemCtx.Provider value={{ system: data, error, reload: () => reload() }}>{children}</SystemCtx.Provider>;
}

export const useSystem = () => useContext(SystemCtx);
