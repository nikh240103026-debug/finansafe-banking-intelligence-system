import type { Assessment, AssessmentInput, Screening, ScreeningTotals, SystemStatus } from "./types";

export class ApiError extends Error {
  status: number;
  fields: Record<string, string>;
  constructor(message: string, status: number, fields: Record<string, string> = {}) {
    super(message);
    this.status = status;
    this.fields = fields;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    });
  } catch {
    throw new ApiError("Cannot reach the FinanSafe server. Check that it is running.", 0);
  }
  if (res.status === 204) return undefined as T;
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    throw new ApiError(body?.error ?? `Request failed (${res.status})`, res.status, body?.fields ?? {});
  }
  return body as T;
}

export const api = {
  system: () => request<SystemStatus>("/api/system"),
  listAssessments: () => request<Assessment[]>("/api/assessments"),
  getAssessment: (id: number | string) => request<Assessment>(`/api/assessments/${id}`),
  createAssessment: (input: AssessmentInput) =>
    request<Assessment>("/api/assessments", { method: "POST", body: JSON.stringify(input) }),
  reviewAssessment: (id: number, final_decision: "APPROVED" | "REJECTED", reviewer_note: string) =>
    request<Assessment>(`/api/assessments/${id}/review`, {
      method: "PATCH",
      body: JSON.stringify({ final_decision, reviewer_note }),
    }),
  exportUrl: "/api/assessments/export.csv",
  screen: (type: "fraud" | "legit" | "random") =>
    request<Screening>("/api/fraud/screen", { method: "POST", body: JSON.stringify({ type }) }),
  listScreenings: (limit = 200) =>
    request<{ items: Screening[]; totals: ScreeningTotals }>(`/api/fraud/screenings?limit=${limit}`),
  clearScreenings: () => request<void>("/api/fraud/screenings", { method: "DELETE" }),
};
