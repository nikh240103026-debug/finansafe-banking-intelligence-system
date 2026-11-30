import { CheckCircle2, Clock, ShieldAlert, ShieldCheck, XCircle } from "lucide-react";
import type { Decision } from "../lib/types";
import { cx } from "./ui";

export const DECISION_META: Record<Decision, { label: string; color: string; ink: string; bg: string; Icon: typeof CheckCircle2 }> = {
  APPROVED: { label: "Approved", color: "#0aac23", ink: "text-good-ink", bg: "bg-good-bg", Icon: CheckCircle2 },
  REVIEW: { label: "Needs review", color: "#fbb315", ink: "text-warn-ink", bg: "bg-warn-bg", Icon: Clock },
  REJECTED: { label: "Rejected", color: "#dc3c3d", ink: "text-bad-ink", bg: "bg-bad-bg", Icon: XCircle },
};

export const DECISION_ORDER: Decision[] = ["APPROVED", "REVIEW", "REJECTED"];

export function DecisionBadge({ decision, size = "sm" }: { decision: Decision; size?: "sm" | "lg" }) {
  const m = DECISION_META[decision] ?? DECISION_META.REVIEW;
  return (
    <span
      className={cx(
        "inline-flex items-center gap-1 rounded-full font-medium whitespace-nowrap",
        m.bg,
        m.ink,
        size === "lg" ? "px-3 py-1 text-sm" : "px-2 py-0.5 text-xs",
      )}
    >
      <m.Icon className={size === "lg" ? "size-4" : "size-3.5"} aria-hidden />
      {m.label}
    </span>
  );
}

export function riskTone(label: string) {
  if (label === "HIGH RISK") return { ink: "text-bad-ink", bar: "#dc3c3d", text: "High" };
  if (label === "MEDIUM RISK") return { ink: "text-warn-ink", bar: "#fbb315", text: "Medium" };
  return { ink: "text-good-ink", bar: "#0aac23", text: "Low" };
}

export function scoreLabel(score: number) {
  return score >= 60 ? "HIGH RISK" : score >= 30 ? "MEDIUM RISK" : "LOW RISK";
}

export function RiskPill({ label }: { label: string }) {
  const t = riskTone(label);
  return (
    <span className={cx("inline-flex items-center gap-1.5 text-xs font-medium whitespace-nowrap", t.ink)}>
      <span className="size-2 rounded-full" style={{ background: t.bar }} aria-hidden />
      {t.text}
    </span>
  );
}

/** Horizontal meter: the fill carries severity; ticks mark the 30 / 60 thresholds. */
export function RiskMeter({ value, label, name }: { value: number; label: string; name: string }) {
  const t = riskTone(label);
  const pct = Math.max(0, Math.min(100, value));
  return (
    <div
      className="relative h-2.5 w-full rounded-full bg-[#eceef1]"
      role="meter"
      aria-label={name}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={value}
    >
      <div className="h-full rounded-full transition-[width] duration-700" style={{ width: `${Math.max(pct, 1)}%`, background: t.bar }} />
      {[30, 60].map((tick) => (
        <span key={tick} className="absolute -top-1 h-[18px] w-0.5 rounded bg-surface" style={{ left: `${tick}%` }} aria-hidden />
      ))}
    </div>
  );
}

export function FraudVerdict({ predicted }: { predicted: 0 | 1 }) {
  return predicted === 1 ? (
    <span className="inline-flex items-center gap-1 rounded-full bg-bad-bg px-2 py-0.5 text-xs font-medium whitespace-nowrap text-bad-ink">
      <ShieldAlert className="size-3.5" aria-hidden /> Blocked
    </span>
  ) : (
    <span className="inline-flex items-center gap-1 rounded-full bg-good-bg px-2 py-0.5 text-xs font-medium whitespace-nowrap text-good-ink">
      <ShieldCheck className="size-3.5" aria-hidden /> Cleared
    </span>
  );
}
