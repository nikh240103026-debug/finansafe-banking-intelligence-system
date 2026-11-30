import { Info, UserRound } from "lucide-react";
import type { Assessment } from "../lib/types";
import { fmtDateTime, fmtMoney, fmtPct, fmtRatio, titleCase } from "../lib/format";
import { Card, CardHeader, KeyValue, cx } from "./ui";
import { DECISION_META, DecisionBadge, RiskMeter, riskTone } from "./status";

function DecisionBanner({ a }: { a: Assessment }) {
  const m = DECISION_META[a.status];
  const overridden = a.final_decision != null;
  return (
    <Card className={cx("overflow-hidden")}>
      <div className="h-1" style={{ background: m.color }} aria-hidden />
      <div className="p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <m.Icon className={cx("size-8", m.ink)} aria-hidden />
            <div>
              <p className="text-xs font-medium text-ink-2">{overridden ? "Final decision (underwriter)" : "Recommendation"}</p>
              <p className={cx("text-2xl font-semibold tracking-tight", m.ink)}>{m.label}</p>
            </div>
          </div>
          {overridden && (
            <div className="text-right text-xs text-ink-2">
              <p>Model recommended</p>
              <div className="mt-1">
                <DecisionBadge decision={a.recommendation} />
              </div>
            </div>
          )}
        </div>
        {a.reason && <p className="mt-4 text-sm leading-relaxed text-ink">{a.reason}</p>}
        {overridden && a.reviewer_note && (
          <div className="mt-4 rounded-lg bg-page p-3 text-sm">
            <p className="text-xs font-medium text-ink-2">Underwriter note · {a.reviewed_at ? fmtDateTime(a.reviewed_at) : ""}</p>
            <p className="mt-1 whitespace-pre-wrap text-ink">{a.reviewer_note}</p>
          </div>
        )}
      </div>
    </Card>
  );
}

function ScoreCard({ title, value, display, label, caption, children }: {
  title: string;
  value: number;
  display: string;
  label: string;
  caption: string;
  children?: React.ReactNode;
}) {
  const t = riskTone(label);
  return (
    <Card className="p-5">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium text-ink-2">{title}</p>
          <p className="mt-1 text-3xl font-semibold tracking-tight text-ink">{display}</p>
        </div>
        <span className={cx("rounded-full px-2 py-0.5 text-xs font-medium", t.ink)} style={{ background: `color-mix(in srgb, ${t.bar} 14%, white)` }}>
          {t.text} risk
        </span>
      </div>
      <div className="mt-4">
        <RiskMeter value={value} label={label} name={title} />
        <div className="tabular relative mt-1.5 h-4 text-[11px] text-ink-3" aria-hidden>
          <span className="absolute left-0">0</span>
          <span className="absolute left-[30%] -translate-x-1/2">30</span>
          <span className="absolute left-[60%] -translate-x-1/2">60</span>
          <span className="absolute right-0">100</span>
        </div>
      </div>
      <p className="mt-3 text-xs text-ink-2">{caption}</p>
      {children}
    </Card>
  );
}

export default function AssessmentReport({ a }: { a: Assessment }) {
  const factors = a.behavioral_factors;
  const rawPoints = factors?.reduce((s, f) => s + f.points, 0) ?? 0;

  return (
    <div className="space-y-4">
      <DecisionBanner a={a} />

      <div className="grid gap-4 md:grid-cols-2">
        <ScoreCard
          title="Default probability"
          value={a.default_score}
          display={fmtPct(a.default_score, 1)}
          label={a.default_label}
          caption="Random-forest estimate of the chance this applicant defaults within two years."
        />
        <ScoreCard
          title="Behavioral risk score"
          value={a.behavioral_score}
          display={`${a.behavioral_score}/100`}
          label={a.behavioral_label}
          caption="Rule-based score from debt load, utilization, payment history, dependents and loan size."
        >
          {factors ? (
            factors.length ? (
              <ul className="mt-4 divide-y divide-line border-t border-line text-sm">
                {factors.map((f) => (
                  <li key={f.factor} className="flex items-start justify-between gap-3 py-2">
                    <div className="min-w-0">
                      <p className="text-ink">{f.factor}</p>
                      <p className="text-xs text-ink-3">{f.detail}</p>
                    </div>
                    <span className="tabular shrink-0 font-medium text-ink">+{f.points}</span>
                  </li>
                ))}
                {rawPoints > 100 && (
                  <li className="py-2 text-xs text-ink-2">Total {rawPoints} points, capped at 100.</li>
                )}
              </ul>
            ) : (
              <p className="mt-4 border-t border-line pt-3 text-sm text-ink-2">No risk factors triggered.</p>
            )
          ) : (
            <p className="mt-4 flex items-center gap-1.5 border-t border-line pt-3 text-xs text-ink-3">
              <Info className="size-3.5" aria-hidden /> Factor breakdown unavailable for records imported from the legacy CSV log.
            </p>
          )}
        </ScoreCard>
      </div>

      <Card>
        <CardHeader
          title={
            <span className="flex items-center gap-2">
              <UserRound className="size-4 text-ink-3" aria-hidden /> {titleCase(a.name)}
            </span>
          }
          subtitle={`Application #${a.id} · ${fmtDateTime(a.created_at)}`}
          action={<span className="rounded-full bg-brand-50 px-2.5 py-1 text-xs font-medium text-brand-700">{a.segment}</span>}
        />
        <div className="grid gap-x-8 px-5 py-2 sm:grid-cols-2">
          <dl className="divide-y divide-line">
            <KeyValue label="Loan requested" value={fmtMoney(a.loan_amount)} />
            <KeyValue
              label="Loan-to-income"
              value={
                <span className={cx(a.loan_to_income != null && a.loan_to_income > 5 && "text-bad-ink")}>{fmtRatio(a.loan_to_income)}</span>
              }
            />
            <KeyValue label="Monthly income" value={fmtMoney(a.monthly_income)} />
            <KeyValue label="Annual income" value={fmtMoney(a.annual_income)} />
            <KeyValue label="Age" value={a.age} />
            <KeyValue label="Dependents" value={a.dependents} />
            <KeyValue label="Spending score" value={`${a.spending_score}/100`} />
          </dl>
          <dl className="divide-y divide-line">
            <KeyValue label="Debt ratio" value={fmtPct(a.debt_ratio * 100)} />
            <KeyValue label="Credit utilization" value={fmtPct(a.utilization * 100)} />
            <KeyValue label="Open credit lines" value={a.credit_lines} />
            <KeyValue label="Real-estate loans" value={a.real_estate_loans} />
            <KeyValue label="Late 30–59 days" value={a.late_30_59} />
            <KeyValue label="Late 60–89 days" value={a.late_60_89} />
            <KeyValue label="Late 90+ days" value={a.late_90} />
          </dl>
        </div>
      </Card>
    </div>
  );
}
