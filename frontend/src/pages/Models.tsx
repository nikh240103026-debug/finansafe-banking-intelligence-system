import { AlertTriangle, CheckCircle2, Clock, Database, RefreshCw } from "lucide-react";
import type { ModelInfo } from "../lib/types";
import { Button, Card, CardHeader, ErrorState, PageHeader, Spinner } from "../components/ui";
import { DecisionBadge } from "../components/status";
import { useSystem } from "../components/SystemContext";
import { CHART } from "../components/charts";

// Mirrors get_loan_recommendation() and calculate_behavioral_risk() in app.py.
const POLICY = [
  { when: "Loan-to-income above 5×", then: "REJECTED" },
  { when: "Default probability above 70%", then: "REJECTED" },
  { when: "Behavioral score ≥ 60 and default probability above 40%", then: "REJECTED" },
  { when: "Default < 20%, behavioral < 30, Premium or Careful Spender segment, LTI ≤ 3×", then: "APPROVED" },
  { when: "Default < 30%, behavioral < 30, LTI ≤ 3×", then: "APPROVED" },
  { when: "Default < 40%, behavioral < 40, Premium / Careful / Middle segment, LTI ≤ 2×", then: "APPROVED" },
  { when: "Default < 50% and behavioral < 60", then: "REVIEW" },
  { when: "Anything else", then: "REJECTED" },
] as const;

const BEHAVIORAL = [
  ["Debt ratio", "> 0.8: +30 · 0.5–0.8: +15 · 0.3–0.5: +5"],
  ["Revolving utilization", "> 80%: +25 · 50–80%: +12 · 30–50%: +5"],
  ["Late payments", "30–59 days: +8 each · 60–89 days: +12 each · 90+ days: +20 each"],
  ["Dependents", "> 4: +10 · 3–4: +5"],
  ["Loan-to-income", "> 5×: +30 · 3–5×: +15 · 1–3×: +5"],
];

function ModelCard({ m }: { m: ModelInfo }) {
  return (
    <Card>
      <CardHeader
        title={m.name}
        subtitle={m.dataset}
        action={
          m.loaded ? (
            <span className="inline-flex items-center gap-1 rounded-full bg-good-bg px-2 py-0.5 text-xs font-medium text-good-ink">
              <CheckCircle2 className="size-3.5" aria-hidden /> Loaded
            </span>
          ) : m.lazy ? (
            <span className="inline-flex items-center gap-1 rounded-full bg-brand-50 px-2 py-0.5 text-xs font-medium text-brand-700">
              <Clock className="size-3.5" aria-hidden /> Loads on first use
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 rounded-full bg-bad-bg px-2 py-0.5 text-xs font-medium text-bad-ink">
              <AlertTriangle className="size-3.5" aria-hidden /> Not loaded
            </span>
          )
        }
      />
      <div className="space-y-4 p-5">
        {!m.loaded && m.error && <p className="rounded-lg bg-bad-bg px-3 py-2 text-xs text-bad-ink">{m.error}</p>}
        {m.lazy && m.note && <p className="rounded-lg bg-page px-3 py-2 text-xs text-ink-2">{m.note} Details appear here once it has loaded.</p>}
        <dl className="grid grid-cols-2 gap-3 text-sm">
          <div>
            <dt className="text-xs text-ink-2">Algorithm</dt>
            <dd className="font-medium text-ink">
              {m.algorithm ?? "—"}
              {m.n_estimators ? ` (${m.n_estimators} trees)` : m.n_clusters ? ` (k = ${m.n_clusters})` : ""}
            </dd>
          </div>
          {Object.entries(m.reported_metrics).map(([k, v]) => (
            <div key={k}>
              <dt className="text-xs text-ink-2">{k} (reported)</dt>
              <dd className="tabular font-medium text-ink">{v < 1 ? v.toFixed(2) : v}</dd>
            </div>
          ))}
        </dl>

        {m.top_features && (
          <div>
            <p className="mb-2 text-xs font-medium text-ink-2">Feature importance</p>
            <ul className="space-y-1.5">
              {m.top_features.map((f) => (
                <li key={f.feature} className="grid grid-cols-[minmax(0,12rem)_1fr_3rem] items-center gap-2 text-xs" title={`${f.feature}: ${(f.importance * 100).toFixed(1)}%`}>
                  <span className="truncate text-ink-2">{f.feature}</span>
                  <span className="h-2 rounded-r" style={{ width: `${(f.importance / m.top_features![0].importance) * 100}%`, background: CHART.series1 }} aria-hidden />
                  <span className="tabular text-right text-ink">{(f.importance * 100).toFixed(1)}%</span>
                </li>
              ))}
            </ul>
          </div>
        )}

        {m.cluster_centers && (
          <div>
            <p className="mb-2 text-xs font-medium text-ink-2">Segment centroids</p>
            <table className="tabular w-full text-left text-xs">
              <thead className="text-ink-2">
                <tr>
                  <th className="py-1 font-medium">Segment</th>
                  <th className="py-1 text-right font-medium">Annual income</th>
                  <th className="py-1 text-right font-medium">Spending score</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {m.cluster_centers.map((c) => (
                  <tr key={c.segment}>
                    <td className="py-1.5 text-ink">{c.segment}</td>
                    <td className="py-1.5 text-right text-ink">${c.annual_income_k}k</td>
                    <td className="py-1.5 text-right text-ink">{c.spending_score}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </Card>
  );
}

export default function Models() {
  const { system, error, reload } = useSystem();

  return (
    <>
      <PageHeader
        title="Models & policy"
        description="What is running on the server, and the rules that turn model output into a lending decision."
        actions={
          <Button variant="secondary" size="sm" icon={<RefreshCw className="size-3.5" />} onClick={reload}>
            Refresh status
          </Button>
        }
      />
      {error ? (
        <Card>
          <ErrorState error={error} onRetry={reload} />
        </Card>
      ) : !system ? (
        <Spinner />
      ) : (
        <div className="space-y-6">
          <Card className="flex flex-wrap items-center gap-x-6 gap-y-2 px-5 py-4 text-sm">
            <span className="flex items-center gap-2 font-medium text-ink">
              <Database className="size-4 text-ink-3" aria-hidden /> Fraud dataset
            </span>
            {system.fraud_dataset.loaded ? (
              <span className="tabular text-ink-2">
                <code className="text-xs">{system.fraud_dataset.source}</code> · {system.fraud_dataset.transactions.toLocaleString()} transactions ·{" "}
                {system.fraud_dataset.fraud_cases.toLocaleString()} fraud cases (
                {((system.fraud_dataset.fraud_cases / system.fraud_dataset.transactions) * 100).toFixed(2)}%)
              </span>
            ) : (
              <span className="text-bad-ink">
                {system.fraud_dataset.error ?? "Neither creditcard.csv nor creditcard_sample.csv was found"} — fraud screening is disabled.
              </span>
            )}
          </Card>

          <div className="grid gap-6 lg:grid-cols-2">
            <ModelCard m={system.models.default} />
            <ModelCard m={system.models.fraud} />
            <ModelCard m={system.models.segment} />

            <Card>
              <CardHeader title="Behavioral risk rules" subtitle="Points add up to a score capped at 100. 30+ is medium risk, 60+ is high." />
              <dl className="divide-y divide-line px-5">
                {BEHAVIORAL.map(([k, v]) => (
                  <div key={k} className="py-3 text-sm">
                    <dt className="font-medium text-ink">{k}</dt>
                    <dd className="mt-0.5 text-xs text-ink-2">{v}</dd>
                  </div>
                ))}
              </dl>
            </Card>
          </div>

          <Card>
            <CardHeader title="Loan decision policy" subtitle="Rules are evaluated top to bottom; the first match decides." />
            <ol className="divide-y divide-line">
              {POLICY.map((r, i) => (
                <li key={i} className="flex items-center justify-between gap-4 px-5 py-3 text-sm">
                  <span className="flex items-baseline gap-3">
                    <span className="tabular w-4 text-xs text-ink-3">{i + 1}</span>
                    <span className="text-ink">{r.when}</span>
                  </span>
                  <DecisionBadge decision={r.then} />
                </li>
              ))}
            </ol>
          </Card>
        </div>
      )}
    </>
  );
}
