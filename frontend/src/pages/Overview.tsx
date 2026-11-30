import { useMemo } from "react";
import { Link } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import { ArrowRight, Clock, FilePlus2, Inbox, Percent, ShieldAlert, Users } from "lucide-react";
import { api } from "../lib/api";
import { useApi } from "../lib/useApi";
import type { Assessment, Decision } from "../lib/types";
import { fmtCompactMoney, fmtMoney, fmtPct, fmtRelative, parseTs, titleCase } from "../lib/format";
import { Card, CardHeader, EmptyState, ErrorState, PageHeader, Spinner, StatTile } from "../components/ui";
import { DECISION_META, DECISION_ORDER, DecisionBadge } from "../components/status";
import { CHART, Legend, TooltipBox, axisProps } from "../components/charts";

const DAY = 86_400_000;

function startOfDay(d: Date) {
  return new Date(d.getFullYear(), d.getMonth(), d.getDate());
}
function startOfWeek(d: Date) {
  const s = startOfDay(d);
  s.setDate(s.getDate() - ((s.getDay() + 6) % 7)); // Monday
  return s;
}

/** Buckets applications by day (short spans) or ISO week (long spans), including empty buckets. */
function bucketByTime(items: Assessment[]) {
  if (!items.length) return { unit: "day" as const, rows: [] as Record<string, number | string>[] };
  const times = items.map((a) => parseTs(a.created_at).getTime()).filter((t) => !isNaN(t));
  const min = Math.min(...times);
  const max = Math.max(...times);
  const unit = max - min > 45 * DAY ? ("week" as const) : ("day" as const);
  const floor = unit === "week" ? startOfWeek : startOfDay;
  const step = unit === "week" ? 7 : 1;

  const map = new Map<number, Record<Decision, number>>();
  for (let d = floor(new Date(min)); d.getTime() <= max; d.setDate(d.getDate() + step)) {
    map.set(d.getTime(), { APPROVED: 0, REVIEW: 0, REJECTED: 0 });
  }
  for (const a of items) {
    const k = floor(parseTs(a.created_at)).getTime();
    const b = map.get(k);
    if (b) b[a.status]++;
  }
  const rows = [...map.entries()].map(([t, c]) => ({
    label: new Date(t).toLocaleDateString("en-US", { month: "short", day: "numeric" }),
    ...c,
  }));
  return { unit, rows };
}

export default function Overview() {
  const apps = useApi(api.listAssessments);
  const fraud = useApi(() => api.listScreenings(1));

  const stats = useMemo(() => {
    const list = apps.data ?? [];
    const by = { APPROVED: 0, REVIEW: 0, REJECTED: 0 } as Record<Decision, number>;
    const segments = new Map<string, number>();
    let defaultSum = 0;
    let approvedVolume = 0;
    for (const a of list) {
      by[a.status]++;
      defaultSum += a.default_score;
      if (a.status === "APPROVED") approvedVolume += a.loan_amount;
      segments.set(a.segment, (segments.get(a.segment) ?? 0) + 1);
    }
    const weekAgo = Date.now() - 7 * DAY;
    return {
      total: list.length,
      by,
      thisWeek: list.filter((a) => parseTs(a.created_at).getTime() >= weekAgo).length,
      decided: by.APPROVED + by.REJECTED,
      approvalRate: by.APPROVED + by.REJECTED ? (by.APPROVED / (by.APPROVED + by.REJECTED)) * 100 : 0,
      avgDefault: list.length ? defaultSum / list.length : 0,
      approvedVolume,
      segments: [...segments.entries()].sort((a, b) => b[1] - a[1]),
      // list is newest-first; the queue shows the oldest waiting applications first
      pending: list.filter((a) => a.status === "REVIEW").reverse().slice(0, 5),
      recent: list.slice(0, 6),
      timeline: bucketByTime(list),
    };
  }, [apps.data]);

  if (apps.loading) return <Spinner label="Loading overview…" />;
  if (apps.error)
    return (
      <Card>
        <ErrorState error={apps.error} onRetry={apps.reload} />
      </Card>
    );

  const t = fraud.data?.totals;

  return (
    <>
      <PageHeader
        title="Overview"
        description="Portfolio activity across credit assessments and transaction screening."
        actions={
          <Link to="/assess" className="inline-flex h-10 items-center gap-2 rounded-lg bg-brand-700 px-4 text-sm font-medium text-white hover:bg-brand-800">
            <FilePlus2 className="size-4" aria-hidden /> New assessment
          </Link>
        }
      />

      {stats.total === 0 ? (
        <Card>
          <EmptyState
            icon={<Inbox className="size-5" />}
            title="No applications yet"
            body="Once you run credit assessments, approval rates, risk distribution and the review queue will appear here."
            action={
              <Link to="/assess" className="text-sm font-medium text-brand-700 hover:underline">
                Run your first assessment
              </Link>
            }
          />
        </Card>
      ) : (
        <div className="space-y-6">
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
            <StatTile label="Applications" value={stats.total.toLocaleString()} sub={`${stats.thisWeek} in the last 7 days`} icon={<Users className="size-4" />} />
            <StatTile
              label="Approval rate"
              value={fmtPct(stats.approvalRate)}
              sub={`${stats.by.APPROVED} of ${stats.decided} decided · ${fmtCompactMoney(stats.approvedVolume)} approved`}
              icon={<Percent className="size-4" />}
            />
            <Link to="/applications?status=REVIEW" className="rounded-xl focus-visible:outline-offset-4">
              <StatTile
                label="Awaiting review"
                value={stats.by.REVIEW}
                sub={stats.by.REVIEW ? "Needs an underwriter decision →" : "Queue is clear"}
                icon={<Clock className="size-4" />}
              />
            </Link>
            <StatTile
              label="Transactions blocked"
              value={t ? (t.tp + t.fp).toLocaleString() : "—"}
              sub={t ? `${t.total.toLocaleString()} screened · ${fmtCompactMoney(t.blocked_amount)} held` : "Fraud monitor"}
              icon={<ShieldAlert className="size-4" />}
            />
          </div>

          <div className="grid gap-6 lg:grid-cols-5">
            <Card className="lg:col-span-3">
              <CardHeader
                title="Applications over time"
                subtitle={`Per ${stats.timeline.unit}, by current status`}
                action={<Legend items={DECISION_ORDER.map((d) => ({ color: DECISION_META[d].color, label: DECISION_META[d].label }))} />}
              />
              <div className="h-64 px-2 pt-4 pb-2">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={stats.timeline.rows} margin={{ top: 4, right: 12, left: -16, bottom: 0 }}>
                    <CartesianGrid vertical={false} stroke={CHART.grid} />
                    <XAxis dataKey="label" {...axisProps} minTickGap={16} />
                    <YAxis allowDecimals={false} {...axisProps} axisLine={false} width={40} />
                    <Tooltip
                      cursor={{ fill: "rgba(15,74,150,0.06)" }}
                      content={({ active, payload, label }) =>
                        active && payload?.length ? (
                          <TooltipBox
                            title={`${stats.timeline.unit === "week" ? "Week of " : ""}${label}`}
                            rows={DECISION_ORDER.slice()
                              .reverse()
                              .map((d) => ({
                                color: DECISION_META[d].color,
                                label: DECISION_META[d].label,
                                value: (payload[0].payload as Record<string, number>)[d],
                              }))}
                          />
                        ) : null
                      }
                    />
                    {DECISION_ORDER.map((d, i) => (
                      <Bar
                        key={d}
                        dataKey={d}
                        stackId="s"
                        fill={DECISION_META[d].color}
                        stroke={CHART.surface}
                        strokeWidth={1}
                        maxBarSize={24}
                        radius={i === DECISION_ORDER.length - 1 ? [4, 4, 0, 0] : 0}
                        isAnimationActive={false}
                      />
                    ))}
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <details className="border-t border-line px-5 py-3 text-xs">
                <summary className="cursor-pointer text-ink-2 hover:text-ink">Show data table</summary>
                <div className="mt-2 max-h-48 overflow-auto">
                  <table className="tabular w-full text-left">
                    <thead className="text-ink-2">
                      <tr>
                        <th className="py-1 font-medium">{stats.timeline.unit === "week" ? "Week of" : "Day"}</th>
                        {DECISION_ORDER.map((d) => (
                          <th key={d} className="py-1 text-right font-medium">{DECISION_META[d].label}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {stats.timeline.rows
                        .filter((r) => DECISION_ORDER.some((d) => (r[d] as number) > 0))
                        .map((r) => (
                          <tr key={r.label as string} className="border-t border-line">
                            <td className="py-1">{r.label}</td>
                            {DECISION_ORDER.map((d) => (
                              <td key={d} className="py-1 text-right">{r[d]}</td>
                            ))}
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              </details>
            </Card>

            <Card className="lg:col-span-2">
              <CardHeader title="Decision mix" subtitle={`${stats.total} applications · avg. default probability ${fmtPct(stats.avgDefault, 1)}`} />
              <div className="space-y-5 p-5">
                <div className="flex h-7 w-full gap-0.5" role="img" aria-label={DECISION_ORDER.map((d) => `${DECISION_META[d].label} ${stats.by[d]}`).join(", ")}>
                  {DECISION_ORDER.filter((d) => stats.by[d] > 0).map((d) => {
                    const share = (stats.by[d] / stats.total) * 100;
                    return (
                      <div
                        key={d}
                        className="flex items-center rounded px-2 text-xs font-medium"
                        style={{ width: `${share}%`, background: DECISION_META[d].color, color: d === "REVIEW" ? "#0b0b0b" : "#fff" }}
                        title={`${DECISION_META[d].label}: ${stats.by[d]} (${share.toFixed(0)}%)`}
                      >
                        {share >= 12 ? `${share.toFixed(0)}%` : ""}
                      </div>
                    );
                  })}
                </div>
                <ul className="space-y-2 text-sm">
                  {DECISION_ORDER.map((d) => (
                    <li key={d} className="flex items-center justify-between">
                      <DecisionBadge decision={d} />
                      <span className="tabular text-ink">
                        {stats.by[d]} <span className="text-ink-3">· {fmtPct((stats.by[d] / stats.total) * 100)}</span>
                      </span>
                    </li>
                  ))}
                </ul>

                <div className="border-t border-line pt-4">
                  <p className="mb-3 text-xs font-medium text-ink-2">Customer segments</p>
                  <ul className="space-y-2.5">
                    {stats.segments.map(([name, n]) => (
                      <li key={name} className="grid grid-cols-[8.5rem_1fr_2rem] items-center gap-3 text-xs" title={`${name}: ${n}`}>
                        <span className="truncate text-ink-2">{name}</span>
                        <span className="h-2 rounded-r" style={{ width: `${(n / stats.segments[0][1]) * 100}%`, background: CHART.series1 }} aria-hidden />
                        <span className="tabular text-right text-ink">{n}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            </Card>
          </div>

          <div className="grid gap-6 lg:grid-cols-5">
            <Card className="lg:col-span-3">
              <CardHeader
                title="Risk map"
                subtitle="Each dot is an application. Lines mark the 30 / 60 risk thresholds."
                action={<Legend items={DECISION_ORDER.map((d) => ({ color: DECISION_META[d].color, label: DECISION_META[d].label }))} />}
              />
              <div className="h-72 px-2 pt-4 pb-2">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 8, right: 16, left: -8, bottom: 12 }}>
                    <CartesianGrid stroke={CHART.grid} />
                    <XAxis
                      type="number"
                      dataKey="default_score"
                      domain={[0, 100]}
                      ticks={[0, 30, 60, 100]}
                      {...axisProps}
                      label={{ value: "Default probability (%)", position: "insideBottom", offset: -8, fill: CHART.tick, fontSize: 11 }}
                    />
                    <YAxis
                      type="number"
                      dataKey="behavioral_score"
                      domain={[0, 100]}
                      ticks={[0, 30, 60, 100]}
                      {...axisProps}
                      width={48}
                      label={{ value: "Behavioral", angle: -90, position: "insideLeft", offset: 18, fill: CHART.tick, fontSize: 11 }}
                    />
                    <ZAxis range={[70, 70]} />
                    <ReferenceLine x={30} stroke={CHART.axis} />
                    <ReferenceLine x={60} stroke={CHART.axis} />
                    <ReferenceLine y={30} stroke={CHART.axis} />
                    <ReferenceLine y={60} stroke={CHART.axis} />
                    <Tooltip
                      cursor={false}
                      content={({ active, payload }) => {
                        if (!active || !payload?.length) return null;
                        const a = payload[0].payload as Assessment;
                        return (
                          <TooltipBox
                            title={`${titleCase(a.name)} · #${a.id}`}
                            rows={[
                              { color: DECISION_META[a.status].color, label: "Status", value: DECISION_META[a.status].label },
                              { label: "Default probability", value: fmtPct(a.default_score, 1) },
                              { label: "Behavioral score", value: a.behavioral_score },
                              { label: "Loan", value: fmtMoney(a.loan_amount) },
                            ]}
                          />
                        );
                      }}
                    />
                    {DECISION_ORDER.map((d) => (
                      <Scatter
                        key={d}
                        name={DECISION_META[d].label}
                        data={(apps.data ?? []).filter((a) => a.status === d)}
                        fill={DECISION_META[d].color}
                        stroke={CHART.surface}
                        strokeWidth={2}
                        isAnimationActive={false}
                      />
                    ))}
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card className="lg:col-span-2">
              <CardHeader
                title={stats.pending.length ? "Review queue" : "Recent applications"}
                subtitle={stats.pending.length ? "Oldest decisions waiting on an underwriter" : "Latest scored applications"}
                action={
                  <Link
                    to={stats.pending.length ? "/applications?status=REVIEW" : "/applications"}
                    className="inline-flex items-center gap-1 text-xs font-medium text-brand-700 hover:underline"
                  >
                    View all <ArrowRight className="size-3.5" aria-hidden />
                  </Link>
                }
              />
              <ul className="divide-y divide-line">
                {(stats.pending.length ? stats.pending : stats.recent).map((a) => (
                  <li key={a.id}>
                    <Link to={`/applications/${a.id}`} className="flex items-center justify-between gap-3 px-5 py-3 hover:bg-page">
                      <div className="min-w-0">
                        <p className="truncate text-sm font-medium text-ink">{titleCase(a.name)}</p>
                        <p className="tabular text-xs text-ink-2">
                          {fmtMoney(a.loan_amount)} · {fmtRelative(a.created_at)}
                        </p>
                      </div>
                      <DecisionBadge decision={a.status} />
                    </Link>
                  </li>
                ))}
              </ul>
            </Card>
          </div>
        </div>
      )}
    </>
  );
}
