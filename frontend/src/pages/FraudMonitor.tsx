import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { AlertTriangle, Check, Info, Pause, Play, ScanSearch, ShieldAlert, ShieldCheck, Trash2, X } from "lucide-react";
import { api } from "../lib/api";
import { useApi } from "../lib/useApi";
import type { Screening } from "../lib/types";
import { fmtCompactMoney, fmtDateTime, fmtMoney2, fmtPct } from "../lib/format";
import { Button, Card, CardHeader, EmptyState, ErrorState, PageHeader, Spinner, cx } from "../components/ui";
import { FraudVerdict, RiskMeter, scoreLabel } from "../components/status";
import { useSystem } from "../components/SystemContext";
import { useToast } from "../components/Toast";

type Source = "random" | "fraud" | "legit";
const SOURCES: { key: Source; label: string }[] = [
  { key: "random", label: "Random" },
  { key: "fraud", label: "Known fraud" },
  { key: "legit", label: "Legitimate" },
];
const STREAM_INTERVAL_MS = 2500;

function SignalChart({ s }: { s: Screening }) {
  if (!s.signals?.length) return null;
  const max = Math.max(4, ...s.signals.map((x) => Math.abs(x.z_score)));
  return (
    <div>
      <p className="text-xs font-medium text-ink-2">Top model signals</p>
      <p className="mt-0.5 text-xs text-ink-3">
        The model's 8 most important features. Bars show how far this transaction is from a typical legitimate one, in standard deviations.
      </p>
      <ul className="mt-3 space-y-1.5">
        {s.signals.map((sig) => {
          const w = (Math.min(Math.abs(sig.z_score), max) / max) * 50;
          const unusual = Math.abs(sig.z_score) >= 3;
          return (
            <li key={sig.feature} className="grid grid-cols-[6.5rem_1fr_3.5rem] items-center gap-2 text-xs" title={`${sig.feature}: value ${sig.value}, z = ${sig.z_score}`}>
              <span className="truncate text-ink-2">
                {sig.feature.replace("_Scaled", "")}
                <span className="text-ink-3"> · {(sig.importance * 100).toFixed(0)}%</span>
              </span>
              <span className="relative h-3">
                <span className="absolute inset-y-0 left-1/2 w-px bg-line-strong" aria-hidden />
                <span
                  className="absolute inset-y-0.5 rounded-sm"
                  style={{
                    background: unusual ? "#1757ac" : "#9dc8f7",
                    width: `${w}%`,
                    left: sig.z_score >= 0 ? "50%" : `${50 - w}%`,
                  }}
                  aria-hidden
                />
              </span>
              <span className={cx("tabular text-right", unusual ? "font-medium text-ink" : "text-ink-2")}>
                {sig.z_score > 0 ? "+" : ""}
                {sig.z_score.toFixed(1)}σ
              </span>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

function LatestResult({ s }: { s: Screening }) {
  const blocked = s.predicted === 1;
  const correct = s.predicted === s.actual;
  return (
    <Card className="overflow-hidden">
      <div className={cx("flex items-center gap-3 px-5 py-4", blocked ? "bg-bad-bg" : "bg-good-bg")}>
        {blocked ? <ShieldAlert className="size-7 text-bad-ink" aria-hidden /> : <ShieldCheck className="size-7 text-good-ink" aria-hidden />}
        <div className="flex-1">
          <p className={cx("text-lg font-semibold", blocked ? "text-bad-ink" : "text-good-ink")}>
            {blocked ? "Fraud suspected — transaction blocked" : "Legitimate — transaction cleared"}
          </p>
          <p className="text-xs text-ink-2">
            {s.txn_id} · scored in {s.processing_ms ?? "—"} ms
          </p>
        </div>
      </div>
      <div className="grid gap-6 p-5 md:grid-cols-2">
        <div className="space-y-4">
          <div>
            <p className="text-xs text-ink-2">Amount</p>
            <p className="text-3xl font-semibold tracking-tight text-ink">{fmtMoney2(s.amount)}</p>
            <p className="mt-1 text-xs text-ink-2">
              {s.channel} · {s.txn_time}
            </p>
          </div>
          <div>
            <div className="mb-1.5 flex items-baseline justify-between">
              <p className="text-xs text-ink-2">Fraud probability</p>
              <p className="tabular text-sm font-semibold text-ink">{fmtPct(s.risk_score, 1)}</p>
            </div>
            <RiskMeter value={s.risk_score} label={scoreLabel(s.risk_score)} name="Fraud probability" />
          </div>
          <div className="flex items-center justify-between rounded-lg bg-page px-3 py-2.5 text-sm">
            <span className="text-ink-2">
              Ground truth: <span className="font-medium text-ink">{s.actual ? "Fraud" : "Legitimate"}</span>
            </span>
            <span className={cx("inline-flex items-center gap-1 text-xs font-medium", correct ? "text-good-ink" : "text-bad-ink")}>
              {correct ? <Check className="size-3.5" aria-hidden /> : <X className="size-3.5" aria-hidden />}
              {correct ? "Model correct" : s.actual ? "Missed fraud" : "False alarm"}
            </span>
          </div>
        </div>
        <SignalChart s={s} />
      </div>
    </Card>
  );
}

export default function FraudMonitor() {
  const { system } = useSystem();
  const toast = useToast();
  const log = useApi(() => api.listScreenings(50));
  const [source, setSource] = useState<Source>("random");
  const [latest, setLatest] = useState<Screening | null>(null);
  const [busy, setBusy] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const busyRef = useRef(false);

  const unavailable = system && (!system.models.fraud.loaded || !system.fraud_dataset.loaded);
  const reloadLog = log.reload; // stable (useCallback) — safe as an effect dependency

  const screen = useCallback(async () => {
    if (busyRef.current) return;
    busyRef.current = true;
    setBusy(true);
    try {
      const s = await api.screen(source);
      setLatest(s);
      setError(null);
      reloadLog(true);
    } catch (e) {
      setError((e as Error).message);
      setStreaming(false);
    } finally {
      busyRef.current = false;
      setBusy(false);
    }
  }, [source, reloadLog]);

  useEffect(() => {
    if (!streaming) return;
    screen();
    const t = setInterval(screen, STREAM_INTERVAL_MS);
    return () => clearInterval(t);
  }, [streaming, screen]);

  async function clearLog() {
    if (!window.confirm("Clear the screening log? This removes all recorded screenings and resets the statistics.")) return;
    try {
      await api.clearScreenings();
      setLatest(null);
      log.reload();
      toast("success", "Screening log cleared.");
    } catch (e) {
      toast("error", (e as Error).message);
    }
  }

  const t = log.data?.totals;
  const precision = t && t.tp + t.fp ? (t.tp / (t.tp + t.fp)) * 100 : null;
  const recall = t && t.tp + t.fn ? (t.tp / (t.tp + t.fn)) * 100 : null;
  const accuracy = t && t.total ? ((t.tp + t.tn) / t.total) * 100 : null;

  return (
    <>
      <PageHeader
        title="Fraud monitor"
        description="Screen card transactions with the fraud-detection model and track how it performs."
        actions={
          <Button variant="ghost" size="sm" icon={<Trash2 className="size-3.5" />} onClick={clearLog} disabled={!t?.total}>
            Clear log
          </Button>
        }
      />

      {unavailable && (
        <div className="mb-4 flex gap-2 rounded-lg border border-warn/40 bg-warn-bg px-4 py-3 text-sm text-warn-ink" role="alert">
          <AlertTriangle className="mt-0.5 size-4 shrink-0" aria-hidden />
          <p>
            {!system.models.fraud.loaded
              ? "The fraud-detection model is not loaded on the server."
              : system.fraud_dataset.error ?? "No fraud dataset (creditcard.csv or creditcard_sample.csv) was found, so there are no transactions to screen."}{" "}
            See <Link to="/models" className="font-medium underline">Models & policy</Link>.
          </p>
        </div>
      )}

      <div className="grid gap-6 xl:grid-cols-[320px_minmax(0,1fr)]">
        <div className="space-y-4">
          <Card>
            <CardHeader title="Screen transactions" subtitle="Replays real anonymised transactions from the ULB card dataset." />
            <div className="space-y-4 p-5">
              <fieldset>
                <legend className="mb-2 text-xs font-medium text-ink-2">Transaction source</legend>
                <div className="grid grid-cols-3 gap-1 rounded-lg bg-page p-1">
                  {SOURCES.map((s) => (
                    <label
                      key={s.key}
                      className={cx(
                        "cursor-pointer rounded-md px-2 py-1.5 text-center text-xs font-medium transition-colors has-[:focus-visible]:ring-2 has-[:focus-visible]:ring-brand-500",
                        source === s.key ? "bg-surface text-ink shadow-sm" : "text-ink-2 hover:text-ink",
                      )}
                    >
                      <input type="radio" name="source" className="sr-only" checked={source === s.key} onChange={() => setSource(s.key)} />
                      {s.label}
                    </label>
                  ))}
                </div>
              </fieldset>
              <div className="grid grid-cols-2 gap-2">
                <Button onClick={screen} loading={busy && !streaming} disabled={!!unavailable || streaming} icon={<ScanSearch className="size-4" />}>
                  Screen one
                </Button>
                <Button
                  variant="secondary"
                  onClick={() => setStreaming((s) => !s)}
                  disabled={!!unavailable}
                  icon={streaming ? <Pause className="size-4" /> : <Play className="size-4" />}
                  aria-pressed={streaming}
                >
                  {streaming ? "Pause" : "Live stream"}
                </Button>
              </div>
              {streaming && (
                <p className="flex items-center gap-2 text-xs text-ink-2" role="status">
                  <span className="relative flex size-2">
                    <span className="absolute inline-flex size-full animate-ping rounded-full bg-good opacity-60" />
                    <span className="relative inline-flex size-2 rounded-full bg-good" />
                  </span>
                  Streaming — one transaction every {STREAM_INTERVAL_MS / 1000} s
                </p>
              )}
              {error && (
                <p className="rounded-lg bg-bad-bg px-3 py-2 text-xs text-bad-ink" role="alert">
                  {error}
                </p>
              )}
            </div>
          </Card>

          <Card>
            <CardHeader title="Model performance" subtitle="Across every screened transaction" />
            {t && t.total > 0 ? (
              <div className="space-y-4 p-5">
                <dl className="grid grid-cols-3 gap-3 text-center">
                  {[
                    { k: "Precision", v: precision },
                    { k: "Recall", v: recall },
                    { k: "Accuracy", v: accuracy },
                  ].map(({ k, v }) => (
                    <div key={k}>
                      <dt className="text-[11px] text-ink-2">{k}</dt>
                      <dd className="tabular text-lg font-semibold text-ink">{v == null ? "—" : fmtPct(v, 1)}</dd>
                    </div>
                  ))}
                </dl>
                <div>
                  <p className="mb-1.5 text-xs text-ink-2">Confusion matrix</p>
                  <table className="tabular w-full text-center text-xs">
                    <thead>
                      <tr className="text-ink-3">
                        <th className="w-1/4 py-1 text-left font-normal">Actual</th>
                        <th className="py-1 font-medium">Blocked</th>
                        <th className="py-1 font-medium">Cleared</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <th className="py-1 text-left font-medium text-ink-2">Fraud</th>
                        <td className="rounded bg-good-bg py-2 font-semibold text-good-ink" title="Fraud correctly blocked">{t.tp}</td>
                        <td className="rounded bg-bad-bg py-2 font-semibold text-bad-ink" title="Fraud missed">{t.fn}</td>
                      </tr>
                      <tr>
                        <th className="py-1 text-left font-medium text-ink-2">Legit</th>
                        <td className="rounded bg-warn-bg py-2 font-semibold text-warn-ink" title="False alarm">{t.fp}</td>
                        <td className="rounded bg-good-bg py-2 font-semibold text-good-ink" title="Legitimate correctly cleared">{t.tn}</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
                <p className="text-xs text-ink-2">
                  {t.total.toLocaleString()} screened · {fmtCompactMoney(t.blocked_amount)} held
                </p>
              </div>
            ) : (
              <p className="p-5 text-sm text-ink-2">No transactions screened yet.</p>
            )}
            <p className="flex gap-1.5 border-t border-line px-5 py-3 text-[11px] leading-relaxed text-ink-3">
              <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden />
              Replayed transactions may include ones the model was trained on, so these figures can be higher than real-world performance.
            </p>
          </Card>
        </div>

        <div className="min-w-0 space-y-4">
          {latest ? (
            <LatestResult s={latest} />
          ) : (
            <Card className="border-dashed">
              <EmptyState
                icon={<ScanSearch className="size-5" />}
                title="Ready to screen"
                body="Screen a single transaction or start the live stream. Each result shows the verdict, the fraud probability and the signals behind it."
              />
            </Card>
          )}

          <Card>
            <CardHeader title="Screening log" subtitle="Most recent 50 transactions" />
            {log.loading ? (
              <Spinner />
            ) : log.error ? (
              <ErrorState error={log.error} onRetry={log.reload} />
            ) : !log.data?.items.length ? (
              <p className="px-5 py-8 text-center text-sm text-ink-2">The log is empty.</p>
            ) : (
              <div className="max-h-[28rem] overflow-auto">
                <table className="w-full text-left text-sm">
                  <thead className="sticky top-0 border-b border-line bg-surface text-xs text-ink-2">
                    <tr>
                      <th className="px-4 py-2.5 font-medium">Transaction</th>
                      <th className="hidden px-4 py-2.5 font-medium md:table-cell">Channel</th>
                      <th className="px-4 py-2.5 text-right font-medium">Amount</th>
                      <th className="px-4 py-2.5 text-right font-medium">Risk</th>
                      <th className="px-4 py-2.5 font-medium">Verdict</th>
                      <th className="hidden px-4 py-2.5 font-medium sm:table-cell">Outcome</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line">
                    {log.data.items.map((s) => {
                      const correct = s.predicted === s.actual;
                      return (
                        <tr key={s.id} className={cx(latest?.id === s.id && "bg-brand-50/60")}>
                          <td className="px-4 py-2.5">
                            <p className="font-medium text-ink">{s.txn_id}</p>
                            <p className="text-xs text-ink-3">{fmtDateTime(s.created_at)}</p>
                          </td>
                          <td className="hidden px-4 py-2.5 text-ink-2 md:table-cell">{s.channel}</td>
                          <td className="tabular px-4 py-2.5 text-right text-ink">{fmtMoney2(s.amount)}</td>
                          <td className="tabular px-4 py-2.5 text-right text-ink">{fmtPct(s.risk_score, 0)}</td>
                          <td className="px-4 py-2.5">
                            <FraudVerdict predicted={s.predicted} />
                          </td>
                          <td className="hidden px-4 py-2.5 text-xs sm:table-cell">
                            <span className={cx("inline-flex items-center gap-1", correct ? "text-ink-2" : "font-medium text-bad-ink")}>
                              {correct ? <Check className="size-3.5" aria-hidden /> : <X className="size-3.5" aria-hidden />}
                              {correct ? "Correct" : s.actual ? "Missed fraud" : "False alarm"}
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </Card>
        </div>
      </div>
    </>
  );
}
