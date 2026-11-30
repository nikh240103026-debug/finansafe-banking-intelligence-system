import { useMemo } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { ArrowDown, ArrowUp, ChevronLeft, ChevronRight, Download, FilePlus2, Inbox, Search } from "lucide-react";
import { api } from "../lib/api";
import { useApi } from "../lib/useApi";
import type { Assessment, Decision } from "../lib/types";
import { fmtDateTime, fmtMoney, fmtPct, fmtRatio, titleCase } from "../lib/format";
import { Card, EmptyState, ErrorState, Input, PageHeader, Spinner, cx } from "../components/ui";
import { DecisionBadge, RiskPill } from "../components/status";

const PAGE_SIZE = 15;
const TABS: { key: "ALL" | Decision; label: string }[] = [
  { key: "ALL", label: "All" },
  { key: "REVIEW", label: "Needs review" },
  { key: "APPROVED", label: "Approved" },
  { key: "REJECTED", label: "Rejected" },
];
type SortKey = "created_at" | "loan_amount" | "default_score" | "behavioral_score";
const SORTS: { key: SortKey; label: string }[] = [
  { key: "created_at", label: "Date" },
  { key: "loan_amount", label: "Loan amount" },
  { key: "default_score", label: "Default probability" },
  { key: "behavioral_score", label: "Behavioral score" },
];

export default function Applications() {
  const { data, error, loading, reload } = useApi(api.listAssessments);
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();

  const q = params.get("q") ?? "";
  const tab = (params.get("status") ?? "ALL") as "ALL" | Decision;
  const sort = (params.get("sort") ?? "created_at") as SortKey;
  const dir = params.get("dir") === "asc" ? "asc" : "desc";
  const page = Math.max(1, Number(params.get("page") ?? 1) || 1);

  const update = (patch: Record<string, string | null>, resetPage = true) => {
    const next = new URLSearchParams(params);
    for (const [k, v] of Object.entries(patch)) {
      if (v == null || v === "") next.delete(k);
      else next.set(k, v);
    }
    if (resetPage) next.delete("page");
    setParams(next, { replace: true });
  };

  const counts = useMemo(() => {
    const c: Record<string, number> = { ALL: 0, APPROVED: 0, REVIEW: 0, REJECTED: 0 };
    for (const a of data ?? []) {
      c.ALL++;
      c[a.status]++;
    }
    return c;
  }, [data]);

  const filtered = useMemo(() => {
    const needle = q.trim().toLowerCase();
    const rows = (data ?? []).filter(
      (a) =>
        (tab === "ALL" || a.status === tab) &&
        (!needle || a.name.toLowerCase().includes(needle) || String(a.id) === needle.replace("#", "") || a.segment.toLowerCase().includes(needle)),
    );
    const mul = dir === "asc" ? 1 : -1;
    return [...rows].sort((x, y) => {
      const a = x[sort];
      const b = y[sort];
      if (typeof a === "string" && typeof b === "string") return a.localeCompare(b) * mul || (x.id - y.id) * mul;
      return ((a as number) - (b as number)) * mul;
    });
  }, [data, q, tab, sort, dir]);

  const pages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const current = Math.min(page, pages);
  const rows = filtered.slice((current - 1) * PAGE_SIZE, current * PAGE_SIZE);

  const toggleSort = (key: SortKey) => {
    if (sort === key) update({ dir: dir === "asc" ? "desc" : "asc" });
    else update({ sort: key === "created_at" ? null : key, dir: null });
  };

  const SortHeader = ({ k, children, className }: { k: SortKey; children: React.ReactNode; className?: string }) => (
    <th scope="col" className={cx("px-4 py-3 font-medium", className)} aria-sort={sort === k ? (dir === "asc" ? "ascending" : "descending") : "none"}>
      <button onClick={() => toggleSort(k)} className="inline-flex items-center gap-1 hover:text-ink">
        {children}
        {sort === k && (dir === "asc" ? <ArrowUp className="size-3" aria-hidden /> : <ArrowDown className="size-3" aria-hidden />)}
      </button>
    </th>
  );

  return (
    <>
      <PageHeader
        title="Applications"
        description="Every scored loan application. Applications flagged for review need an underwriter decision."
        actions={
          <>
            <a
              href={api.exportUrl}
              className="inline-flex h-10 items-center gap-2 rounded-lg border border-line bg-surface px-4 text-sm font-medium text-ink hover:bg-page"
            >
              <Download className="size-4" aria-hidden /> Export CSV
            </a>
            <Link to="/assess" className="inline-flex h-10 items-center gap-2 rounded-lg bg-brand-700 px-4 text-sm font-medium text-white hover:bg-brand-800">
              <FilePlus2 className="size-4" aria-hidden /> New assessment
            </Link>
          </>
        }
      />

      <Card>
        <div className="flex flex-col gap-3 border-b border-line p-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="-mx-1 flex gap-1 overflow-x-auto px-1" role="tablist" aria-label="Filter by status">
            {TABS.map((t) => (
              <button
                key={t.key}
                role="tab"
                aria-selected={tab === t.key}
                onClick={() => update({ status: t.key === "ALL" ? null : t.key })}
                className={cx(
                  "flex shrink-0 items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition-colors",
                  tab === t.key ? "bg-brand-50 text-brand-700" : "text-ink-2 hover:bg-page",
                )}
              >
                {t.label}
                <span className={cx("tabular rounded-full px-1.5 text-xs", tab === t.key ? "bg-brand-100" : "bg-page", t.key === "REVIEW" && counts.REVIEW > 0 && "font-semibold")}>
                  {counts[t.key]}
                </span>
              </button>
            ))}
          </div>
          <div className="flex flex-col gap-2 sm:flex-row">
            <label className="relative block sm:w-64">
              <span className="sr-only">Search applications</span>
              <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-ink-3" aria-hidden />
              <Input
                value={q}
                onChange={(e) => update({ q: e.target.value })}
                placeholder="Search name, #id or segment"
                className="pl-6"
                type="search"
              />
            </label>
            <label className="sm:hidden">
              <span className="sr-only">Sort by</span>
              <select
                value={`${sort}:${dir}`}
                onChange={(e) => {
                  const [s, d] = e.target.value.split(":");
                  update({ sort: s === "created_at" ? null : s, dir: d === "desc" ? null : d });
                }}
                className="h-10 w-full rounded-lg border border-line bg-surface px-3 text-sm"
              >
                {SORTS.flatMap((s) => [
                  <option key={s.key + "d"} value={`${s.key}:desc`}>{s.label} — high to low / newest</option>,
                  <option key={s.key + "a"} value={`${s.key}:asc`}>{s.label} — low to high / oldest</option>,
                ])}
              </select>
            </label>
          </div>
        </div>

        {loading ? (
          <Spinner label="Loading applications…" />
        ) : error ? (
          <ErrorState error={error} onRetry={reload} />
        ) : filtered.length === 0 ? (
          <EmptyState
            icon={<Inbox className="size-5" />}
            title={data?.length ? "No applications match" : "No applications yet"}
            body={data?.length ? "Try a different search or status filter." : "Run your first credit assessment to see it here."}
            action={
              !data?.length && (
                <Link to="/assess" className="text-sm font-medium text-brand-700 hover:underline">
                  Start an assessment
                </Link>
              )
            }
          />
        ) : (
          <>
            {/* Desktop table */}
            <div className="hidden overflow-x-auto sm:block">
              <table className="w-full text-left text-sm">
                <thead className="border-b border-line bg-page/60 text-xs text-ink-2">
                  <tr>
                    <th scope="col" className="px-4 py-3 font-medium">Applicant</th>
                    <SortHeader k="created_at">Submitted</SortHeader>
                    <SortHeader k="loan_amount" className="text-right">Loan</SortHeader>
                    <th scope="col" className="hidden px-4 py-3 text-right font-medium lg:table-cell">LTI</th>
                    <SortHeader k="default_score">Default prob.</SortHeader>
                    <SortHeader k="behavioral_score" className="hidden md:table-cell">Behavioral</SortHeader>
                    <th scope="col" className="px-4 py-3 font-medium">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-line">
                  {rows.map((a) => (
                    <Row key={a.id} a={a} onOpen={() => navigate(`/applications/${a.id}`)} />
                  ))}
                </tbody>
              </table>
            </div>

            {/* Mobile list */}
            <ul className="divide-y divide-line sm:hidden">
              {rows.map((a) => (
                <li key={a.id}>
                  <Link to={`/applications/${a.id}`} className="flex items-center justify-between gap-3 px-4 py-3 hover:bg-page">
                    <div className="min-w-0">
                      <p className="truncate text-sm font-medium text-ink">{titleCase(a.name)}</p>
                      <p className="tabular text-xs text-ink-2">
                        #{a.id} · {fmtMoney(a.loan_amount)} · {fmtPct(a.default_score, 1)} default
                      </p>
                    </div>
                    <DecisionBadge decision={a.status} />
                  </Link>
                </li>
              ))}
            </ul>

            <div className="flex items-center justify-between gap-3 border-t border-line px-4 py-3 text-xs text-ink-2">
              <p className="tabular">
                {(current - 1) * PAGE_SIZE + 1}–{Math.min(current * PAGE_SIZE, filtered.length)} of {filtered.length}
              </p>
              <div className="flex items-center gap-1">
                <button
                  onClick={() => update({ page: String(current - 1) }, false)}
                  disabled={current <= 1}
                  className="rounded-md p-1.5 hover:bg-page disabled:opacity-40"
                  aria-label="Previous page"
                >
                  <ChevronLeft className="size-4" />
                </button>
                <span className="tabular px-2">
                  Page {current} of {pages}
                </span>
                <button
                  onClick={() => update({ page: String(current + 1) }, false)}
                  disabled={current >= pages}
                  className="rounded-md p-1.5 hover:bg-page disabled:opacity-40"
                  aria-label="Next page"
                >
                  <ChevronRight className="size-4" />
                </button>
              </div>
            </div>
          </>
        )}
      </Card>
    </>
  );
}

function Row({ a, onOpen }: { a: Assessment; onOpen: () => void }) {
  return (
    <tr className="cursor-pointer transition-colors hover:bg-page/70" onClick={onOpen}>
      <td className="px-4 py-3">
        <Link to={`/applications/${a.id}`} className="font-medium text-ink hover:text-brand-700" onClick={(e) => e.stopPropagation()}>
          {titleCase(a.name)}
        </Link>
        <p className="text-xs text-ink-3">
          #{a.id} · {a.segment}
        </p>
      </td>
      <td className="tabular px-4 py-3 whitespace-nowrap text-ink-2">{fmtDateTime(a.created_at)}</td>
      <td className="tabular px-4 py-3 text-right font-medium text-ink">{fmtMoney(a.loan_amount)}</td>
      <td className={cx("tabular hidden px-4 py-3 text-right lg:table-cell", (a.loan_to_income ?? 0) > 5 ? "text-bad-ink" : "text-ink-2")}>
        {fmtRatio(a.loan_to_income)}
      </td>
      <td className="px-4 py-3">
        <div className="flex items-center gap-2">
          <span className="tabular w-12 text-ink">{fmtPct(a.default_score, 1)}</span>
          <RiskPill label={a.default_label} />
        </div>
      </td>
      <td className="hidden px-4 py-3 md:table-cell">
        <div className="flex items-center gap-2">
          <span className="tabular w-8 text-ink">{a.behavioral_score}</span>
          <RiskPill label={a.behavioral_label} />
        </div>
      </td>
      <td className="px-4 py-3">
        <div className="flex flex-col items-start gap-0.5">
          <DecisionBadge decision={a.status} />
          {a.final_decision && <span className="text-[11px] text-ink-3">Underwriter decision</span>}
        </div>
      </td>
    </tr>
  );
}
