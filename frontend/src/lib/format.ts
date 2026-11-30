const currency = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });
const currency2 = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", minimumFractionDigits: 2 });
const compact = new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 });

export const fmtMoney = (n: number | null | undefined) => (n == null ? "—" : currency.format(n));
export const fmtMoney2 = (n: number | null | undefined) => (n == null ? "—" : currency2.format(n));
export const fmtCompactMoney = (n: number) => "$" + compact.format(n);
export const fmtNumber = (n: number) => n.toLocaleString("en-US");
export const fmtPct = (n: number, digits = 0) => `${n.toFixed(digits)}%`;
export const fmtRatio = (n: number | null | undefined) => (n == null ? "—" : `${n.toFixed(2)}×`);

/** Backend timestamps are local "YYYY-MM-DD HH:MM:SS". */
export function parseTs(ts: string): Date {
  return new Date(ts.replace(" ", "T"));
}

export function fmtDateTime(ts: string) {
  const d = parseTs(ts);
  if (isNaN(d.getTime())) return ts;
  return d.toLocaleString("en-US", { month: "short", day: "numeric", year: "numeric", hour: "numeric", minute: "2-digit" });
}

export function fmtDate(ts: string) {
  const d = parseTs(ts);
  if (isNaN(d.getTime())) return ts;
  return d.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
}

export function fmtRelative(ts: string) {
  const d = parseTs(ts);
  const diff = (Date.now() - d.getTime()) / 1000;
  if (isNaN(diff)) return ts;
  if (diff < 60) return "just now";
  if (diff < 3600) return `${Math.floor(diff / 60)} min ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)} h ago`;
  if (diff < 86400 * 7) return `${Math.floor(diff / 86400)} d ago`;
  return fmtDate(ts);
}

export const titleCase = (s: string) => s.replace(/\w\S*/g, (w) => w[0].toUpperCase() + w.slice(1).toLowerCase());
