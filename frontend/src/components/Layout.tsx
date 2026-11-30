import { useEffect, useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import { Cpu, FilePlus2, LayoutDashboard, ListChecks, Menu, ScanSearch, ShieldCheck, X } from "lucide-react";
import { cx } from "./ui";
import { useSystem } from "./SystemContext";

const NAV = [
  { to: "/", label: "Overview", icon: LayoutDashboard, end: true },
  { to: "/assess", label: "New assessment", icon: FilePlus2 },
  { to: "/applications", label: "Applications", icon: ListChecks },
  { to: "/fraud", label: "Fraud monitor", icon: ScanSearch },
  { to: "/models", label: "Models & policy", icon: Cpu },
];

function Brand() {
  return (
    <div className="flex items-center gap-2.5">
      <div className="grid size-8 place-items-center rounded-lg bg-brand-700 text-white">
        <ShieldCheck className="size-4.5" aria-hidden />
      </div>
      <div className="leading-tight">
        <p className="text-sm font-semibold text-ink">FinanSafe</p>
        <p className="text-[11px] text-ink-3">Risk intelligence</p>
      </div>
    </div>
  );
}

function SystemIndicator() {
  const { system, error } = useSystem();
  let tone = "bg-ink-3";
  let text = "Connecting…";
  if (error) {
    tone = "bg-bad";
    text = "Server unreachable";
  } else if (system) {
    // A lazily-loaded model counts as available: it loads on first use.
    const loaded = Object.values(system.models).filter((m) => m.loaded || m.lazy).length;
    const ok = loaded === 3 && system.fraud_dataset.loaded;
    tone = ok ? "bg-good" : "bg-warn";
    text = ok ? "All systems operational" : `${loaded}/3 models loaded${system.fraud_dataset.loaded ? "" : " · no fraud data"}`;
  }
  return (
    <NavLink to="/models" className="flex items-center gap-2 rounded-lg px-3 py-2 text-xs text-ink-2 hover:bg-page">
      <span className={cx("size-2 shrink-0 rounded-full", tone)} aria-hidden />
      <span className="truncate">{text}</span>
    </NavLink>
  );
}

function NavItems({ onNavigate }: { onNavigate?: () => void }) {
  return (
    <nav className="flex flex-col gap-0.5" aria-label="Main">
      {NAV.map(({ to, label, icon: Icon, end }) => (
        <NavLink
          key={to}
          to={to}
          end={end}
          onClick={onNavigate}
          className={({ isActive }) =>
            cx(
              "flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition-colors",
              isActive ? "bg-brand-50 text-brand-700" : "text-ink-2 hover:bg-page hover:text-ink",
            )
          }
        >
          <Icon className="size-4" aria-hidden />
          {label}
        </NavLink>
      ))}
    </nav>
  );
}

export default function Layout() {
  const [open, setOpen] = useState(false);
  const location = useLocation();
  useEffect(() => setOpen(false), [location.pathname]);

  return (
    <div className="min-h-screen lg:flex">
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded focus:bg-surface focus:px-3 focus:py-2">
        Skip to content
      </a>

      {/* Desktop sidebar */}
      <aside className="no-print sticky top-0 hidden h-screen w-60 shrink-0 flex-col border-r border-line bg-surface px-3 py-5 lg:flex">
        <div className="px-2">
          <Brand />
        </div>
        <div className="mt-8 flex-1">
          <NavItems />
        </div>
        <SystemIndicator />
      </aside>

      {/* Mobile top bar */}
      <header className="no-print sticky top-0 z-30 flex items-center justify-between border-b border-line bg-surface/95 px-4 py-3 backdrop-blur lg:hidden">
        <Brand />
        <button
          onClick={() => setOpen((o) => !o)}
          className="rounded-lg p-2 text-ink-2 hover:bg-page"
          aria-label={open ? "Close menu" : "Open menu"}
          aria-expanded={open}
        >
          {open ? <X className="size-5" /> : <Menu className="size-5" />}
        </button>
      </header>
      {open && (
        <div className="no-print fixed inset-x-0 top-[57px] z-20 border-b border-line bg-surface px-3 pt-2 pb-3 shadow-lg lg:hidden">
          <NavItems onNavigate={() => setOpen(false)} />
          <div className="mt-2 border-t border-line pt-2">
            <SystemIndicator />
          </div>
        </div>
      )}

      <main id="main" className="print-full mx-auto w-full max-w-7xl min-w-0 flex-1 px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
        <Outlet />
      </main>
    </div>
  );
}
