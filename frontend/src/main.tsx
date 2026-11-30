import { StrictMode, Suspense, lazy } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Link, Route, Routes } from "react-router-dom";
import "./index.css";
import Layout from "./components/Layout";
import { SystemProvider } from "./components/SystemContext";
import { ToastProvider } from "./components/Toast";
import { EmptyState, Spinner } from "./components/ui";
import { Compass } from "lucide-react";

// Pages are code-split so the charting library only loads with the Overview.
const Overview = lazy(() => import("./pages/Overview"));
const NewAssessment = lazy(() => import("./pages/NewAssessment"));
const Applications = lazy(() => import("./pages/Applications"));
const ApplicationDetail = lazy(() => import("./pages/ApplicationDetail"));
const FraudMonitor = lazy(() => import("./pages/FraudMonitor"));
const Models = lazy(() => import("./pages/Models"));
const page = (el: React.ReactNode) => <Suspense fallback={<Spinner />}>{el}</Suspense>;

function NotFound() {
  return (
    <EmptyState
      icon={<Compass className="size-5" />}
      title="Page not found"
      body="The page you are looking for does not exist."
      action={<Link to="/" className="text-sm font-medium text-brand-700 hover:underline">Back to overview</Link>}
    />
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter>
      <ToastProvider>
        <SystemProvider>
          <Routes>
            <Route element={<Layout />}>
              <Route index element={page(<Overview />)} />
              <Route path="assess" element={page(<NewAssessment />)} />
              <Route path="applications" element={page(<Applications />)} />
              <Route path="applications/:id" element={page(<ApplicationDetail />)} />
              <Route path="fraud" element={page(<FraudMonitor />)} />
              <Route path="models" element={page(<Models />)} />
              <Route path="*" element={<NotFound />} />
            </Route>
          </Routes>
        </SystemProvider>
      </ToastProvider>
    </BrowserRouter>
  </StrictMode>,
);
