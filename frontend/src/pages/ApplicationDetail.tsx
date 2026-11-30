import { useState, type FormEvent } from "react";
import { Link, useParams } from "react-router-dom";
import { ArrowLeft, CheckCircle2, ClipboardCheck, Printer, XCircle } from "lucide-react";
import { api, ApiError } from "../lib/api";
import { useApi } from "../lib/useApi";
import type { Assessment } from "../lib/types";
import { fmtDateTime, titleCase } from "../lib/format";
import { Button, Card, CardHeader, ErrorState, PageHeader, Spinner, cx } from "../components/ui";
import AssessmentReport from "../components/AssessmentReport";
import { useToast } from "../components/Toast";

function ReviewPanel({ a, onSaved }: { a: Assessment; onSaved: (a: Assessment) => void }) {
  const pending = a.recommendation === "REVIEW" && !a.final_decision;
  const [editing, setEditing] = useState(pending);
  const [decision, setDecision] = useState<"APPROVED" | "REJECTED" | null>(a.final_decision);
  const [note, setNote] = useState("");
  const [errors, setErrors] = useState<{ final_decision?: string; reviewer_note?: string }>({});
  const [saving, setSaving] = useState(false);
  const toast = useToast();

  async function submit(e: FormEvent) {
    e.preventDefault();
    const errs: typeof errors = {};
    if (!decision) errs.final_decision = "Choose approve or reject.";
    if (!note.trim()) errs.reviewer_note = "Add a note explaining the decision — it is kept for audit.";
    setErrors(errs);
    if (Object.keys(errs).length) return;
    setSaving(true);
    try {
      const updated = await api.reviewAssessment(a.id, decision!, note.trim());
      onSaved(updated);
      setEditing(false);
      setNote("");
      toast("success", `Application #${a.id} ${decision === "APPROVED" ? "approved" : "rejected"}.`);
    } catch (err) {
      if (err instanceof ApiError) setErrors(err.fields);
      toast("error", (err as Error).message);
    } finally {
      setSaving(false);
    }
  }

  if (!editing) {
    return (
      <Card className="no-print">
        <CardHeader
          title="Underwriter decision"
          subtitle={
            a.final_decision
              ? `Decided ${a.reviewed_at ? fmtDateTime(a.reviewed_at) : ""}`
              : "The model's recommendation stands. You can override it with a documented reason."
          }
        />
        <div className="p-5">
          <Button variant="secondary" onClick={() => setEditing(true)} icon={<ClipboardCheck className="size-4" />}>
            {a.final_decision ? "Change decision" : "Override recommendation"}
          </Button>
        </div>
      </Card>
    );
  }

  return (
    <Card className={cx("no-print", pending && "ring-2 ring-warn/50")}>
      <CardHeader
        title={pending ? "Action required: manual review" : "Underwriter decision"}
        subtitle="Record the final decision. The model's recommendation is kept alongside it."
      />
      <form onSubmit={submit} className="space-y-4 p-5" noValidate>
        <fieldset>
          <legend className="mb-2 text-xs font-medium text-ink-2">Decision</legend>
          <div className="grid grid-cols-2 gap-2">
            {(
              [
                { v: "APPROVED", label: "Approve", Icon: CheckCircle2, on: "border-good-ink bg-good-bg text-good-ink" },
                { v: "REJECTED", label: "Reject", Icon: XCircle, on: "border-bad-ink bg-bad-bg text-bad-ink" },
              ] as const
            ).map(({ v, label, Icon, on }) => (
              <label
                key={v}
                className={cx(
                  "flex cursor-pointer items-center justify-center gap-2 rounded-lg border px-3 py-2.5 text-sm font-medium transition-colors has-[:focus-visible]:ring-2 has-[:focus-visible]:ring-brand-500",
                  decision === v ? on : "border-line text-ink-2 hover:bg-page",
                )}
              >
                <input
                  type="radio"
                  name="decision"
                  value={v}
                  checked={decision === v}
                  onChange={() => {
                    setDecision(v);
                    setErrors((e) => ({ ...e, final_decision: undefined }));
                  }}
                  className="sr-only"
                />
                <Icon className="size-4" aria-hidden /> {label}
              </label>
            ))}
          </div>
          {errors.final_decision && <p className="mt-1 text-xs text-bad-ink">{errors.final_decision}</p>}
        </fieldset>
        <div>
          <label htmlFor="reviewer_note" className="mb-1.5 block text-xs font-medium text-ink-2">
            Reason
          </label>
          <textarea
            id="reviewer_note"
            rows={4}
            maxLength={2000}
            value={note}
            onChange={(e) => {
              setNote(e.target.value);
              setErrors((er) => ({ ...er, reviewer_note: undefined }));
            }}
            placeholder="e.g. Verified employment and two years of payslips; existing debt is a car loan ending in 4 months."
            aria-invalid={!!errors.reviewer_note || undefined}
            className={cx(
              "w-full rounded-lg border bg-surface px-3 py-2 text-sm outline-none focus:ring-2",
              errors.reviewer_note ? "border-bad focus:ring-bad/20" : "border-line focus:border-brand-500 focus:ring-brand-500/15",
            )}
          />
          {errors.reviewer_note && <p className="mt-1 text-xs text-bad-ink">{errors.reviewer_note}</p>}
        </div>
        <div className="flex justify-end gap-2">
          {!pending && (
            <Button variant="ghost" onClick={() => setEditing(false)}>
              Cancel
            </Button>
          )}
          <Button type="submit" loading={saving} variant={decision === "REJECTED" ? "danger" : decision === "APPROVED" ? "success" : "primary"}>
            {decision === "REJECTED" ? "Confirm rejection" : decision === "APPROVED" ? "Confirm approval" : "Save decision"}
          </Button>
        </div>
      </form>
    </Card>
  );
}

export default function ApplicationDetail() {
  const { id } = useParams();
  const { data, error, loading, reload, setData } = useApi(() => api.getAssessment(id!), [id]);

  return (
    <>
      <Link to="/applications" className="no-print mb-4 inline-flex items-center gap-1 text-sm text-ink-2 hover:text-ink">
        <ArrowLeft className="size-4" aria-hidden /> Applications
      </Link>
      {loading ? (
        <Spinner />
      ) : error ? (
        <Card>
          <ErrorState error={error} onRetry={reload} />
        </Card>
      ) : data ? (
        <>
          <PageHeader
            title={`${titleCase(data.name)} — application #${data.id}`}
            description={`Submitted ${fmtDateTime(data.created_at)}`}
            actions={
              <Button variant="secondary" icon={<Printer className="size-4" />} onClick={() => window.print()}>
                Print
              </Button>
            }
          />
          <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_340px]">
            <AssessmentReport a={data} />
            <div className="space-y-4 xl:sticky xl:top-8 xl:h-fit">
              <ReviewPanel key={`${data.id}-${data.reviewed_at}`} a={data} onSaved={setData} />
            </div>
          </div>
        </>
      ) : null}
    </>
  );
}
