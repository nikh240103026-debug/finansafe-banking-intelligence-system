import { useEffect, useMemo, useRef, useState, type FormEvent, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, Calculator, FileSearch, Printer, RotateCcw, Wand2 } from "lucide-react";
import { api, ApiError } from "../lib/api";
import type { Assessment, AssessmentInput } from "../lib/types";
import { fmtMoney } from "../lib/format";
import { Button, Card, EmptyState, Field, Input, PageHeader, cx } from "../components/ui";
import AssessmentReport from "../components/AssessmentReport";
import { useToast } from "../components/Toast";
import { useSystem } from "../components/SystemContext";

/** Form values are kept as strings so inputs can be partially typed. Ratios are entered as percentages. */
type FormState = {
  name: string;
  age: string;
  dependents: string;
  monthly_income: string;
  annual_income: string;
  spending_score: string;
  debt_ratio_pct: string;
  utilization_pct: string;
  credit_lines: string;
  real_estate_loans: string;
  late_30_59: string;
  late_60_89: string;
  late_90: string;
  loan_amount: string;
};

const EMPTY: FormState = {
  name: "",
  age: "",
  dependents: "0",
  monthly_income: "",
  annual_income: "",
  spending_score: "50",
  debt_ratio_pct: "",
  utilization_pct: "",
  credit_lines: "5",
  real_estate_loans: "0",
  late_30_59: "0",
  late_60_89: "0",
  late_90: "0",
  loan_amount: "",
};

const SAMPLES: { label: string; values: FormState }[] = [
  {
    label: "Strong profile",
    values: { ...EMPTY, name: "Priya Sharma", age: "41", dependents: "1", monthly_income: "9500", annual_income: "114000", spending_score: "25", debt_ratio_pct: "18", utilization_pct: "12", credit_lines: "7", real_estate_loans: "1", loan_amount: "60000" },
  },
  {
    label: "Borderline",
    values: { ...EMPTY, name: "Daniel Okoro", age: "31", dependents: "1", monthly_income: "4500", annual_income: "54000", spending_score: "62", debt_ratio_pct: "40", utilization_pct: "62", credit_lines: "8", real_estate_loans: "1", late_30_59: "1", loan_amount: "150000" },
  },
  {
    label: "High risk",
    values: { ...EMPTY, name: "Mark Reynolds", age: "24", dependents: "3", monthly_income: "2100", annual_income: "25200", spending_score: "88", debt_ratio_pct: "85", utilization_pct: "92", credit_lines: "3", late_30_59: "2", late_60_89: "1", late_90: "1", loan_amount: "90000" },
  },
];

type Rule = { label: string; min: number; max: number; int?: boolean; optional?: boolean };
const RULES: Record<Exclude<keyof FormState, "name">, Rule> = {
  age: { label: "Age", min: 18, max: 100, int: true },
  dependents: { label: "Dependents", min: 0, max: 20, int: true },
  monthly_income: { label: "Monthly income", min: 1, max: 10_000_000 },
  annual_income: { label: "Annual income", min: 1, max: 120_000_000 },
  spending_score: { label: "Spending score", min: 1, max: 100, int: true },
  debt_ratio_pct: { label: "Debt ratio", min: 0, max: 1000 },
  utilization_pct: { label: "Utilization", min: 0, max: 500 },
  credit_lines: { label: "Credit lines", min: 0, max: 100, int: true },
  real_estate_loans: { label: "Real-estate loans", min: 0, max: 50, int: true },
  late_30_59: { label: "Late payments", min: 0, max: 99, int: true },
  late_60_89: { label: "Late payments", min: 0, max: 99, int: true },
  late_90: { label: "Late payments", min: 0, max: 99, int: true },
  loan_amount: { label: "Loan amount", min: 1, max: 1_000_000_000 },
};

/** Maps API field names to form field names for server-side validation errors. */
const API_TO_FORM: Record<string, keyof FormState> = { debt_ratio: "debt_ratio_pct", utilization: "utilization_pct" };

function validate(f: FormState): Partial<Record<keyof FormState, string>> {
  const errors: Partial<Record<keyof FormState, string>> = {};
  if (!f.name.trim()) errors.name = "Enter the applicant's name.";
  else if (f.name.trim().length > 100) errors.name = "Keep the name under 100 characters.";
  for (const [key, rule] of Object.entries(RULES) as [keyof typeof RULES, Rule][]) {
    const raw = f[key].trim();
    if (raw === "") {
      errors[key] = "Required.";
      continue;
    }
    const n = Number(raw);
    if (!Number.isFinite(n)) errors[key] = "Enter a number.";
    else if (rule.int && !Number.isInteger(n)) errors[key] = "Enter a whole number.";
    else if (n < rule.min || n > rule.max) errors[key] = `Must be between ${rule.min.toLocaleString()} and ${rule.max.toLocaleString()}.`;
  }
  return errors;
}

function toPayload(f: FormState): AssessmentInput {
  return {
    name: f.name.trim(),
    age: Number(f.age),
    dependents: Number(f.dependents),
    monthly_income: Number(f.monthly_income),
    annual_income: Number(f.annual_income),
    spending_score: Number(f.spending_score),
    debt_ratio: Number(f.debt_ratio_pct) / 100,
    utilization: Number(f.utilization_pct) / 100,
    credit_lines: Number(f.credit_lines),
    real_estate_loans: Number(f.real_estate_loans),
    late_30_59: Number(f.late_30_59),
    late_60_89: Number(f.late_60_89),
    late_90: Number(f.late_90),
    loan_amount: Number(f.loan_amount),
  };
}

const DRAFT_KEY = "finansafe.assessment-draft";
function loadDraft(): { form: FormState; annualTouched: boolean } | null {
  try {
    const raw = sessionStorage.getItem(DRAFT_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

function Section({ title, description, children }: { title: string; description?: string; children: ReactNode }) {
  return (
    <fieldset className="border-t border-line px-5 py-5 first:border-t-0">
      <legend className="sr-only">{title}</legend>
      <p className="text-sm font-semibold text-ink" aria-hidden>
        {title}
      </p>
      {description && <p className="mt-0.5 text-xs text-ink-2">{description}</p>}
      <div className="mt-4 grid grid-cols-2 gap-4 sm:grid-cols-6">{children}</div>
    </fieldset>
  );
}

export default function NewAssessment() {
  const draft = useMemo(loadDraft, []);
  const [form, setForm] = useState<FormState>(draft?.form ?? EMPTY);
  const [annualTouched, setAnnualTouched] = useState(draft?.annualTouched ?? false);
  const [errors, setErrors] = useState<Partial<Record<keyof FormState, string>>>({});
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState<Assessment | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const resultRef = useRef<HTMLDivElement>(null);
  const toast = useToast();
  const { system } = useSystem();
  const defaultModel = system?.models.default;
  const modelsMissing = system && (!(defaultModel?.loaded || defaultModel?.lazy) || !system.models.segment.loaded);

  useEffect(() => {
    try {
      sessionStorage.setItem(DRAFT_KEY, JSON.stringify({ form, annualTouched }));
    } catch {
      /* storage unavailable — drafts are a convenience only */
    }
  }, [form, annualTouched]);

  const set = (key: keyof FormState) => (e: React.ChangeEvent<HTMLInputElement>) => {
    const value = e.target.value;
    setForm((f) => {
      const next = { ...f, [key]: value };
      if (key === "monthly_income" && !annualTouched) {
        const n = Number(value);
        next.annual_income = value && Number.isFinite(n) ? String(Math.round(n * 12)) : "";
      }
      return next;
    });
    if (key === "annual_income") setAnnualTouched(true);
    if (errors[key]) setErrors((er) => ({ ...er, [key]: undefined }));
  };

  const fieldProps = (key: keyof FormState) => ({
    id: key,
    name: key,
    value: form[key],
    onChange: set(key),
    invalid: !!errors[key],
    inputMode: "decimal" as const,
  });

  const monthly = Number(form.monthly_income);
  const loan = Number(form.loan_amount);
  const lti = monthly > 0 && loan > 0 ? loan / (monthly * 12) : null;

  async function submit(e: FormEvent) {
    e.preventDefault();
    setFormError(null);
    const errs = validate(form);
    setErrors(errs);
    const firstInvalid = Object.keys(errs)[0];
    if (firstInvalid) {
      document.getElementById(firstInvalid)?.focus();
      return;
    }
    setSubmitting(true);
    try {
      const a = await api.createAssessment(toPayload(form));
      setResult(a);
      toast("success", `Assessment saved for ${a.name} — application #${a.id}.`);
      requestAnimationFrame(() => resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }));
    } catch (err) {
      if (err instanceof ApiError && Object.keys(err.fields).length) {
        const mapped: Partial<Record<keyof FormState, string>> = {};
        for (const [k, v] of Object.entries(err.fields)) mapped[API_TO_FORM[k] ?? (k as keyof FormState)] = v;
        setErrors(mapped);
      }
      setFormError((err as Error).message);
    } finally {
      setSubmitting(false);
    }
  }

  function reset() {
    setForm(EMPTY);
    setAnnualTouched(false);
    setErrors({});
    setResult(null);
    setFormError(null);
    document.getElementById("name")?.focus();
  }

  return (
    <>
      <PageHeader
        title="New credit assessment"
        description="Score a loan application with the default-prediction model, the behavioral rules engine and customer segmentation."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <span className="flex items-center gap-1 text-xs text-ink-3">
              <Wand2 className="size-3.5" aria-hidden /> Sample:
            </span>
            {SAMPLES.map((s) => (
              <Button
                key={s.label}
                size="sm"
                variant="secondary"
                onClick={() => {
                  setForm(s.values);
                  setAnnualTouched(false);
                  setErrors({});
                }}
              >
                {s.label}
              </Button>
            ))}
          </div>
        }
      />

      {modelsMissing && (
        <div className="mb-4 rounded-lg border border-warn/40 bg-warn-bg px-4 py-3 text-sm text-warn-ink" role="alert">
          The credit models are not loaded on the server, so assessments can't be scored. Check the <Link to="/models" className="font-medium underline">Models</Link> page.
        </div>
      )}

      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <Card className="no-print h-fit">
          <form onSubmit={submit} noValidate>
            <Section title="Applicant">
              <Field label="Full name" htmlFor="name" error={errors.name} className="col-span-2 sm:col-span-4">
                <Input {...fieldProps("name")} inputMode="text" autoComplete="off" placeholder="e.g. Jane Doe" />
              </Field>
              <Field label="Age" htmlFor="age" error={errors.age} className="sm:col-span-1">
                <Input {...fieldProps("age")} inputMode="numeric" placeholder="35" />
              </Field>
              <Field label="Dependents" htmlFor="dependents" error={errors.dependents} className="sm:col-span-1">
                <Input {...fieldProps("dependents")} inputMode="numeric" />
              </Field>
            </Section>

            <Section title="Income & spending">
              <Field label="Monthly income" htmlFor="monthly_income" error={errors.monthly_income} className="col-span-2 sm:col-span-3">
                <Input {...fieldProps("monthly_income")} prefix="$" placeholder="5,000" />
              </Field>
              <Field
                label="Annual income"
                htmlFor="annual_income"
                error={errors.annual_income}
                hint={annualTouched ? "Edited manually. Used for segmentation." : "Auto-filled as 12 × monthly income."}
                className="col-span-2 sm:col-span-3"
              >
                <Input {...fieldProps("annual_income")} prefix="$" placeholder="60,000" />
              </Field>
              <Field
                label={`Spending score — ${form.spending_score || "—"}`}
                htmlFor="spending_score"
                error={errors.spending_score}
                hint="1 = very conservative spender, 100 = very high discretionary spending."
                className="col-span-2 sm:col-span-6"
              >
                <input
                  id="spending_score"
                  type="range"
                  min={1}
                  max={100}
                  value={form.spending_score}
                  onChange={set("spending_score")}
                  className="h-10 w-full cursor-pointer accent-brand-700"
                />
              </Field>
            </Section>

            <Section title="Credit profile" description="Ratios are entered as percentages.">
              <Field label="Debt-to-income ratio" htmlFor="debt_ratio_pct" error={errors.debt_ratio_pct} hint="Monthly debt payments ÷ monthly income." className="col-span-1 sm:col-span-3">
                <Input {...fieldProps("debt_ratio_pct")} suffix="%" placeholder="35" />
              </Field>
              <Field label="Revolving utilization" htmlFor="utilization_pct" error={errors.utilization_pct} hint="Card balances ÷ credit limits." className="col-span-1 sm:col-span-3">
                <Input {...fieldProps("utilization_pct")} suffix="%" placeholder="30" />
              </Field>
              <Field label="Open credit lines & loans" htmlFor="credit_lines" error={errors.credit_lines} className="col-span-1 sm:col-span-3">
                <Input {...fieldProps("credit_lines")} inputMode="numeric" />
              </Field>
              <Field label="Real-estate loans" htmlFor="real_estate_loans" error={errors.real_estate_loans} className="col-span-1 sm:col-span-3">
                <Input {...fieldProps("real_estate_loans")} inputMode="numeric" />
              </Field>
            </Section>

            <Section title="Payment history" description="Number of times past due in the last two years.">
              <Field label="30–59 days" htmlFor="late_30_59" error={errors.late_30_59} className="col-span-1 sm:col-span-2">
                <Input {...fieldProps("late_30_59")} inputMode="numeric" />
              </Field>
              <Field label="60–89 days" htmlFor="late_60_89" error={errors.late_60_89} className="col-span-1 sm:col-span-2">
                <Input {...fieldProps("late_60_89")} inputMode="numeric" />
              </Field>
              <Field label="90+ days" htmlFor="late_90" error={errors.late_90} className="col-span-2 sm:col-span-2">
                <Input {...fieldProps("late_90")} inputMode="numeric" />
              </Field>
            </Section>

            <Section title="Loan request">
              <Field
                label="Loan amount"
                htmlFor="loan_amount"
                error={errors.loan_amount}
                className="col-span-2 sm:col-span-6"
                hint={
                  lti != null ? (
                    <span className={cx("inline-flex items-center gap-1", lti > 5 ? "text-bad-ink" : lti > 3 ? "text-warn-ink" : "text-ink-2")}>
                      <Calculator className="size-3.5" aria-hidden />
                      {lti.toFixed(2)}× annual income
                      {lti > 5 ? " — exceeds the 5× policy limit and will be rejected." : lti > 3 ? " — above 3×, adds behavioral risk." : ""}
                    </span>
                  ) : (
                    "Policy limit: 5× annual income."
                  )
                }
              >
                <Input {...fieldProps("loan_amount")} prefix="$" placeholder="50,000" />
              </Field>
            </Section>

            <div className="flex flex-col-reverse gap-3 border-t border-line px-5 py-4 sm:flex-row sm:items-center sm:justify-between">
              <Button variant="ghost" onClick={reset} icon={<RotateCcw className="size-4" />}>
                Clear form
              </Button>
              <Button type="submit" loading={submitting} disabled={!!modelsMissing} icon={<FileSearch className="size-4" />}>
                {submitting ? "Scoring…" : "Run assessment"}
              </Button>
            </div>
            {formError && (
              <p className="border-t border-line bg-bad-bg px-5 py-3 text-sm text-bad-ink" role="alert">
                {formError}
              </p>
            )}
          </form>
        </Card>

        <div ref={resultRef} className="scroll-mt-20 xl:sticky xl:top-8 xl:h-fit">
          {result ? (
            <div className="space-y-4">
              <div className="no-print flex flex-wrap items-center justify-between gap-2">
                <p className="text-xs text-ink-2">
                  Scored in {result.processing_ms ?? "—"} ms · loan {fmtMoney(result.loan_amount)}
                </p>
                <div className="flex gap-2">
                  <Button size="sm" variant="secondary" icon={<Printer className="size-3.5" />} onClick={() => window.print()}>
                    Print report
                  </Button>
                  <Link
                    to={`/applications/${result.id}`}
                    className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-brand-700 px-3 text-xs font-medium text-white hover:bg-brand-800"
                  >
                    Open application <ArrowRight className="size-3.5" aria-hidden />
                  </Link>
                </div>
              </div>
              <AssessmentReport a={result} />
            </div>
          ) : (
            <Card className="border-dashed">
              <EmptyState
                icon={<FileSearch className="size-5" />}
                title="No assessment yet"
                body="Fill in the application and run the assessment. The decision, risk scores and the factors behind them will appear here."
              />
            </Card>
          )}
        </div>
      </div>
    </>
  );
}
