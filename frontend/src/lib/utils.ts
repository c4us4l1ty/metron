import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function formatNumber(value: unknown, digits = 4): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return String(value ?? "—");
  if (value === 0) return "0";
  const magnitude = Math.abs(value);
  if (magnitude >= 1e6 || magnitude < 1e-4) return value.toExponential(2);
  const fixed = value.toFixed(digits);
  // Only trim zeros that sit after a decimal point. Trimming a bare integer
  // would corrupt it: "100".replace(/0+$/, "") === "1".
  if (!fixed.includes(".")) return fixed;
  return fixed.replace(/0+$/, "").replace(/\.$/, "");
}

export function formatTime(seconds: number | null | undefined): string {
  if (!seconds) return "—";
  const date = new Date(seconds * 1000);
  if (Number.isNaN(date.getTime())) return "—";
  return date.toLocaleString();
}

export function prettyJson(value: unknown): string {
  return JSON.stringify(value, null, 2);
}

export interface NumericFieldSpec {
  /** Shown verbatim in the error, e.g. `confidence_level`. */
  label: string;
  raw: string;
  /** Reject values like `2.5` when only whole numbers are accepted. */
  integer?: boolean;
  /** An empty box is allowed and yields `undefined` (field omitted from the request). */
  optional?: boolean;
}

/**
 * Parse a group of free-text numeric inputs before they are serialised.
 *
 * `Number("")` is `0` and `Number("abc")` is `NaN`; `JSON.stringify` turns
 * `NaN` into `null`. Both used to reach the API as if they were real values
 * (an emptied box silently became `0`, a typo became `null`). This collects
 * every problem at once so the form can report them in one place.
 */
export function readNumericFields(specs: NumericFieldSpec[]): {
  values: Array<number | undefined>;
  error: string | null;
} {
  const values: Array<number | undefined> = [];
  const errors: string[] = [];
  for (const spec of specs) {
    const text = spec.raw.trim();
    let value: number | undefined;
    if (!text) {
      if (!spec.optional) errors.push(`${spec.label} is required`);
    } else {
      const parsed = Number(text);
      if (!Number.isFinite(parsed)) {
        errors.push(`${spec.label} must be a number — got "${text}"`);
      } else if (spec.integer && !Number.isInteger(parsed)) {
        errors.push(`${spec.label} must be a whole number — got "${text}"`);
      } else {
        value = parsed;
      }
    }
    // Always push so `values` stays index-aligned with `specs`; callers that
    // see `error` bail out before reading it.
    values.push(value);
  }
  return { values, error: errors.length ? errors.join("; ") : null };
}

/**
 * Parse a 4-number box such as a bounding box or region.
 *
 * Accepts `[40, 50, 32, 32]`, `40, 50, 32, 32` and `40 50 32 32`. Building
 * `{"bbox": <input>}` and calling `JSON.parse` on it produced messages like
 * `Expected property name or '}' in JSON at position 8` for the very common
 * case of typing the numbers without brackets.
 */
export function parseNumberList(
  raw: string,
  label: string,
): { value: number[] | null; error: string | null } {
  const text = raw.trim();
  if (!text) return { value: null, error: `${label} is required` };
  const inner = text.startsWith("[") && text.endsWith("]") ? text.slice(1, -1) : text;
  const parts = inner.split(/[,\s]+/).filter(Boolean);
  if (parts.length === 0) return { value: null, error: `${label} needs at least one number` };
  const numbers: number[] = [];
  for (const part of parts) {
    const parsed = Number(part);
    if (!Number.isFinite(parsed)) {
      return { value: null, error: `${label} must be a list of numbers — got "${text}"` };
    }
    numbers.push(parsed);
  }
  return { value: numbers, error: null };
}
