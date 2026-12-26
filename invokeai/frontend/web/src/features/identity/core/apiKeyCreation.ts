// Python's printable-name rule excludes Unicode separators (except ASCII space) and other non-printable categories.
export const normalizeApiKeyName = (value: unknown): string | null => {
  if (typeof value !== 'string') {
    return null;
  }
  const name = value.trim();
  return name && Array.from(name).length <= 128 && /^[\p{L}\p{M}\p{N}\p{P}\p{S} ]+$/u.test(name) ? name : null;
};

export const isApiKeyLifetimeValid = (days: number, maxDays: number): boolean =>
  Number.isInteger(maxDays) && maxDays >= 1 && maxDays <= 365 && Number.isInteger(days) && days >= 1 && days <= maxDays;
