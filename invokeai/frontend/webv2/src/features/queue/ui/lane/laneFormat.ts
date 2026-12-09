const RELATIVE_UNITS: readonly [Intl.RelativeTimeFormatUnit, number][] = [
  ['day', 86_400],
  ['hour', 3_600],
  ['minute', 60],
  ['second', 1],
];

export const formatTimeAgo = (timestamp: string, language: string, now: number): string | null => {
  const seconds = (now - Date.parse(timestamp)) / 1_000;

  if (!Number.isFinite(seconds)) {
    return null;
  }

  const format = new Intl.RelativeTimeFormat(language, { numeric: 'auto', style: 'narrow' });
  const [unit, size] = RELATIVE_UNITS.find(([, unitSeconds]) => Math.abs(seconds) >= unitSeconds) ?? ['second', 1];

  return format.format(-Math.floor(Math.max(0, seconds) / size), unit);
};
