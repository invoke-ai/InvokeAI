import i18next from 'i18next';

/** Compact relative timestamps in the active language; expects ISO strings. */

const DIVISIONS: { amount: number; unit: Intl.RelativeTimeFormatUnit }[] = [
  { amount: 60, unit: 'second' },
  { amount: 60, unit: 'minute' },
  { amount: 24, unit: 'hour' },
  { amount: 7, unit: 'day' },
  { amount: 4.345, unit: 'week' },
  { amount: 12, unit: 'month' },
  { amount: Number.POSITIVE_INFINITY, unit: 'year' },
];

const formatters = new Map<string, Intl.RelativeTimeFormat>();

const getFormatter = (locale: string): Intl.RelativeTimeFormat => {
  let formatter = formatters.get(locale);

  if (!formatter) {
    formatter = new Intl.RelativeTimeFormat(locale, { numeric: 'auto' });
    formatters.set(locale, formatter);
  }

  return formatter;
};

export const formatRelativeTime = (timestamp: string): string => {
  const date = new Date(timestamp);

  if (Number.isNaN(date.getTime())) {
    return '';
  }

  const formatter = getFormatter(i18next.resolvedLanguage ?? 'en');
  let duration = (date.getTime() - Date.now()) / 1000;

  for (const division of DIVISIONS) {
    // Check the rounded value too: 59.6 seconds would otherwise print "60 seconds ago" instead of "1 minute ago".
    if (Math.abs(duration) < division.amount && Math.round(Math.abs(duration)) < division.amount) {
      return formatter.format(Math.round(duration), division.unit);
    }

    duration /= division.amount;
  }

  return '';
};
