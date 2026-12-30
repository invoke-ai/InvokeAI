export const MODIFIER_ORDER = ['mod', 'ctrl', 'meta', 'shift', 'alt'] as const;
export type Modifier = (typeof MODIFIER_ORDER)[number];
export interface PhysicalShortcut {
  code: string;
  modifiers: readonly Modifier[];
  label: string;
}
export type SavedShortcut = PhysicalShortcut | { legacy: string; reason: 'unknown' | 'conflict' };

// Keep the account preference's string-array schema. The final field may itself contain "+" or ":".
const PREFIX = '@1:';
export const encodeShortcut = (shortcut: SavedShortcut): string =>
  'legacy' in shortcut
    ? `${PREFIX}!${shortcut.reason}:${shortcut.legacy}`
    : `${PREFIX}${shortcut.modifiers.join('+')}:${shortcut.code}:${shortcut.label}`;

export const decodeShortcut = (value: string): SavedShortcut | string => {
  if (!value.startsWith(PREFIX)) {
    return value;
  }
  const payload = value.slice(PREFIX.length);
  const issue = /^!(unknown|conflict):(.*)$/s.exec(payload);
  if (issue) {
    return { legacy: issue[2]!, reason: issue[1] === 'conflict' ? 'conflict' : 'unknown' };
  }
  const fields = /^([^:]*):([A-Za-z][A-Za-z0-9]*):(.+)$/s.exec(payload);
  if (fields) {
    const parts = fields[1]!.split('+');
    const modifiers = MODIFIER_ORDER.filter((modifier) => parts.includes(modifier));
    if (modifiers.join('+') === fields[1]) {
      return { code: fields[2]!, label: fields[3]!, modifiers };
    }
  }
  return { legacy: value, reason: 'unknown' };
};
