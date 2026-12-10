/**
 * A rounded control sitting just inside a rounded surface needs the larger radius on the outside; otherwise the gap
 * between the two corners pinches. Concentric is outer = inner + inset; the three-step radius scale cannot hit that
 * exactly, so this check rejects only the visible failure: an outer corner as tight as, or tighter than, the corner
 * it wraps.
 */

/** Past this inset the corners read as separate shapes, so their radii no longer need to relate. */
export const MAX_CORNER_INSET_PX = 8;

const CORNERS = /** @type {const} */ (['top-left', 'top-right', 'bottom-right', 'bottom-left']);

/**
 * Runs in the page; must stay self-contained. Returns each rounded element with the nearest painted ancestor it sits
 * on, because only a painted ancestor shows a corner.
 */
export const collectRoundedBoxes = () => {
  const radiiOf = (style) =>
    [
      style.borderTopLeftRadius,
      style.borderTopRightRadius,
      style.borderBottomRightRadius,
      style.borderBottomLeftRadius,
    ].map((value) => Number.parseFloat(value) || 0);
  const hasBackground = (style) =>
    style.backgroundImage !== 'none' || !/^(?:transparent|rgba\(0, 0, 0, 0\))$/u.test(style.backgroundColor);
  const hasClearBorder = (style) => /^(?:transparent|rgba\(0, 0, 0, 0\))$/u.test(style.borderTopColor);
  const isFilled = (element, style) => element.matches('img, video, canvas') || hasBackground(style);
  const isPainted = (style) =>
    hasBackground(style) || Number.parseFloat(style.borderTopWidth) > 0 || style.boxShadow !== 'none';
  const describe = (element) => {
    const attributes = [...element.attributes]
      .filter(({ name }) => name.startsWith('data-') || name === 'role' || name === 'aria-label')
      .slice(0, 4)
      .map(({ name, value }) => (value ? `[${name}="${value.slice(0, 40)}"]` : `[${name}]`));
    const text = element.textContent?.trim().replaceAll(/\s+/gu, ' ').slice(0, 30);

    return `${element.tagName.toLowerCase()}${attributes.join('')}${text ? ` "${text}"` : ''}`;
  };
  // A fill clipped inside its own transparent border shows the border's inner curve, not the element's.
  const isInsetFill = (style) =>
    hasClearBorder(style) && style.backgroundClip === 'padding-box' && Number.parseFloat(style.borderTopWidth) > 0;
  // Rects are in screen pixels but computed lengths are not, so a zoomed surface (the workflow editor) rescales them.
  // The outer box is its padding edge: a child flush inside a border shares the border's inner curve.
  const boxOf = (element, style, { insideBorder = false } = {}) => {
    const rect = element.getBoundingClientRect();
    // `offsetWidth` is rounded, so a sub-pixel difference is not a zoom.
    const scale = Math.abs(rect.width - element.offsetWidth) < 1 ? 1 : rect.width / element.offsetWidth;
    const [top, right, bottom, left] = insideBorder
      ? [style.borderTopWidth, style.borderRightWidth, style.borderBottomWidth, style.borderLeftWidth].map(
          (width) => (Number.parseFloat(width) || 0) * scale
        )
      : [0, 0, 0, 0];

    // Per corner, how far the border moves the padding edge's curve in from the outer radius.
    const borders = [Math.max(top, left), Math.max(top, right), Math.max(bottom, right), Math.max(bottom, left)];

    return {
      // An inset fill's radii are already the inner curve.
      borders: isInsetFill(style) ? [0, 0, 0, 0] : borders,
      bottom: rect.bottom - bottom,
      isFilled: isFilled(element, style),
      label: describe(element),
      left: rect.left + left,
      radii: radiiOf(style).map((radius, corner) =>
        isInsetFill(style) ? Math.max(0, radius * scale - borders[corner]) : radius * scale
      ),
      right: rect.right - right,
      top: rect.top + top,
    };
  };
  const pairs = [];

  for (const element of document.body.querySelectorAll('*')) {
    if (!(element instanceof HTMLElement) || element.offsetWidth === 0) {
      continue;
    }

    const style = getComputedStyle(element);

    if (!radiiOf(style).some((radius) => radius > 0) || style.visibility !== 'visible' || !element.checkVisibility()) {
      continue;
    }

    for (
      let ancestor = element.parentElement;
      ancestor && ancestor !== document.body;
      ancestor = ancestor.parentElement
    ) {
      const ancestorStyle = getComputedStyle(ancestor);

      if (isPainted(ancestorStyle)) {
        pairs.push({
          inner: boxOf(element, style, { insideBorder: isInsetFill(style) }),
          outer: boxOf(ancestor, ancestorStyle, { insideBorder: true }),
        });
        break;
      }
    }
  }

  return pairs;
};

/** Corners whose inner radius reaches or exceeds the outer one while sitting within `MAX_CORNER_INSET_PX` of it. */
export const findPinchedCorners = (pairs) => {
  const findings = new Map();

  // Browsers draw at most half the box, so a pill compares by its visible curve, not a 9999px token.
  const drawnRadii = ({ bottom, left, radii, right, top }) =>
    radii.map((radius) => Math.min(radius, (right - left) / 2, (bottom - top) / 2));

  for (const { inner, outer } of pairs) {
    const [innerRadii, outerRadii] = [drawnRadii(inner), drawnRadii(outer)];
    const insets = [
      [inner.left - outer.left, inner.top - outer.top],
      [outer.right - inner.right, inner.top - outer.top],
      [outer.right - inner.right, outer.bottom - inner.bottom],
      [inner.left - outer.left, outer.bottom - inner.bottom],
    ];

    insets.forEach(([x, y], corner) => {
      const innerRadius = innerRadii[corner];
      const outerRadius = outerRadii[corner];
      const inset = Math.max(x, y);

      // A square outer has no curve to pinch against.
      if (innerRadius === 0 || outerRadius === 0 || inset > MAX_CORNER_INSET_PX) {
        return;
      }

      const isFlush = Math.abs(x) < 0.5 && Math.abs(y) < 0.5;
      // A fill flush inside a border follows the border's inner curve; rounder, it leaves wedges of the surface behind
      // it. A pixel of difference does not show.
      const isWedged = isFlush && inner.isFilled && innerRadius > Math.max(0, outerRadius - outer.borders[corner]) + 1;
      const isPinched = Math.min(x, y) >= 0.5 && outerRadius <= innerRadius;

      if (isWedged || isPinched) {
        const key = `${outer.label} > ${inner.label}`;
        findings.set(
          key,
          findings.get(key) ??
            `${key}: ${CORNERS[corner]} outer ${outerRadius.toFixed(1)}px wraps inner ${innerRadius.toFixed(1)}px at ${inset.toFixed(1)}px inset`
        );
      }
    });
  }

  return [...findings.values()];
};

export const assertConcentricCorners = async (page, surface) => {
  const findings = findPinchedCorners(await page.evaluate(collectRoundedBoxes));

  if (findings.length > 0) {
    throw new Error(
      [
        `${surface} has ${findings.length} pinched corner${findings.length === 1 ? '' : 's'}; the outer radius must exceed the one it wraps:`,
        ...findings.map((finding) => `  ${finding}`),
      ].join('\n')
    );
  }
};
