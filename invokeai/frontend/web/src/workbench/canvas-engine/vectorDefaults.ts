// Factories need these defaults without evaluating the runtime contract tables through the public facade.
export const DEFAULT_VECTOR_GUIDE_COLOR = '#5aafff';
export const DEFAULT_VECTOR_STROKE_COLOR = '#000000';
export const DEFAULT_VECTOR_STROKE_WIDTH = 50;

export const resolveVectorTaperLength = ({
  traceTaper,
  traceTaperEnds,
  traceTaperLengthUnit,
  traceTaperMode,
}: {
  traceTaper?: number;
  traceTaperEnds?: boolean;
  traceTaperLengthUnit?: 'percent' | 'width';
  traceTaperMode?: 'off' | 'all' | 'marked';
}) => {
  const legacy =
    traceTaperLengthUnit === undefined &&
    (traceTaperEnds !== undefined || (traceTaperMode === undefined && traceTaper !== undefined));
  const unit = traceTaperLengthUnit ?? (legacy ? 'width' : 'percent');
  const amount = legacy
    ? (traceTaper ?? 100) * 0.6
    : Math.min(unit === 'width' ? 300 : 100, traceTaper ?? (unit === 'width' ? 60 : 100));
  return { legacy, unit, amount };
};
