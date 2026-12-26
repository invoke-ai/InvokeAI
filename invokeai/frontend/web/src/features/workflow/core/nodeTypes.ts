/** The node types the batch planner and the generators replace at submit time, so none of them reaches the backend. */

export const BATCH_COLLECTION_FIELDS = {
  float_batch: 'floats',
  image_batch: 'images',
  integer_batch: 'integers',
  string_batch: 'strings',
} as const;

export const GENERATOR_OUTPUT_FIELDS = {
  float_generator: 'floats',
  image_generator: 'images',
  integer_generator: 'integers',
  string_generator: 'strings',
} as const;

export type WorkflowBatchNodeType = keyof typeof BATCH_COLLECTION_FIELDS;
export type WorkflowGeneratorNodeType = keyof typeof GENERATOR_OUTPUT_FIELDS;

export const isWorkflowBatchNodeType = (type: string): type is WorkflowBatchNodeType =>
  Object.hasOwn(BATCH_COLLECTION_FIELDS, type);

export const isWorkflowGeneratorNodeType = (type: string): type is WorkflowGeneratorNodeType =>
  Object.hasOwn(GENERATOR_OUTPUT_FIELDS, type);

/** Batch and generator nodes never reach the backend graph; the batch planner turns them into batch groups. */
export const isExecutableInvocationType = (type: string): boolean =>
  !isWorkflowBatchNodeType(type) && !isWorkflowGeneratorNodeType(type);
