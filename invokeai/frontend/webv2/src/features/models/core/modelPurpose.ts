/** The first sentence of a model description, which by convention says what the model is for; empty without one. */
export const getModelPurpose = (description: string | null | undefined): string => {
  const text = (description ?? '').trim();
  const end = text.search(/[.!?](?:\s|$)/);
  return end === -1 ? text : text.slice(0, end + 1);
};
