export const REMOTE_MODEL_TRANSFER_PREFIX = '[[IRW_MODEL_TRANSFER]]';

export const isRemoteModelTransferMessage = (message: string): boolean =>
  message.startsWith(REMOTE_MODEL_TRANSFER_PREFIX);
