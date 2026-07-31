/** Streaming chunk size of the Parakeet EOU encoder — how much audio it consumes per step, and
 *  so how soon words appear. Each is a separate ~430 MB download, not a runtime switch. */
export type ParakeetChunkTier = '160ms' | '320ms' | '1280ms';

export interface ParakeetPrepareOptions {
  /** Defaults to `320ms`, the tier the spike measured and recommended (~5.7% WER against
   *  ~8-9% for 160ms; 1280ms buys little for a very visible delay). */
  tier?: ParakeetChunkTier;
}

export interface ParakeetStartOptions {
  /** Whether the turn may end itself. `false` leaves it open until `stop()` — plain tap-to-stop.
   *  Defaults to `true`. */
  endpointing?: boolean;
  /** How long the model must decode no new words before the turn commits. Defaults to 4000.
   *  Measured on decoded speech, not loudness, so silence in a noisy room still counts. */
  pauseMs?: number;
}

export interface ParakeetPartialEvent {
  text: string;
}

export interface ParakeetFinalEvent {
  text: string;
  /** True when the model's end-of-utterance head committed the turn rather than an explicit
   *  `stop()` — i.e. it decided you had finished talking. */
  endpointed: boolean;
}

export interface ParakeetErrorEvent {
  message: string;
}

export interface ParakeetProgressEvent {
  /** 0..1 while the model downloads. Not linear in bytes — it reads ~48% with 98% of the
   *  bytes already on disk, so don't drive a "time remaining" estimate off it. */
  progress: number;
}

export type ParakeetSttEvents = {
  onPartial: (event: ParakeetPartialEvent) => void;
  onFinal: (event: ParakeetFinalEvent) => void;
  onError: (event: ParakeetErrorEvent) => void;
  onDownloadProgress: (event: ParakeetProgressEvent) => void;
};
