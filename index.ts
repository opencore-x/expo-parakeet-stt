import { NativeModule, requireOptionalNativeModule } from 'expo';

import type {
  ParakeetPrepareOptions,
  ParakeetStartOptions,
  ParakeetSttEvents,
} from './src/ParakeetStt.types';

declare class ParakeetSttModule extends NativeModule<ParakeetSttEvents> {
  /** True once the models are downloaded AND loaded into CoreML. */
  readonly isReady: boolean;
  /** True while the mic is open. */
  readonly isRecording: boolean;
  /** True when the ANE rejected the encoder and it loaded on CPU instead (slower). */
  readonly loadedOnCpuOnly: boolean;

  /** Download (first run) and load the models. Safe to call repeatedly; resolves immediately
   *  once ready. Emits `onDownloadProgress` during the initial fetch. */
  prepare(options?: ParakeetPrepareOptions): Promise<void>;
  /** Open the mic and start streaming. Partials arrive via `onPartial`. */
  start(options?: ParakeetStartOptions): Promise<void>;
  /** Close the mic and commit — `onFinal` fires with the transcript. */
  stop(): Promise<void>;
  /** Close the mic and discard (barge-in / cancel). No `onFinal`. */
  abort(): Promise<void>;
  /** Unload the models and free memory. */
  dispose(): Promise<void>;
  /**
   * Unload, then delete the downloaded CoreML bundles (~215 MB on disk). FluidAudio never refetches a
   * file it can see, so this is the only way to recover from a download that stopped partway.
   */
  clearModelCache(): Promise<void>;
}

// Null where the binary has no such module (Android, or a build made before it was added). A
// require that throws here is reported as fatal by Metro, even inside a caller's `try`.
export default requireOptionalNativeModule<ParakeetSttModule>('ParakeetStt');

export * from './src/ParakeetStt.types';
