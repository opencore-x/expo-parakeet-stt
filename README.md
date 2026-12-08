# expo-parakeet-stt

On-device streaming speech-to-text for **Expo on iOS**: NVIDIA **Parakeet EOU 120M** running
through [FluidAudio](https://github.com/FluidInference/FluidAudio)'s CoreML pipeline, wrapped as an
Expo module.

Words appear as you speak, there is no network call, and the model has an end-of-utterance head —
so it can tell you when the speaker stopped, rather than you guessing from a loudness threshold.

```ts
import ParakeetStt from 'expo-parakeet-stt';

// Null on Android, and in an iOS build made before the module was added.
if (ParakeetStt) {
  await ParakeetStt.prepare();               // downloads ~450 MB once, then loads from cache
  ParakeetStt.addListener('onPartial', ({ text }) => setLive(text));
  ParakeetStt.addListener('onFinal', ({ text, endpointed }) => send(text));
  await ParakeetStt.start({ endpointing: true, pauseMs: 4000 });
}
```

## Status: reference implementation, not a maintained package

This is extracted from a shipping app ([Lucidity](https://lucidity.my)) and published because
**nothing else worked**, not because we want to run a library. It is not on npm. There is no
Android. Issues and PRs are welcome but may sit; fork it freely.

The code is ~600 lines. The part worth having is the [Findings](#findings-the-part-that-cost-days)
below — the traps that cost us days, none of which are documented anywhere else.

## Why this exists

As of August 2026, if you want streaming Parakeet in React Native:

- **`@fluidinference/react-native-fluidaudio`** — the official wrapper. Still `0.1.0`, last
  published January 2026, ~73 downloads/week. Its `feedStreamingAudio` is a stub that accepts your
  audio and discards it, and it pins `FluidAudio ~> 0.7`, which predates every streaming manager.
- **`react-native-sherpa-onnx`** — real and maintained, but has no *streaming* Parakeet.
- Everything else — `react-native-parakeet`, `expo-parakeet`, `react-native-fluidaudio` — does not
  exist.

So this is a hand-written Expo module over the Swift library directly.

## Requirements

- **iOS 17+**, and **arm64 only**. FluidAudio ships no x86_64 slice, so an Intel Mac cannot run
  this in the simulator at all. Apple Silicon simulators and devices are fine.
- **Expo** with a custom dev client / prebuild. This is native code; it does not run in Expo Go.
- **~450 MB download** on first use, of which ~215 MB is kept (see [#826](https://github.com/FluidInference/FluidAudio/issues/826) — the rest is an uncompiled duplicate we delete after loading).
- English only. Parakeet EOU is an English model.

## Install

```bash
# copy the module into your app
mkdir -p modules && git clone https://github.com/opencore-x/expo-parakeet-stt modules/parakeet-stt
rm -rf modules/parakeet-stt/.git
```

Then add the config plugin to `app.json` / `app.config.js` — **this is not optional**, see below:

```json
{ "expo": { "plugins": ["./modules/parakeet-stt/app.plugin.js"] } }
```

and rebuild:

```bash
npx expo prebuild --clean && npx expo run:ios --device
```

### The plugin is load-bearing

CocoaPods trunk's newest FluidAudio is **0.7.8**, which contains none of the streaming managers.
A podspec cannot pin a dependency to a git source — only a `Podfile` can — so the plugin edits the
Podfile to pin the git tag. Without it you get `cannot find StreamingEouAsrManager in scope`, which
reads like your code is wrong rather than the dependency being eight minor versions stale.

Note also that the upstream podspec self-reports version `0.12.2` even on the `v0.15.5` tag, so it
must be pinned **by tag only**, never with a version constraint.

## API

| | |
| --- | --- |
| `prepare(opts?)` | Download (first run) and load. `{ tier?: '160ms' \| '320ms' \| '1280ms' }`, default `320ms`. Emits `onDownloadProgress`. |
| `start(opts?)` | Open the mic. `{ endpointing?: boolean, pauseMs?: number }`, defaults `true` / `4000`. |
| `stop()` / `abort()` | Commit (fires `onFinal`) / discard. |
| `dispose()` | Unload the model, free memory. |
| `clearModelCache()` | Delete the downloaded bundles. **Ship a way to call this** — see findings. |
| `isReady` / `isRecording` / `loadedOnCpuOnly` | State. |

Events: `onPartial`, `onFinal`, `onError`, `onDownloadProgress`.

### Chunk tiers

`160ms` / `320ms` / `1280ms` are separately exported encoders with the streaming config baked in —
they are distinct downloads, not a runtime switch. `320ms` is the default: FluidAudio publishes
~5.7% WER for it against ~8–9% for `160ms`, and `1280ms` buys little for a very visible delay.

## Findings (the part that cost days)

Everything here was learned on an iPhone 14 Pro against FluidAudio v0.15.5. Several are upstream
bugs we've since reported.

### int8 Parakeet Unified 0.6B does not load on an A16 — at all

Not on the Neural Engine, not on the CPU. CoreML fails to build an execution plan from complete,
correct-size weights. FluidAudio already documents the third failure (int8 under `.all` aborts
MPSGraph's MLIR pass), so on that chip there is no compute-unit setting where it works.

We lost days to this because it presents as a download problem — CoreML's message is identical
whether the bytes are short or the graph won't compile. **The way to tell them apart is to measure
the encoder's `weights/weight.bin` against the published HuggingFace size**: short means truncated
(refetching helps), full-size means it will never load (refetching cannot help, ever).

fp16 loads fine on the same device. And this module uses EOU 120M, which is a different, smaller
model that works — reported as [#828](https://github.com/FluidInference/FluidAudio/issues/828).

**The general lesson**: a spike that validates "model X works on this phone" does not validate
model Y from the same library. We measured EOU 120M, then shipped Unified 0.6B, then spent days on
build config before checking the one variable that had actually changed.

### An interrupted download bricks the model permanently

FluidAudio's cache check is `fileExists` on the `.mlmodelc` **directory** and nothing else. A
folder holding the small files plus a half-written `weight.bin` counts as fully downloaded, so it
is never refetched — the same load error repeats forever, with no progress bar, and the only escape
is deleting the cache yourself. That is why `clearModelCache()` exists here and why you should wire
a "delete and retry" affordance into your UI. Upstream: [#819](https://github.com/FluidInference/FluidAudio/issues/819).

### The progress fraction is not linear in bytes

It reports bytes during the fetch, then goes silent through the CoreML compile and warm-up — so the
bar freezes partway and reads as a hang. Draw a separate "compiling…" phase or people will kill the
app. It has also been observed reading 48% with 98% of the bytes on disk.

### A pod does not inherit its dependency's architectures

FluidAudio is arm64-only and excludes x86_64 from the simulator. CocoaPods does **not** propagate
that to pods depending on it, so your module will try to build an x86_64 simulator slice and fail
with `could not find module 'FluidAudio' for target 'x86_64-apple-ios-simulator'` — which reads like
a broken import, not an arch mismatch. The podspec here mirrors those settings; keep them in step.

### `eouDebounceMs` is not a duration

It resets on any chunk that doesn't emit the EOU token, so it needs that many *consecutive*
emissions — 4 at the 1280 ms default, 13 at 4 s. Raising it does not lengthen the pause
proportionally. This module therefore ends turns on a gap in **decoded words**, which cannot
flicker and is still a model signal (room tone produces no tokens, so a fan can't hold the turn
open the way it can with an RMS threshold). Upstream: [#827](https://github.com/FluidInference/FluidAudio/issues/827).

### A guard placed before an `await` is not a guard

`start()` tests whether a capture is already running, then hits two suspension points
(`manager.reset()`, `setPartialCallback`) before the state that test reads is actually set. This is
a `final class`, not an actor, so nothing serialises it: two overlapping starts both clear the
check and both call `installTap(onBus: 0)`. AVFAudio raises an **ObjC `NSException`** on the second
tap of a bus, and Swift cannot catch that — it goes to `std::terminate` and the process is gone.
There is no Swift error to handle, nothing is logged, and the faulting thread in the crash report
is `com.apple.root.user-initiated-qos.cooperative`, nowhere near the code that called you. It needs
a second start to land inside that window, so it presents as "voice crashes sometimes".

The claim is now taken under the lock *before* the first `await`, and released in a `defer`.
`teardownAudio()` clears `continuation` under that same lock, because an unlocked write there would
race the very flag the claim depends on. Generalise it: in any `async` Swift, state you read to
make a mutual-exclusion decision has to be *claimed* atomically before the first suspension point,
not merely tested.

### `eouDetected` latches

Only `reset()` clears it. Reuse a manager without resetting and the second turn reports
end-of-utterance instantly *and* prepends the first turn's transcript. The `reset()` in `start()`
here is load-bearing, not defensive.

### `process(audioBuffer:)` always returns an empty string

Text arrives via the partial callback and `finish()`. Easy to misread as the model producing
nothing.

### The EOU callback fires inside the manager's actor

It runs during `process()`. Committing from inside it re-enters the actor you're awaiting. Record a
flag there and act on it from your consume loop.

### Read `Sources/`, not the docs

FluidAudio's own documentation is wrong in places for v0.15.5 — several APIs named in it don't
exist. The package is the source of truth. More generally: a docs page and a HuggingFace repo both
outlive the support they describe. We lost an earlier week planning against a model that had been
removed from its runtime a year prior, while its weights were still published.

## Credits

All the hard parts are [FluidAudio](https://github.com/FluidInference/FluidAudio) (Apache-2.0) and
NVIDIA's [Parakeet](https://huggingface.co/nvidia) models. This is a thin Expo wrapper over their
work — if it's useful, the credit is theirs.

MIT licensed. Extracted from [Lucidity](https://lucidity.my).
