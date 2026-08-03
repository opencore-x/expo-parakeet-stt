import AVFoundation
import CoreML
import FluidAudio
import Foundation

/// Live microphone → Parakeet EOU 120M streaming transcription, with model-driven turn ending.
///
/// **This is the model that was measured on-device before anything was built on it.** A
/// throwaway SwiftUI harness ran exactly
/// this manager, at this chunk size, on FluidAudio v0.15.5, on an A16 — and it worked. An earlier
/// integration shipped Parakeet *Unified 0.6B* instead, which the spike never touched: five times
/// the parameters and an int8 encoder that will not build a CoreML execution plan on an A16 at
/// all, on the ANE or the CPU. Same library, same phone, same Swift; only the model differed.
/// If you are tempted to move to a bigger Parakeet, measure it on the device first.
///
/// Three design notes that are easy to get wrong later:
///
/// **Inference never runs on the audio thread.** The tap callback is real-time; blocking it
/// glitches capture and, on a loaded device, drops buffers that then look like recognition
/// errors. So the tap does nothing but hand a copy downstream, and a separate task feeds the
/// model.
///
/// **A turn ends on a gap in decoded WORDS, not on loudness and not on the EOU head.** We wait
/// for `pauseMs` in which the model decoded nothing new. That is still a model signal — a fan or
/// a noisy room can't hold the turn open the way it could with the old RMS threshold, because
/// room tone doesn't produce tokens — but unlike the EOU head it cannot flicker.
///
/// The head is currently unused — we don't even register its callback — which is worth
/// understanding before "simplifying" back to it. `eouDetected` is set only on a chunk where the
/// decoder emits the EOU *token*; a chunk that emits blank instead sends
/// `StreamingEouAsrManager` down its `else` branch, which resets `eouFirstDetectedAt` to nil. So
/// its debounce needs that many CONSECUTIVE EOU emissions — 4 at its 1280 ms default, 13 at a 4 s
/// one. One blank in a long silence restarts the count, so a long debounce there doesn't mean
/// "waits longer", it means "may never fire at all".
///
/// That leaves an honest loose end: the head was the original reason to pick EOU 120M over the
/// bigger Parakeets, and we now ignore it. The model still earns its place on the things that
/// actually decided it — it is 120M rather than 600M, it streams with near-zero retraction, and
/// unlike int8 Unified 0.6B it *runs on an A16 at all*. The head stays available if a future
/// endpointing scheme wants a semantic "that was a complete thought" signal to combine with the
/// pause, which is the one thing a gap timer genuinely can't tell you.
///
/// **`eouDetected` LATCHES.** Only `reset()` clears it, so a second turn on a reused manager
/// reports end-of-utterance instantly and prepends the previous turn's transcript onto this one.
/// `start()` resets for exactly this reason — that call is load-bearing, not defensive.
final class ParakeetRecognizer {
    enum RecognizerError: LocalizedError {
        case notPrepared
        case noInputFormat
        /// The bytes arrived but CoreML would not build an execution plan from them. Carries the
        /// on-disk vs expected size of the encoder weights, because the two causes need opposite
        /// responses and only that number tells them apart: a short file is a truncated download
        /// (deleting and refetching fixes it), a full-size one that still won't compile is the
        /// model being wrong for this device (refetching will fail identically, forever).
        case modelUnreadable(onDisk: Int64?, expected: Int64, underlying: String)

        var errorDescription: String? {
            switch self {
            case .notPrepared: return "The speech model has not finished loading."
            case .noInputFormat: return "The microphone reported no usable input format."
            case let .modelUnreadable(onDisk, expected, underlying):
                let detail: String
                if let onDisk, onDisk < expected {
                    let got = ByteCountFormatter.string(fromByteCount: onDisk, countStyle: .file)
                    let want = ByteCountFormatter.string(fromByteCount: expected, countStyle: .file)
                    detail = "The download stopped early — \(got) of \(want) arrived."
                } else if onDisk == nil {
                    detail = "Part of the model is missing from storage."
                } else {
                    detail = "The model downloaded completely but this device can't load it."
                }
                return "\(detail) (\(underlying))"
            }
        }

        /// Whether deleting the files and downloading again stands a chance. False for a
        /// full-size bundle that still won't compile — offering "try again" there is a lie.
        var isRecoverableByRedownload: Bool {
            guard case let .modelUnreadable(onDisk, expected, _) = self else { return false }
            return onDisk == nil || onDisk! < expected
        }
    }

    /// Streaming chunk size — how much audio the encoder consumes per step, and therefore how
    /// often words can appear. `320ms` is the default because it is what the spike measured and
    /// recommended: FluidAudio publishes ~5.7% WER for it against ~8-9% for 160 ms, and 1280 ms
    /// buys little accuracy for a very visible delay.
    ///
    /// Each is a separately exported encoder with its NeMo streaming config baked in, so they are
    /// distinct downloads — not a runtime switch.
    enum Tier: String {
        case ms160 = "160ms"
        case ms320 = "320ms"
        case ms1280 = "1280ms"

        var chunkSize: StreamingChunkSize {
            switch self {
            case .ms160: return .ms160
            case .ms320: return .ms320
            case .ms1280: return .ms1280
            }
        }

        var repo: Repo {
            switch self {
            case .ms160: return .parakeetEou160
            case .ms320: return .parakeetEou320
            case .ms1280: return .parakeetEou1280
            }
        }

        /// Size of this tier's `streaming_encoder.mlmodelc/weights/weight.bin` in the HuggingFace
        /// repo (`FluidInference/parakeet-realtime-eou-120m-coreml`). Used only to tell a
        /// truncated download apart from a complete-but-unloadable one — they need opposite
        /// advice and nothing else on disk distinguishes them.
        var expectedEncoderWeightsBytes: Int64 {
            switch self {
            case .ms160: return 212_691_776
            case .ms320: return 212_865_856
            case .ms1280: return 213_179_200
            }
        }
    }

    /// Left at FluidAudio's default. The EOU head no longer decides when a turn ends — see the
    /// type comment — so this only governs how quickly `eouDetected` latches, which we read as
    /// corroboration and never as the trigger. Raising it would not lengthen the pause; it would
    /// just make the head's own signal rarer.
    private static let eouDebounceMs = 1280

    /// Where FluidAudio keeps our CoreML bundles. Passed to `loadModels(to:)` EXPLICITLY rather
    /// than letting it default: its own default root appends `parakeet-eou-streaming` and then
    /// appends `Repo.folderName`, which already begins with `parakeet-eou-streaming`, so the
    /// models land in a doubled path. Harmless to FluidAudio (download and load compose it the
    /// same way) but it would make every path we compute here wrong. Naming the root keeps one
    /// definition and keeps these bundles beside the rest of the app's, NOT in a private corner —
    /// deliberately not `ModelHub.clearAllCaches()`, which would also delete any other FluidAudio
    /// models the host app uses (their Kokoro TTS voices live under the same root).
    static var modelsDirectory: URL? {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first?
            .appendingPathComponent("FluidAudio/Models")
    }

    private func modelDirectory(for tier: Tier) -> URL? {
        Self.modelsDirectory?.appendingPathComponent(tier.repo.folderName)
    }

    private func encoderWeightsSize(tier: Tier) -> Int64? {
        guard let dir = modelDirectory(for: tier) else { return nil }
        let path = dir
            .appendingPathComponent(ModelNames.ParakeetEOU.encoderFile)
            .appendingPathComponent("weights/weight.bin")
        let attrs = try? FileManager.default.attributesOfItem(atPath: path.path)
        return (attrs?[.size] as? NSNumber)?.int64Value
    }

    /// Delete bundles this build will never load again.
    ///
    /// Two kinds. **Other chunk tiers**, because each is a separate ~430 MB download and
    /// FluidAudio's cache only ever grows — it fetches what's missing and never removes what's
    /// obsolete, so switching tiers strands the old one permanently. And **Parakeet Unified
    /// 0.6B**, the model this integration used to ship: any phone that tried it is holding a
    /// 590 MB encoder that will now never be opened. Neither is counted by anything the Settings
    /// screen shows, so both are invisible until the phone runs out of space.
    ///
    /// Runs immediately before the load, so a bundle being written by an in-flight download is
    /// never a candidate.
    private func pruneUnusedModels(keeping tier: Tier) {
        guard let root = Self.modelsDirectory else { return }
        let fm = FileManager.default

        for other in [Tier.ms160, .ms320, .ms1280] where other != tier {
            try? fm.removeItem(at: root.appendingPathComponent(other.repo.folderName))
        }
        try? fm.removeItem(at: root.appendingPathComponent(Repo.parakeetUnified.folderName))
    }

    /// Delete the `.mlpackage` bundles sitting beside the `.mlmodelc` ones.
    ///
    /// FluidAudio's download filter admits any `.bin` under the tier directory as "metadata",
    /// which sweeps in `streaming_encoder.mlpackage/.../weight.bin` — the *uncompiled* model.
    /// CoreML never opens it: `loadModels(from:)` names `.mlmodelc` explicitly. So roughly half
    /// of a ~430 MB download is dead on arrival, which is what the spike found and told us to fix
    /// here. Safe to delete because the cache check only looks for the `.mlmodelc` bundles and
    /// `vocab.json`, so removing these cannot trigger a re-download.
    ///
    /// After the load, not before — if the load fails, the bytes stay put for diagnosis.
    private func pruneUncompiledDuplicates(tier: Tier) {
        guard let dir = modelDirectory(for: tier) else { return }
        let fm = FileManager.default
        let entries = (try? fm.contentsOfDirectory(atPath: dir.path)) ?? []
        for name in entries where name.hasSuffix(".mlpackage") {
            try? fm.removeItem(at: dir.appendingPathComponent(name))
        }
    }

    /// Render a failure with its domain and numeric code, not just `localizedDescription`.
    /// CoreML hands the same sentence ("Failed to build the model execution plan") to a dozen
    /// unrelated causes, so the code is the only part that identifies which one — and it's the
    /// first thing anyone diagnosing this from a user's phone will need.
    private func describe(_ error: Error) -> String {
        let ns = error as NSError
        return "\(ns.domain) \(ns.code): \(ns.localizedDescription)"
    }

    /// Delete this tier's bundles so the next `prepare()` refetches them. Necessary because
    /// FluidAudio's cache check is existence-only (it calls `fileExists` on the `.mlmodelc`
    /// directories and nothing else), so a half-written file is treated as present and never
    /// re-downloaded — leaving the model permanently unloadable with no way out from inside the
    /// app. Clears every tier, since the user is asking to forget the model, not one export.
    func clearModelCache() {
        guard let dir = Self.modelsDirectory else { return }
        for tier in [Tier.ms160, .ms320, .ms1280] {
            ModelHub.clearCache(for: tier.repo, directory: dir)
        }
    }

    private var manager: StreamingEouAsrManager?
    private var loadedTier: Tier?

    /// True when the Neural Engine rejected the encoder and we fell back to CPU. Surfaced to JS so
    /// the latency is explainable rather than looking like a regression — on this path every
    /// partial arrives late, and without the flag that reads as the model being bad.
    private(set) var loadedOnCpuOnly = false

    private let engine = AVAudioEngine()
    private var continuation: AsyncStream<AVAudioPCMBuffer>.Continuation?
    private var consumeTask: Task<Void, Never>?

    private let lock = NSLock()
    private var endpointingEnabled = true
    private var pauseLimit: TimeInterval = 4
    /// When the model last decoded a new word. `nil` until the first one, which is what keeps a
    /// turn open indefinitely if you tap the mic and say nothing — there is no utterance to end.
    private var lastWordAt: Date?
    /// The running transcript, kept as the commit fallback: `finish()` occasionally returns empty,
    /// and this is always current, where the EOU head's transcript goes stale the moment you
    /// resume talking after it has latched.
    private var lastPartial = ""
    private var finished = false
    /// Claimed by `start()` before its first `await`. `isRecording` reads `continuation`, which
    /// isn't assigned until the AsyncStream is built — so on its own it leaves a window several
    /// suspension points wide in which a second concurrent `start()` sails past the guard. See the
    /// claim in `start()` for why that window is fatal rather than merely wasteful.
    private var starting = false

    private var onPartial: ((String) -> Void)?
    private var onFinal: ((String, Bool) -> Void)?
    private var onError: ((String) -> Void)?

    var isReady: Bool { manager != nil }
    var isRecording: Bool {
        lock.lock(); defer { lock.unlock() }
        return continuation != nil
    }

    // MARK: - Model lifecycle

    func prepare(tier: Tier, onProgress: @escaping @Sendable (Double) -> Void) async throws {
        if manager != nil && loadedTier == tier { return }
        if manager != nil { await cleanupManager() }

        let progressHandler: ProgressHandler = { progress in
            onProgress(progress.fractionCompleted)
        }
        guard let root = Self.modelsDirectory else { throw RecognizerError.notPrepared }

        pruneUnusedModels(keeping: tier)

        var mgr = StreamingEouAsrManager(
            chunkSize: tier.chunkSize, eouDebounceMs: Self.eouDebounceMs)
        do {
            // `configuration: nil` keeps the manager's own default, which is what the spike ran
            // and measured. Do not "improve" it to `.cpuAndNeuralEngine` without re-measuring —
            // this model's numbers came from the default.
            try await mgr.loadModels(to: root, configuration: nil, progressHandler: progressHandler)
        } catch {
            // Retrying on CPU is nearly free: the files are already on disk, so this re-compiles
            // rather than re-fetches. Slower, but a working mic beats a fast unusable one. This
            // path has never been needed for EOU 120M — it is the safety net that the previous
            // 0.6B model needed and never got any use out of.
            let cpuOnly = MLModelConfiguration()
            cpuOnly.computeUnits = .cpuOnly
            mgr = StreamingEouAsrManager(
                chunkSize: tier.chunkSize, eouDebounceMs: Self.eouDebounceMs)
            do {
                try await mgr.loadModels(
                    to: root, configuration: cpuOnly, progressHandler: progressHandler)
                loadedOnCpuOnly = true
            } catch let fallbackError {
                // Both paths failed. Distinguish a short file (refetching helps) from a complete
                // one that still won't compile (it never will) — the UI offers different advice.
                throw RecognizerError.modelUnreadable(
                    onDisk: encoderWeightsSize(tier: tier),
                    expected: tier.expectedEncoderWeightsBytes,
                    underlying: describe(fallbackError)
                )
            }
        }
        manager = mgr
        loadedTier = tier
        pruneUncompiledDuplicates(tier: tier)

        // Build the CoreML graph now rather than inside the user's first sentence. Without this
        // the opening seconds of the first utterance are measurably worse — the spike saw
        // front-loaded errors on the first few words that disappeared once warm.
        await warmUp(mgr)
        onProgress(1.0)
    }

    private func warmUp(_ mgr: StreamingEouAsrManager) async {
        guard let format = AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 16_000),
              let channel = buffer.floatChannelData?[0]
        else { return }
        buffer.frameLength = 16_000
        // A quiet tone rather than digital silence — silence risks being short-circuited
        // somewhere in the pipeline, which would warm nothing.
        for i in 0..<16_000 {
            channel[i] = 0.05 * sinf(2 * .pi * 220 * Float(i) / 16_000)
        }
        _ = try? await mgr.process(audioBuffer: buffer)
        await mgr.reset()
    }

    private func cleanupManager() async {
        if let manager { await manager.cleanup() }
        manager = nil
        loadedTier = nil
    }

    func dispose() async {
        await abort()
        await cleanupManager()
    }

    // MARK: - Capture

    func start(
        endpointing: Bool,
        pauseMs: Int,
        onPartial: @escaping (String) -> Void,
        onFinal: @escaping (String, Bool) -> Void,
        onError: @escaping (String) -> Void
    ) async throws {
        guard let manager else { throw RecognizerError.notPrepared }

        // Claim the capture atomically, before the first `await`. Testing `isRecording` here is not
        // enough: it reads `continuation`, which is not assigned until the AsyncStream below, and
        // `manager.reset()` / `setPartialCallback` suspend in between. This is a `final class`, not
        // an actor, so nothing serialises it — two overlapping starts (a tap landing while your UI
        // auto-restarts listening, say) both cleared the old guard and both reached `installTap`.
        // AVFAudio raises an ObjC NSException on the second tap of a bus, and Swift cannot catch
        // that: it goes straight to std::terminate. There is no Swift error to handle and the
        // faulting thread in the crash log is the Swift cooperative pool, nowhere near your code.
        lock.lock()
        if starting || continuation != nil {
            lock.unlock()
            return
        }
        starting = true
        lock.unlock()
        defer {
            lock.lock()
            starting = false
            lock.unlock()
        }

        self.onPartial = onPartial
        self.onFinal = onFinal
        self.onError = onError

        lock.lock()
        endpointingEnabled = endpointing
        pauseLimit = Double(pauseMs) / 1000
        lastWordAt = nil
        lastPartial = ""
        finished = false
        lock.unlock()

        // Not defensive — `eouDetected` latches, and the accumulated token ids persist, so
        // without this a second turn ends instantly and repeats the first turn's words.
        await manager.reset()
        // FluidAudio only invokes this when a chunk actually decoded new tokens, so every call is
        // new speech — which is what makes it the clock the pause is measured against.
        await manager.setPartialCallback { [weak self] text in
            guard let self, !text.isEmpty else { return }
            self.lock.lock()
            self.lastWordAt = Date()
            self.lastPartial = text
            self.lock.unlock()
            self.onPartial?(text)
        }
        // No `setEouCallback`: nothing reads the head's verdict, so registering for it was
        // theatre. If you ever want it back, note it fires from INSIDE the manager's actor
        // during `process` — record a flag there and act on it from the consume loop, because
        // committing from the callback re-enters the actor you're waiting on.

        try configureSession()

        let input = engine.inputNode
        let format = input.inputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw RecognizerError.noInputFormat
        }

        let stream = AsyncStream<AVAudioPCMBuffer>(bufferingPolicy: .unbounded) { continuation in
            self.continuation = continuation
        }

        // Belt and braces beside the claim above: removing a tap that was never installed is a
        // no-op, so this costs nothing and makes a tap leaked by an aborted start recoverable
        // instead of terminal for the process.
        input.removeTap(onBus: 0)
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak self] buffer, _ in
            guard let self else { return }
            // The tap recycles its buffer, so anything handed downstream must be a copy or it
            // gets overwritten mid-inference — which surfaces as randomly corrupted transcripts.
            if let copy = buffer.deepCopy() {
                self.continuation?.yield(copy)
            }
        }

        do {
            engine.prepare()
            try engine.start()
        } catch {
            // `continuation` is live by now, so `isRecording` would stay true for the rest of the
            // process and the mic would never open again — a dead button rather than a crash.
            teardownAudio()
            throw error
        }

        consumeTask = Task { [weak self] in
            for await buffer in stream {
                guard let self, let manager = self.manager else { return }
                do {
                    // Always returns an empty string — the text arrives via the partial callback
                    // and `finish()`. Easy to misread as the model producing nothing.
                    _ = try await manager.process(audioBuffer: buffer)
                } catch {
                    self.onError?(error.localizedDescription)
                }
                await self.commitIfPauseElapsed()
            }
        }
    }

    /// Commit the turn once the model has decoded nothing new for `pauseLimit`. Checked from the
    /// consumer task rather than a timer or the EOU callback, so it can never fire while
    /// inference is mid-flight or re-enter the manager's actor.
    private func commitIfPauseElapsed() async {
        lock.lock()
        // A nil `lastWordAt` means nothing has been said yet, so there is no utterance to end and
        // the turn stays open until you tap — written as a binding rather than `?? 0` so that
        // stays true even if someone sets the pause to zero.
        let shouldEnd: Bool
        if let lastWordAt, endpointingEnabled, !finished {
            shouldEnd = Date().timeIntervalSince(lastWordAt) >= pauseLimit
        } else {
            shouldEnd = false
        }
        if shouldEnd { finished = true }
        lock.unlock()

        guard shouldEnd else { return }
        await commit(endpointed: true)
    }

    /// End the capture and emit the transcript.
    func stop() async {
        lock.lock()
        let alreadyDone = finished
        finished = true
        lock.unlock()
        guard !alreadyDone else { return }
        await commit(endpointed: false)
    }

    /// End the capture and discard it.
    func abort() async {
        lock.lock()
        finished = true
        lock.unlock()
        teardownAudio()
        await manager?.reset()
        clearCallbacks()
    }

    private func commit(endpointed: Bool) async {
        teardownAudio()
        var text = ""
        if let manager {
            text = (try? await manager.finish()) ?? ""
            if text.isEmpty {
                lock.lock()
                text = lastPartial
                lock.unlock()
            }
            await manager.reset()
        }
        let handler = onFinal
        clearCallbacks()
        handler?(text, endpointed)
    }

    private func teardownAudio() {
        engine.inputNode.removeTap(onBus: 0)
        if engine.isRunning { engine.stop() }
        // Cleared under the lock, because `isRecording` and the claim at the top of `start()` both
        // read `continuation` under it — an unlocked write here would race the very flag that now
        // decides whether a second `installTap` is allowed. `finish()` is called after unlocking
        // so the consumer never wakes while we hold a non-recursive NSLock.
        lock.lock()
        let live = continuation
        continuation = nil
        lock.unlock()
        live?.finish()
        consumeTask?.cancel()
        consumeTask = nil
        deactivateSession()
    }

    private func clearCallbacks() {
        onPartial = nil
        onFinal = nil
        onError = nil
    }

    // MARK: - Audio session

    /// `PlayAndRecord` + `MixWithOthers` rather than plain `.record`, so any audio the host app is
    /// already playing (a TTS reply, say) isn't cut off the moment the mic opens, and barge-in keeps
    /// working. A `.record` session would silently break spoken replies.
    private func configureSession() throws {
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(
            .playAndRecord,
            mode: .default,
            options: [.mixWithOthers, .defaultToSpeaker, .allowBluetooth]
        )
        try session.setActive(true, options: [])
    }

    private func deactivateSession() {
        try? AVAudioSession.sharedInstance().setActive(false, options: [.notifyOthersOnDeactivation])
    }
}

extension AVAudioPCMBuffer {
    /// A detached copy — a tap's buffer is reused by CoreAudio the moment the callback returns.
    func deepCopy() -> AVAudioPCMBuffer? {
        guard let copy = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameLength) else { return nil }
        copy.frameLength = frameLength
        let channels = Int(format.channelCount)
        if let src = floatChannelData, let dst = copy.floatChannelData {
            for ch in 0..<channels {
                dst[ch].update(from: src[ch], count: Int(frameLength))
            }
            return copy
        }
        if let src = int16ChannelData, let dst = copy.int16ChannelData {
            for ch in 0..<channels {
                dst[ch].update(from: src[ch], count: Int(frameLength))
            }
            return copy
        }
        return nil
    }
}
