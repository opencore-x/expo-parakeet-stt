import ExpoModulesCore

struct PrepareOptions: Record {
    @Field var tier: String = "320ms"
}

struct StartOptions: Record {
    /// Whether the turn may end itself. False leaves it open until `stop()` — plain tap-to-stop.
    @Field var endpointing: Bool = true
    /// How long the model must decode nothing new before the turn commits.
    @Field var pauseMs: Int = 4000
}

/// A model-load failure, carried across the bridge in a form JS can actually read.
///
/// `Exception(name:description:code:)` looks like the way to send a message and is a trap: the
/// string JS receives is built from `reason`, an `open var` that the convenience initializer never
/// touches and whose base implementation returns the literal `"undefined reason"`. The
/// `description` argument is stored and then shadowed. So a message naming the bytes on disk and
/// the underlying CoreML error reached the phone as `ERR_MODEL_UNUSABLE: undefined reason` —
/// deleting the only diagnostics this failure has, in the one situation with nothing else to go
/// on. Overriding `reason` in a subclass is the only way through.
final class ModelLoadException: Exception, @unchecked Sendable {
    private let detail: String
    private let identifier: String

    init(
        code: String,
        detail: String,
        file: String = #fileID,
        line: UInt = #line,
        function: String = #function
    ) {
        self.identifier = code
        self.detail = detail
        super.init(file: file, line: line, function: function)
        name = code
    }

    override var reason: String { detail }
    override var code: String { identifier }
}

/// Expo bridge over {@link ParakeetRecognizer}.
///
/// Kept deliberately thin: everything interesting lives in the recognizer, and this file only
/// marshals arguments, hops callbacks onto the JS event bus, and keeps a single long-lived
/// recognizer so the (expensive) CoreML context survives between turns.
public class ParakeetSttModule: Module {
    private let recognizer = ParakeetRecognizer()

    public func definition() -> ModuleDefinition {
        Name("ParakeetStt")

        Events("onPartial", "onFinal", "onError", "onDownloadProgress")

        Property("isReady") { [weak self] in
            self?.recognizer.isReady ?? false
        }

        Property("isRecording") { [weak self] in
            self?.recognizer.isRecording ?? false
        }

        /// True when the int8 encoder wouldn't compile on the Neural Engine and we fell back to
        /// CPU. Transcription works, but slower — worth knowing before blaming the model.
        Property("loadedOnCpuOnly") { [weak self] in
            self?.recognizer.loadedOnCpuOnly ?? false
        }

        AsyncFunction("prepare") { (options: PrepareOptions?) in
            let tier = ParakeetRecognizer.Tier(rawValue: options?.tier ?? "320ms") ?? .ms320
            do {
                try await self.recognizer.prepare(tier: tier) { [weak self] progress in
                    self?.sendEvent("onDownloadProgress", ["progress": progress])
                }
            } catch let error as ParakeetRecognizer.RecognizerError {
                // Expo flattens a thrown Swift error to a message string, which would lose the
                // one bit the UI needs: whether re-downloading can help. Carry it in the code so
                // JS can decide between offering a repair and admitting defeat.
                throw ModelLoadException(
                    code: error.isRecoverableByRedownload
                        ? "ERR_MODEL_INCOMPLETE" : "ERR_MODEL_UNUSABLE",
                    detail: error.errorDescription ?? "The speech model could not be loaded."
                )
            }
        }

        /// Delete the downloaded bundles. Exposed because FluidAudio will not refetch a file it
        /// can see, so a truncated download is otherwise unrecoverable without reinstalling.
        AsyncFunction("clearModelCache") {
            await self.recognizer.dispose()
            self.recognizer.clearModelCache()
        }

        AsyncFunction("start") { (options: StartOptions?) in
            try await self.recognizer.start(
                endpointing: options?.endpointing ?? true,
                pauseMs: options?.pauseMs ?? 4000,
                onPartial: { [weak self] text in
                    self?.sendEvent("onPartial", ["text": text])
                },
                onFinal: { [weak self] text, endpointed in
                    self?.sendEvent("onFinal", ["text": text, "endpointed": endpointed])
                },
                onError: { [weak self] message in
                    self?.sendEvent("onError", ["message": message])
                }
            )
        }

        AsyncFunction("stop") {
            await self.recognizer.stop()
        }

        AsyncFunction("abort") {
            await self.recognizer.abort()
        }

        AsyncFunction("dispose") {
            await self.recognizer.dispose()
        }

        OnDestroy {
            // The module can be torn down while the mic is still open (a reload during a turn).
            // Leaving the AVAudioSession active would keep the recording indicator lit and block
            // the next session from configuring cleanly.
            Task { await self.recognizer.dispose() }
        }
    }
}
