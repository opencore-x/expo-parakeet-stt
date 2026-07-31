const { withDangerousMod } = require('@expo/config-plugins');
const fs = require('fs');
const path = require('path');

/**
 * Pins the `FluidAudio` pod to a git tag instead of CocoaPods trunk.
 *
 * WHY THIS EXISTS — and why it can't be a plain `s.dependency` in the module's podspec:
 * trunk's newest FluidAudio is **0.7.8**, which predates every streaming manager we depend on.
 * `StreamingEouAsrManager` (Parakeet EOU 120M, our transcriber) landed after it — verified by
 * diffing the file trees at v0.7.8 and v0.15.5. Depend on trunk and the build fails with "cannot
 * find StreamingEouAsrManager in scope", which reads like our code is wrong rather than the
 * dependency being eight minor versions stale. A podspec cannot pin a dependency to a git
 * source; only a Podfile can.
 *
 * Two quirks of the upstream podspec worth knowing before you touch the version below:
 *  - It self-reports `spec.version = "0.12.2"` even on the v0.15.5 tag (they forgot to bump it),
 *    so `pod 'FluidAudio', '~> 0.15.5', :git => …` would fail the version check. Pin by tag ONLY
 *    and let CocoaPods take whatever version the podspec claims.
 *  - Its TTS sources sit outside the default `Core` subspec, so this gets us ASR + VAD but NOT
 *    the ANE Kokoro voices. Relevant if you also want FluidAudio's TTS.
 */
const FLUID_AUDIO_TAG = 'v0.15.5';
const FLUID_AUDIO_GIT = 'https://github.com/FluidInference/FluidAudio.git';

const POD_LINE = `  pod 'FluidAudio', :git => '${FLUID_AUDIO_GIT}', :tag => '${FLUID_AUDIO_TAG}'`;

module.exports = function withFluidAudioPod(config) {
  return withDangerousMod(config, [
    'ios',
    async (config) => {
      const podfilePath = path.join(config.modRequest.platformProjectRoot, 'Podfile');
      const contents = fs.readFileSync(podfilePath, 'utf8');

      if (contents.includes("pod 'FluidAudio'")) {
        return config;
      }

      // Insert inside the app target, right after `use_expo_modules!`, which every Expo-generated
      // Podfile has exactly once and which is already inside the target block.
      const anchor = 'use_expo_modules!';
      const index = contents.indexOf(anchor);
      if (index === -1) {
        throw new Error(
          '[withFluidAudioPod] Could not find `use_expo_modules!` in the Podfile, so there is no ' +
            'safe place to pin FluidAudio. The Podfile template changed — re-anchor this plugin ' +
            'rather than skipping it, or the app will silently build against CocoaPods trunk ' +
            '(0.7.8), which has no streaming ASR at all.'
        );
      }

      const insertAt = index + anchor.length;
      const patched = contents.slice(0, insertAt) + '\n' + POD_LINE + contents.slice(insertAt);
      fs.writeFileSync(podfilePath, patched);

      return config;
    },
  ]);
};
