Pod::Spec.new do |s|
  s.name           = 'ParakeetStt'
  s.version        = '1.0.0'
  s.summary        = 'On-device streaming speech-to-text (Parakeet via FluidAudio)'
  s.description    = 'Wraps FluidAudio\'s Parakeet EOU 120M streaming ASR as an Expo module.'
  s.author         = 'OpenCore'
  s.homepage       = 'https://github.com/opencore-x/expo-parakeet-stt'
  s.platforms      = { :ios => '17.0' }
  s.source         = { git: '' }
  s.static_framework = true

  s.dependency 'ExpoModulesCore'
  # FluidAudio itself is pinned in the Podfile by ./plugins/withFluidAudioPod.js — the version on
  # CocoaPods trunk is 0.7.8, which predates BOTH streaming managers we need, so it cannot be
  # depended on normally. Declaring it here without a version keeps the dependency graph honest
  # while the Podfile decides where it actually comes from.
  s.dependency 'FluidAudio'

  s.swift_version = '5.9'

  # These arch constraints MIRROR FluidAudio's own, and must stay in step with them. FluidAudio
  # ships arm64 only and excludes x86_64 from the simulator; CocoaPods does not propagate a
  # dependency's arch settings to the pods that depend on it, so without this our target happily
  # tries to build an x86_64 simulator slice and fails at:
  #
  #   ParakeetRecognizer.swift:2:8: error: could not find module 'FluidAudio' for target
  #   'x86_64-apple-ios-simulator'; found: arm64-apple-ios-simulator
  #
  # which reads like a broken import rather than an architecture mismatch. Device builds are
  # arm64 and never see it, so this only bites in the simulator. Consequence to accept: Intel
  # Macs cannot run this app in the simulator at all — that's FluidAudio's constraint, not ours.
  s.pod_target_xcconfig = {
    'DEFINES_MODULE' => 'YES',
    'SWIFT_COMPILATION_MODE' => 'wholemodule',
    'ARCHS[sdk=iphoneos*]' => 'arm64',
    'ARCHS[sdk=iphonesimulator*]' => 'arm64',
    'EXCLUDED_ARCHS[sdk=iphonesimulator*]' => 'i386 x86_64'
  }

  s.source_files = '**/*.{h,m,mm,swift,hpp,cpp}'
end
