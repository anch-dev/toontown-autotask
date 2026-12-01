# AutoTask for iOS — proof of concept

This is an iOS-native proof of concept for controlling Toontown: Anywhere from
inside the same app. It does **not** attempt to run the Windows Python process
or Electron on iOS.

## Architecture

- A native Objective-C iOS app hosts the existing Toontown web client in
  `WKWebView`.
- A small JavaScript bridge injects keyboard events into the game page.
- The first native control panel exposes held directional/action keys and a
  release-all safety action.
- Frame capture uses `WKWebView.takeSnapshot`.
- On-device OCR uses Apple's Vision framework; no screenshot is uploaded.
- The app is landscape-only and keeps the game page's persistent WebKit cache.

## Current scope

This is a transport/UI proof of concept, not a port of AutoTask's full mission
planner. It validates the difficult iOS-specific pieces first: hosting the game,
capturing its rendered frame, reading text locally, and routing controls into
the page.

The current bridge dispatches synthetic DOM keyboard events. Some game input
paths may require trusted native events and may ignore synthetic events. This
must be tested on a real iPhone/iPad before relying on movement or automation.
WKWebView also has no public API equivalent to desktop CDP; this app controls
the page it owns directly through WebKit APIs.

## Build

GitHub Actions builds an unsigned arm64 IPA on a macOS runner:

- Workflow: `.github/workflows/ios-autotask.yml`
- Output: `out/AutoTask-iOS.ipa`
- Minimum OS: iOS 15

Unsigned IPAs are not directly installable by ordinary tapping. Installation
requires signing with an Apple development certificate/provisioning profile
or a compatible sideloading workflow such as AltStore/SideStore. No Apple
signing credentials are stored in this repository.

## Next milestones

1. Verify the game accepts the synthetic keyboard and pointer events.
2. Compare Vision OCR results against the Windows OCR readers.
3. Convert or replace the YOLO nametag model for Core ML / Vision.
4. Port the mission/navigation state machine to Swift, or move that engine
   behind an explicitly configured local-network service if on-device parity
   proves impractical.
