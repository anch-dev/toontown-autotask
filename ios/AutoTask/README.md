# AutoTask for iOS

Native iOS host for Toontown: Anywhere, with a LAN bridge to the existing
Windows AutoTask engine. The iPhone runs the game and captures its rendered
frames; Windows runs the Python perception, navigation, recovery, and mission
logic and sends input commands back to the phone.

## Architecture

- Native Objective-C app hosts the official Toontown: Anywhere web client in
  WKWebView. This is not Electron.
- The app streams compressed JPEG screenshots to the Windows PC over a local
  WebSocket connection and receives keyboard/pointer commands on that socket.
- Windows runs the existing AutoTask engine with iOS capture/input adapters.
- Screenshot coordinates are scaled from captured image pixels into the
  WKWebView CSS viewport before pointer actions are sent.
- The iOS app also retains its local manual controls and on-device Vision OCR.
- No cloud relay is used. Both devices must be on the same reachable LAN.

## Connect an iPhone

1. Build and install the unsigned IPA using AltStore/SideStore or another
   signing workflow. The IPA is not directly installable by tapping.
2. Put the iPhone and Windows PC on the same Wi-Fi/LAN. Avoid guest Wi-Fi or
   client isolation.
3. Find the PC's LAN IPv4 address with `ipconfig`.
4. Allow inbound TCP port **8765** in Windows Defender Firewall on the Private
   network profile. Only expose this port to your trusted local network.
5. From the repository root on Windows, start a supported mission:

   ```powershell
   python -m ttbot.mission.navigate_mission --mission loopylane-shuttle --capture-backend ios --input-backend ios
   ```

   Replace the mission with one appropriate for the toon’s current location.
   The process prints a one-time pairing token and waits up to three minutes for
   the phone to connect and send its first frame. Keep the console open.
6. Open Toontown in AutoTask on the iPhone, open the AutoTask panel, enter the
   Windows PC's LAN IPv4 address (for example `192.168.1.20`), paste the
   pairing token printed in the Windows console, and tap **Connect**. Accept the iOS Local Network permission prompt.
7. Once the Windows console confirms the first frame, the existing mission
   runner can begin. Use the iPhone's **Release keys** control or stop the
   Windows process to halt movement.

The bridge listens on `0.0.0.0:8765`. The iPhone UI currently uses this
default port. A fresh pairing token is generated for each Windows run and
checked by the bridge. Keep it on a trusted private LAN; traffic is not yet
encrypted with TLS.

## Important limitations / validation

- This is the first end-to-end transport integration, not yet a claim of
  production reliability. Real-device testing is required.
- WKWebView dispatches synthetic DOM keyboard and pointer events. If the game
  ignores untrusted events, the transport will work but game movement will
  not; the input adapter will then need a different supported WebKit input
  path.
- The current phone frame stream is 5 FPS. This is adequate for bridge bring-up
  and basic visual diagnostics but slower than the Windows desktop capture
  path. Tune after measuring device thermals, Wi-Fi latency, and game FPS.
- The bridge refuses missing/incorrect pairing tokens and stops the capture
  backend if incoming frames become stale for more than 1.5 seconds.
- The iOS bridge currently supports the standard capture/input interface used
  by the mission runner. Other Windows-only entry points and dashboard actions
  may still require platform-specific adaptation.
- OCR, object detection, and mission logic still run on Windows. This avoids
  attempting to run Windows-only dependencies such as Win32, PaddleOCR,
  and the current YOLO stack on iOS.
- Windows and iOS builds are unsigned/unnotarized development artifacts.
  Windows runtime behavior and physical-device gameplay must be verified
  separately from a successful CI compile.

## Build

GitHub Actions builds an unsigned arm64 IPA on macOS:

- Workflow: `.github/workflows/ios-autotask.yml`
- Output: `out/AutoTask-iOS.ipa`
- Minimum OS: iOS 15

