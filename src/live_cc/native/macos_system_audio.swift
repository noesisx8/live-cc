import AVFoundation
import AudioToolbox
import CoreMedia
import Foundation
import ScreenCaptureKit

/// Streams 16 kHz mono s16le PCM system audio to stdout using ScreenCaptureKit.
@available(macOS 13.0, *)
final class SystemAudioStreamer: NSObject, SCStreamOutput, SCStreamDelegate {
    private var stream: SCStream?
    private let audioQueue = DispatchQueue(label: "com.livecc.sck.audio", qos: .userInteractive)
    private let videoQueue = DispatchQueue(label: "com.livecc.sck.video", qos: .background)
    private var stopped = false
    private let stopLock = NSLock()
    private var onFatalError: ((String) -> Void)?

    func start(onFatalError: @escaping (String) -> Void) async throws {
        self.onFatalError = onFatalError

        let content: SCShareableContent
        do {
            content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
        } catch {
            throw NSError(
                domain: "LiveCCAudio",
                code: 1,
                userInfo: [
                    NSLocalizedDescriptionKey:
                        "macOS Screen & System Audio Recording permission is required for Desktop Audio capture. "
                        + "Grant access in System Settings -> Privacy & Security -> Screen & System Audio Recording, "
                        + "then restart Live-CC (or select a Microphone source). Detail: \(error.localizedDescription)"
                ]
            )
        }

        guard let display = content.displays.first else {
            throw NSError(
                domain: "LiveCCAudio",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "No active display found for ScreenCaptureKit audio capture."]
            )
        }

        let filter = SCContentFilter(display: display, excludingWindows: [])
        let config = SCStreamConfiguration()
        config.capturesAudio = true
        config.excludesCurrentProcessAudio = true
        config.sampleRate = 16000
        config.channelCount = 1
        // Minimal video footprint since we only consume audio frames.
        config.width = 2
        config.height = 2
        config.minimumFrameInterval = CMTime(value: 1, timescale: 1)

        let scStream = SCStream(filter: filter, configuration: config, delegate: self)
        try scStream.addStreamOutput(self, type: .audio, sampleHandlerQueue: audioQueue)
        try scStream.addStreamOutput(self, type: .screen, sampleHandlerQueue: videoQueue)
        try await scStream.startCapture()
        self.stream = scStream
    }

    private func takeStreamForStop() -> SCStream? {
        stopLock.lock()
        defer { stopLock.unlock() }
        if stopped {
            return nil
        }
        stopped = true
        let scStream = stream
        stream = nil
        return scStream
    }

    func stop() async {
        if let scStream = takeStreamForStop() {
            try? await scStream.stopCapture()
        }
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .audio else { return }
        guard CMSampleBufferDataIsReady(sampleBuffer) else { return }
        guard let fmtDesc = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(fmtDesc) else {
            return
        }
        let asbd = asbdPtr.pointee
        let numSamples = CMSampleBufferGetNumSamples(sampleBuffer)
        guard numSamples > 0, let block = CMSampleBufferGetDataBuffer(sampleBuffer) else {
            return
        }

        var totalLength = 0
        var rawPtr: UnsafeMutablePointer<Int8>?
        let status = CMBlockBufferGetDataPointer(
            block,
            atOffset: 0,
            lengthAtOffsetOut: nil,
            totalLengthOut: &totalLength,
            dataPointerOut: &rawPtr
        )
        guard status == kCMBlockBufferNoErr, let rawPtr, totalLength > 0 else {
            return
        }

        let isFloat = (asbd.mFormatFlags & kAudioFormatFlagIsFloat) != 0
        let channels = max(1, Int(asbd.mChannelsPerFrame))

        if isFloat && asbd.mBitsPerChannel == 32 {
            let floatCount = min(numSamples * channels, totalLength / MemoryLayout<Float>.size)
            let sampleCount = floatCount / channels
            guard sampleCount > 0 else { return }

            let floatPtr = UnsafeRawPointer(rawPtr).bindMemory(to: Float.self, capacity: floatCount)
            var outPCM = [Int16](repeating: 0, count: sampleCount)
            if (asbd.mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0 || channels == 1 {
                for i in 0..<sampleCount {
                    let clamped = max(-1.0, min(1.0, floatPtr[i]))
                    outPCM[i] = Int16((clamped * 32767.0).rounded())
                }
            } else {
                for i in 0..<sampleCount {
                    var sum: Float = 0.0
                    for ch in 0..<channels {
                        sum += floatPtr[i * channels + ch]
                    }
                    let clamped = max(-1.0, min(1.0, sum / Float(channels)))
                    outPCM[i] = Int16((clamped * 32767.0).rounded())
                }
            }
            outPCM.withUnsafeBytes { bytes in
                writeAll(fd: STDOUT_FILENO, buffer: bytes.baseAddress!, count: bytes.count)
            }
        } else if !isFloat && asbd.mBitsPerChannel == 16 && channels == 1 {
            writeAll(fd: STDOUT_FILENO, buffer: rawPtr, count: min(totalLength, numSamples * 2))
        }
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        onFatalError?("Desktop audio capture stopped: \(error.localizedDescription)")
    }
}

private func writeAll(fd: Int32, buffer: UnsafeRawPointer, count: Int) {
    var written = 0
    while written < count {
        let n = Darwin.write(fd, buffer.advanced(by: written), count - written)
        if n <= 0 {
            if errno == EINTR {
                continue
            }
            break
        }
        written += n
    }
}

@available(macOS 13.0, *)
@main
struct LiveCCMacOSAudioCLI {
    static func main() async {
        signal(SIGPIPE, SIG_IGN)
        let streamer = SystemAudioStreamer()

        let exitSemaphore = DispatchSemaphore(value: 0)
        var exitCode: Int32 = 0

        let sigIntSrc = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global())
        let sigTermSrc = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global())
        signal(SIGINT, SIG_IGN)
        signal(SIGTERM, SIG_IGN)

        let handleSignal: () -> Void = {
            exitSemaphore.signal()
        }
        sigIntSrc.setEventHandler(handler: handleSignal)
        sigTermSrc.setEventHandler(handler: handleSignal)
        sigIntSrc.resume()
        sigTermSrc.resume()

        do {
            try await streamer.start { msg in
                fputs("\(msg)\n", stderr)
                exitCode = 1
                exitSemaphore.signal()
            }
        } catch {
            fputs("\(error.localizedDescription)\n", stderr)
            exit(1)
        }

        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            DispatchQueue.global().async {
                exitSemaphore.wait()
                cont.resume()
            }
        }

        await streamer.stop()
        exit(exitCode)
    }
}
