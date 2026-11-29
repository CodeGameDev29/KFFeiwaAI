// Box 3 test-fixture muxer: put an audio track into a picture-only clip.
//
// There is no ffmpeg on this Mac and none is being installed, and
// nothing else on the box muxes: `afconvert` only transcodes audio, `avconvert` trims a single
// source, and the venv has no PyObjC. AVFoundation does it in one composition — this is the
// whole dependency. Run with `swift box3/tests/mux_av.swift <video> <audio> <out.mp4>`
// (~1.5 s, interpreted, no build products); conftest.mux_audio_into_video() is the caller.
//
// The export is PresetPassthrough: the video track is copied frame for frame, so the muxed
// fixture is the same picture as the source clip and only the sound is new.

import AVFoundation
import Foundation

// mux_av.swift <video-in> <audio-in> <video-out.mp4>
let args = CommandLine.arguments
guard args.count == 4 else {
    FileHandle.standardError.write("usage: mux_av.swift <video> <audio> <out.mp4>\n".data(using: .utf8)!)
    exit(2)
}
let videoURL = URL(fileURLWithPath: args[1])
let audioURL = URL(fileURLWithPath: args[2])
let outURL = URL(fileURLWithPath: args[3])
try? FileManager.default.removeItem(at: outURL)

func die(_ msg: String) -> Never {
    FileHandle.standardError.write(("mux_av: " + msg + "\n").data(using: .utf8)!)
    exit(1)
}

do {
    let vAsset = AVURLAsset(url: videoURL)
    let aAsset = AVURLAsset(url: audioURL)
    guard let vTrack = try await vAsset.loadTracks(withMediaType: .video).first else {
        die("no video track in \(videoURL.path)")
    }
    guard let aTrack = try await aAsset.loadTracks(withMediaType: .audio).first else {
        die("no audio track in \(audioURL.path)")
    }
    let vDur = try await vAsset.load(.duration)
    let aDur = try await aAsset.load(.duration)
    let comp = AVMutableComposition()
    guard let vComp = comp.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid),
          let aComp = comp.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid) else {
        die("could not add composition tracks")
    }
    try vComp.insertTimeRange(CMTimeRange(start: .zero, duration: vDur), of: vTrack, at: .zero)
    try aComp.insertTimeRange(CMTimeRange(start: .zero, duration: CMTimeMinimum(aDur, vDur)), of: aTrack, at: .zero)
    guard let export = AVAssetExportSession(asset: comp, presetName: AVAssetExportPresetPassthrough) else {
        die("no passthrough export session")
    }
    try await export.export(to: outURL, as: .mp4)
    print("muxed \(outURL.path) video=\(CMTimeGetSeconds(vDur))s audio=\(CMTimeGetSeconds(aDur))s")
} catch {
    die("\(error)")
}
