// Text with positions from images, using macOS's built-in Vision framework.
//
// For each image path given on the command line, prints one JSON line:
//   {"image": "...", "texts": [{"text": "2.5", "confidence": 0.98,
//                               "box": [x, y, w, h]}, ...]}
// The box is in pixels of the image, origin at the top-left corner.
//
// build: swiftc -O tools/ocr.swift -o tools/ocr
// usage: tools/ocr image1.jpg image2.jpg ...

import AppKit
import Foundation
import Vision

func recognize(_ path: String) -> [[String: Any]] {
    guard let image = NSImage(contentsOfFile: path),
          let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        return []
    }
    let width = Double(cg.width), height = Double(cg.height)
    var found: [[String: Any]] = []
    let request = VNRecognizeTextRequest { request, _ in
        for case let observation as VNRecognizedTextObservation in request.results ?? [] {
            guard let best = observation.topCandidates(1).first else { continue }
            let b = observation.boundingBox  // normalized, origin bottom-left
            found.append([
                "text": best.string,
                "confidence": Double(best.confidence),
                "box": [b.minX * width, (1 - b.maxY) * height, b.width * width, b.height * height],
            ])
        }
    }
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = false
    request.minimumTextHeight = 0.02
    try? VNImageRequestHandler(cgImage: cg, options: [:]).perform([request])
    return found
}

for path in CommandLine.arguments.dropFirst() {
    let line: [String: Any] = ["image": path, "texts": recognize(path)]
    if let data = try? JSONSerialization.data(withJSONObject: line),
       let text = String(data: data, encoding: .utf8) {
        print(text)
    }
}
