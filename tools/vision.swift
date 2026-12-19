// 実験と同じApple VisionのRevision 2。標準入力から画像を1枚読む。
import Foundation
import Vision

let bytes = FileHandle.standardInput.readDataToEndOfFile()
let request = VNGenerateImageFeaturePrintRequest()
request.revision = VNGenerateImageFeaturePrintRequestRevision2
let handler = VNImageRequestHandler(data: bytes, options: [:])
do {
    try handler.perform([request])
    guard let result = request.results?.first as? VNFeaturePrintObservation,
          result.elementType == .float, result.elementCount == 768,
          result.data.count == 4 * result.elementCount else {
        FileHandle.standardError.write(Data("Visionから768個の数値が得られません。\n".utf8))
        exit(2)
    }
    FileHandle.standardOutput.write(result.data)
} catch {
    FileHandle.standardError.write(Data("\(error)\n".utf8))
    exit(1)
}
