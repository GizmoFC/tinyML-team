// Editor.swift
// The state behind the screen: one photo, the object selected in it, and the edit applied.

import Combine
import CoreImage
import CoreML
import SwiftUI
import UIKit

/// A mutable photo editor that holds one photo at a time.
/// Open a photo, select an object in it, choose an edit. Everything runs on the phone.
@MainActor
final class Editor: ObservableObject {

    /// The picture to show: the open photo, edited if an object is selected. nil if no photo is open.
    @Published private(set) var picture: UIImage?
    /// How the user pointed at the selected object. nil if nothing is selected.
    @Published private(set) var selection: Selection?
    /// Milliseconds the phone took to read the open photo. nil if no photo is open.
    @Published private(set) var readMs: Double?
    /// Milliseconds from the tap to having the object's mask. nil if nothing is selected.
    @Published private(set) var selectMs: Double?
    /// The edit applied to the selected object.
    @Published var edit = Edit.outline { didSet { redraw() } }
    /// How far the `color` edit turns the object's colors, in radians.
    @Published var hue = 2 * Double.pi / 3 { didSet { redraw() } }

    private let pipeline: SAMPipeline
    private let context = CIContext()
    private var photo: UIImage?
    private var mask: CIImage?

    // Abstraction function:
    //   AF(photo, mask, selection, edit, hue, picture, readMs, selectMs, pipeline, context) =
    //     an editor with `photo` open, where the object the user pointed at with `selection`
    //     is the white part of `mask`. The screen shows `picture`: the photo with `edit`
    //     applied. nil means "none". `pipeline` runs the model, `context` draws pictures.
    // Representation invariant:
    //   photo, picture and readMs are all nil or all not nil
    //   mask, selection and selectMs are all nil or all not nil
    //   mask != nil implies photo != nil, and mask is the same size as photo
    // Safety from rep exposure:
    //   Fields are private or private(set), except edit and hue, which are plain values.
    //   UIImage, CIImage and Selection are immutable, so handing them out is safe.
    // Thread safety: confined to the main actor.

    /// Names of the two model files in the app, without ".mlpackage".
    private static let encoderName = "TEAMEncoder"
    private static let decoderName = "TEAMDecoder"
    /// Photos are scaled down until their longer side is at most this many pixels.
    private static let maxSide: CGFloat = 2048
    /// The model's answer is this many pixels on its longer side, whatever the photo's size.
    private static let maskSide: CGFloat = 256
    /// The label the model expects for a point that is on the object.
    private static let onObject: Float = 1

    /// Make an editor with no photo open.
    /// Requires `TEAMEncoder.mlpackage` and `TEAMDecoder.mlpackage` to be in the app.
    init() {
        guard let encoder = Bundle.main.url(forResource: Editor.encoderName, withExtension: "mlmodelc"),
              let decoder = Bundle.main.url(forResource: Editor.decoderName, withExtension: "mlmodelc") else {
            fatalError("add \(Editor.encoderName).mlpackage and \(Editor.decoderName).mlpackage to the app target")
        }
        do {
            // CPU + GPU is the setting whose masks match PyTorch (results/coreml_diagnosis).
            pipeline = try SAMPipeline(encoderURL: encoder, decoderURL: decoder, computeUnits: .cpuAndGPU)
        } catch {
            fatalError("could not load the models: \(error)")
        }
        checkRep()
    }

    private func checkRep() {
        assert((photo == nil) == (picture == nil))
        assert((photo == nil) == (readMs == nil))
        assert((mask == nil) == (selection == nil))
        assert((mask == nil) == (selectMs == nil))
        if let mask {
            assert(mask.extent.size == photo?.size)
        }
    }

    /// Open a photo in place of the one that was open. Nothing is selected afterwards.
    ///
    /// - Parameter image: a photo of any size, turned any way
    /// - Throws: if the model cannot read the photo. Then no photo is open.
    func open(_ image: UIImage) throws {
        photo = nil
        readMs = nil
        deselect()
        defer {
            redraw()
            checkRep()
        }

        let upright = Editor.upright(image, maxSide: Editor.maxSide)
        let start = CACurrentMediaTime()
        try pipeline.encode(pipeline.preprocess(upright))
        let seconds = CACurrentMediaTime() - start

        // One throwaway answer, so the first real tap does not pay the decoder's start-up cost.
        let center = CGPoint(x: upright.size.width / 2, y: upright.size.height / 2)
        _ = try pipeline.decode(Prompt(points: [center], labels: [Editor.onObject]), multimask: true)

        photo = upright
        readMs = 1000 * seconds
    }

    /// Select an object in the open photo, in place of any earlier selection.
    ///
    /// - Parameter pointed: a tap on the object or a box around it. Requires a photo to be open.
    /// - Throws: if the model cannot answer. Then nothing is selected.
    func select(_ pointed: Selection) throws {
        precondition(photo != nil, "open a photo first")
        deselect()
        defer {
            redraw()
            checkRep()
        }

        let prompt: Prompt
        let severalAnswers: Bool  // a tap could mean a part or the whole object, a box could not
        switch pointed {
        case .tap(let point):
            prompt = Prompt(points: [point], labels: [Editor.onObject])
            severalAnswers = true
        case .box(let box):
            prompt = Prompt(box: box)
            severalAnswers = false
        }

        let start = CACurrentMediaTime()
        let (answers, best, _) = try pipeline.decode(prompt, multimask: severalAnswers)
        let found = pipeline.maskImage(answers, index: best)
        let seconds = CACurrentMediaTime() - start

        mask = Editor.softened(CIImage(image: found)!)
        selection = pointed
        selectMs = 1000 * seconds
    }

    /// Forget the selection, so the photo is shown as it was opened.
    func clearSelection() {
        deselect()
        redraw()
        checkRep()
    }

    /// Empty the selection's part of the rep. The caller redraws `picture`.
    private func deselect() {
        mask = nil
        selection = nil
        selectMs = nil
    }

    /// Make `picture` match the rest of the rep.
    private func redraw() {
        guard let photo else {
            picture = nil
            return
        }
        guard let mask else {
            picture = photo
            return
        }
        let edited = edit.apply(to: CIImage(image: photo)!, mask: mask, hue: hue)
        picture = UIImage(cgImage: context.createCGImage(edited, from: edited.extent)!)
    }

    /// - Returns: `image` turned upright and, if needed, scaled down so that its longer side is
    ///   at most `maxSide` pixels. One pixel per point.
    private static func upright(_ image: UIImage, maxSide: CGFloat) -> UIImage {
        let pixels = CGSize(width: image.size.width * image.scale, height: image.size.height * image.scale)
        let shrink = min(1, maxSide / max(pixels.width, pixels.height))
        let size = CGSize(width: (pixels.width * shrink).rounded(), height: (pixels.height * shrink).rounded())
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true
        format.preferredRange = .standard
        return UIGraphicsImageRenderer(size: size, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: size))
        }
    }

    /// - Returns: `mask` with its staircase edge blurred smooth
    private static func softened(_ mask: CIImage) -> CIImage {
        // The model's answer is only maskSide pixels wide, so on the photo each of its pixels is
        // a block. Blurring by half a block hides the steps.
        let block = max(mask.extent.width, mask.extent.height) / maskSide
        return mask.clampedToExtent().applyingGaussianBlur(sigma: Double(block) / 2).cropped(to: mask.extent)
    }
}
