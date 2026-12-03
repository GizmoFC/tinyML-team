// Edit.swift
// The edits the app can make once an object is selected. All of them run on the phone.

import CoreImage
import CoreImage.CIFilterBuiltins

/// An immutable kind of edit to a photo in which one object is selected.
/// The raw value is the name shown on screen.
enum Edit: String, CaseIterable {
    /// Darken everything except the object, to show what is selected.
    case outline = "Outline"
    /// Turn the object's colors around the color wheel.
    case color = "Color"
    /// Blur everything except the object.
    case blur = "Blur"
    /// Make everything except the object black and white.
    case gray = "Gray"
    /// Keep the object and replace everything else with white.
    case cutOut = "Cut out"

    /// How much `outline` darkens the background, in camera stops.
    private static let dimStops: Float = -1.5
    /// Blur radius of `blur`, as a fraction of the photo's longer side.
    private static let blurFraction = 0.015

    /// Apply this edit to a photo.
    ///
    /// - Parameters:
    ///   - photo: the photo to edit
    ///   - mask: white on the object, black everywhere else, gray along a soft edge.
    ///     Requires the same extent as `photo`.
    ///   - hue: how far `color` turns the object's colors, in radians. Other edits ignore it.
    /// - Returns: a new image with the same extent as `photo`, changed as this edit's comment
    ///   says. Where the mask is gray, the result is a mix of the object and the background.
    func apply(to photo: CIImage, mask: CIImage, hue: Double) -> CIImage {
        precondition(photo.extent == mask.extent, "the mask must cover the photo exactly")

        var object = photo      // how the object should look
        var background = photo  // how everything else should look
        switch self {
        case .outline: background = Edit.dimmed(photo)
        case .color: object = Edit.turned(photo, by: hue)
        case .blur: background = Edit.blurred(photo)
        case .gray: background = Edit.blackAndWhite(photo)
        case .cutOut: background = CIImage(color: .white).cropped(to: photo.extent)
        }

        let blend = CIFilter.blendWithMask()
        blend.inputImage = object
        blend.backgroundImage = background
        blend.maskImage = mask
        return blend.outputImage!.cropped(to: photo.extent)
    }

    /// - Returns: `image`, darker
    private static func dimmed(_ image: CIImage) -> CIImage {
        let filter = CIFilter.exposureAdjust()
        filter.inputImage = image
        filter.ev = dimStops
        return filter.outputImage!
    }

    /// - Returns: `image` with every color turned `angle` radians around the color wheel
    private static func turned(_ image: CIImage, by angle: Double) -> CIImage {
        let filter = CIFilter.hueAdjust()
        filter.inputImage = image
        filter.angle = Float(angle)
        return filter.outputImage!
    }

    /// - Returns: `image` blurred, with the same extent
    private static func blurred(_ image: CIImage) -> CIImage {
        let radius = Double(max(image.extent.width, image.extent.height)) * blurFraction
        // Stretch the edges outwards first. Otherwise the blur mixes in the emptiness around the photo.
        return image.clampedToExtent().applyingGaussianBlur(sigma: radius).cropped(to: image.extent)
    }

    /// - Returns: `image` in black and white
    private static func blackAndWhite(_ image: CIImage) -> CIImage {
        let filter = CIFilter.photoEffectMono()
        filter.inputImage = image
        return filter.outputImage!
    }
}
