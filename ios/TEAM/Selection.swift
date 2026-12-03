// Selection.swift
// How the user points at an object: a tap on it, or a box drawn around it.

import CoreGraphics

/// An immutable way of pointing at one object in a photo.
///
/// Positions are in photo pixels, with (0, 0) at the photo's top left corner.
enum Selection: Equatable {
    /// A tap on the object.
    case tap(CGPoint)
    /// A box around the object. Requires width > 0 and height > 0.
    case box(CGRect)

    /// A finger has to move at least this far, both across and down, to draw a box.
    /// Anything shorter is a tap. In screen points.
    static let tapSlop: CGFloat = 12

    /// Work out what a finger gesture on the photo means.
    ///
    /// - Parameters:
    ///   - start: where the finger went down, in the coordinates of the view showing the photo
    ///   - end: where the finger is now, in the same coordinates
    ///   - viewSize: size of that view, which the photo fills exactly. Requires width, height > 0.
    ///   - photoSize: size of the photo in pixels. Requires width, height > 0.
    /// - Returns: the box with opposite corners `start` and `end` if they are at least `tapSlop`
    ///   apart both across and down, otherwise a tap at `end`. A point outside the view is
    ///   first moved to the nearest point inside it.
    static func gesture(from start: CGPoint, to end: CGPoint, viewSize: CGSize, photoSize: CGSize) -> Selection {
        precondition(viewSize.width > 0 && viewSize.height > 0, "the view must have a size")
        precondition(photoSize.width > 0 && photoSize.height > 0, "the photo must have a size")

        func insideView(_ point: CGPoint) -> CGPoint {
            CGPoint(x: min(max(point.x, 0), viewSize.width), y: min(max(point.y, 0), viewSize.height))
        }
        let first = insideView(start), last = insideView(end)
        let toPhoto = CGAffineTransform(scaleX: photoSize.width / viewSize.width,
                                        y: photoSize.height / viewSize.height)

        let across = abs(first.x - last.x), down = abs(first.y - last.y)
        if across < tapSlop || down < tapSlop {
            return .tap(last.applying(toPhoto))
        }
        let box = CGRect(x: min(first.x, last.x), y: min(first.y, last.y), width: across, height: down)
        return .box(box.applying(toPhoto))
    }
}
