// EditTests.swift

import CoreImage
import XCTest
@testable import TEAM

@MainActor
final class EditTests: XCTestCase {

    /*
     * Testing strategy for Edit.apply(to:mask:hue:)
     *
     * partition on this: outline, color, blur, gray, cutOut
     * partition on the mask at the pixel we look at: white (on the object), black (off it)
     * partition on hue: 0, more than 0
     *
     * The photo is one flat red, so a correct blur leaves it the same.
     * Colors are compared within `slack`, because Core Image rounds when it draws.
     */

    private let frame = CGRect(x: 0, y: 0, width: 8, height: 8)
    private let slack = 3
    private let context = CIContext()

    private var photo: CIImage { CIImage(color: CIColor(red: 0.8, green: 0.2, blue: 0.2)).cropped(to: frame) }
    private var onObject: CIImage { CIImage(color: .white).cropped(to: frame) }
    private var offObject: CIImage { CIImage(color: .black).cropped(to: frame) }

    /// - Returns: red, green and blue of the middle pixel of `image`, each from 0 to 255
    private func color(of image: CIImage) -> [Int] {
        var pixel = [UInt8](repeating: 0, count: 4)
        let middle = CGRect(x: image.extent.midX, y: image.extent.midY, width: 1, height: 1)
        context.render(image, toBitmap: &pixel, rowBytes: 4, bounds: middle,
                       format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB())
        return pixel.prefix(3).map { Int($0) }
    }

    /// - Returns: true if and only if every part of `a` is within `slack` of the same part of `b`
    private func close(_ a: [Int], _ b: [Int]) -> Bool {
        zip(a, b).allSatisfy { abs($0 - $1) <= slack }
    }

    // covers: every edit, hue 0 and more than 0
    func testResultCoversThePhotoExactly() {
        for edit in Edit.allCases {
            for hue in [0, 2.0] {
                XCTAssertEqual(edit.apply(to: photo, mask: onObject, hue: hue).extent, frame, "\(edit)")
            }
        }
    }

    // covers: outline, blur, gray, cutOut; mask white
    func testTheseEditsLeaveTheObjectAlone() {
        for edit in [Edit.outline, .blur, .gray, .cutOut] {
            let result = edit.apply(to: photo, mask: onObject, hue: 2)
            XCTAssertTrue(close(color(of: result), color(of: photo)), "\(edit)")
        }
    }

    // covers: color; mask white; hue 0, hue more than 0
    func testColorTurnsTheObjectOnlyWhenHueIsNotZero() {
        let same = Edit.color.apply(to: photo, mask: onObject, hue: 0)
        XCTAssertTrue(close(color(of: same), color(of: photo)))

        let turned = Edit.color.apply(to: photo, mask: onObject, hue: .pi)
        XCTAssertFalse(close(color(of: turned), color(of: photo)))
    }

    // covers: color, blur; mask black; hue more than 0
    func testColorAndBlurLeaveAFlatBackgroundAlone() {
        for edit in [Edit.color, .blur] {
            let result = edit.apply(to: photo, mask: offObject, hue: .pi)
            XCTAssertTrue(close(color(of: result), color(of: photo)), "\(edit)")
        }
    }

    // covers: outline; mask black
    func testOutlineDarkensTheBackground() {
        let before = color(of: photo)
        let after = color(of: Edit.outline.apply(to: photo, mask: offObject, hue: 0))
        XCTAssertLessThan(after[0], before[0] - slack)
    }

    // covers: gray; mask black
    func testGrayTakesTheColorOutOfTheBackground() {
        let after = color(of: Edit.gray.apply(to: photo, mask: offObject, hue: 0))
        XCTAssertTrue(close(after, [after[0], after[0], after[0]]), "\(after) is not a gray")
        XCTAssertFalse(close(after, color(of: photo)))
    }

    // covers: cutOut; mask black
    func testCutOutMakesTheBackgroundWhite() {
        let after = color(of: Edit.cutOut.apply(to: photo, mask: offObject, hue: 0))
        XCTAssertTrue(close(after, [255, 255, 255]), "\(after) is not white")
    }
}
