// SelectionTests.swift

import CoreGraphics
import XCTest
@testable import TEAM

@MainActor
final class SelectionTests: XCTestCase {

    /*
     * Testing strategy for Selection.gesture(from:to:viewSize:photoSize:)
     *
     * partition on how far the finger moved:
     *   not at all
     *   less than tapSlop across, at least tapSlop down
     *   at least tapSlop across, less than tapSlop down
     *   exactly tapSlop both ways
     *   more than tapSlop both ways
     * partition on the direction of a box drag: down and right, up and left
     * partition on where the finger ends: inside the view, outside the view
     * partition on photo pixels per screen point: less than 1, exactly 1, more than 1
     * partition on the photo's shape: square, not square
     */

    private let square = CGSize(width: 100, height: 100)

    // covers: did not move, ends inside, 1 pixel per point, square
    func testNoMovementIsATap() {
        let here = CGPoint(x: 30, y: 40)
        let result = Selection.gesture(from: here, to: here, viewSize: square, photoSize: square)
        XCTAssertEqual(result, .tap(here))
    }

    // covers: less than tapSlop across only, more than 1 pixel per point, not square
    func testNarrowDragIsATapAtTheEnd() {
        let result = Selection.gesture(from: CGPoint(x: 50, y: 10), to: CGPoint(x: 55, y: 60),
                                       viewSize: CGSize(width: 200, height: 100),
                                       photoSize: CGSize(width: 800, height: 400))
        XCTAssertEqual(result, .tap(CGPoint(x: 220, y: 240)))
    }

    // covers: less than tapSlop down only, less than 1 pixel per point
    func testFlatDragIsATapAtTheEnd() {
        let result = Selection.gesture(from: CGPoint(x: 100, y: 50), to: CGPoint(x: 200, y: 55),
                                       viewSize: CGSize(width: 400, height: 200),
                                       photoSize: CGSize(width: 200, height: 100))
        XCTAssertEqual(result, .tap(CGPoint(x: 100, y: 27.5)))
    }

    // covers: exactly tapSlop both ways, down and right
    func testDragOfExactlyTapSlopIsABox() {
        let slop = Selection.tapSlop
        let result = Selection.gesture(from: CGPoint(x: 10, y: 10), to: CGPoint(x: 10 + slop, y: 10 + slop),
                                       viewSize: square, photoSize: square)
        XCTAssertEqual(result, .box(CGRect(x: 10, y: 10, width: slop, height: slop)))
    }

    // covers: more than tapSlop both ways, up and left, more than 1 pixel per point, not square
    func testDragUpAndLeftGivesTheSameBox() {
        let result = Selection.gesture(from: CGPoint(x: 80, y: 40), to: CGPoint(x: 20, y: 10),
                                       viewSize: CGSize(width: 100, height: 50),
                                       photoSize: CGSize(width: 300, height: 150))
        XCTAssertEqual(result, .box(CGRect(x: 60, y: 30, width: 180, height: 90)))
    }

    // covers: ends outside the view, more than tapSlop both ways after moving the end inside
    func testBoxStopsAtTheEdgeOfThePhoto() {
        let result = Selection.gesture(from: CGPoint(x: 50, y: 50), to: CGPoint(x: 150, y: -20),
                                       viewSize: square, photoSize: CGSize(width: 200, height: 200))
        XCTAssertEqual(result, .box(CGRect(x: 100, y: 0, width: 100, height: 100)))
    }

    // covers: ends outside the view, less than tapSlop across after moving the end inside
    func testDragOffTheEdgeFromNearItIsATapOnTheEdge() {
        let result = Selection.gesture(from: CGPoint(x: 95, y: 50), to: CGPoint(x: 130, y: 90),
                                       viewSize: square, photoSize: square)
        XCTAssertEqual(result, .tap(CGPoint(x: 100, y: 90)))
    }
}
