// EditorView.swift
// The app's one screen: a photo to tap on, the edits, and the photos to choose from.

import PhotosUI
import SwiftUI
import UIKit

struct EditorView: View {
    @StateObject private var editor = Editor()
    /// What the finger is drawing right now, before it lifts. nil when no finger is down.
    @GestureState private var drawing: Selection? = nil
    /// The photo last chosen from the library, if any.
    @State private var libraryChoice: PhotosPickerItem?
    /// What went wrong last, to show on screen. nil if nothing did.
    @State private var problem: String?

    /// The sample photos that come with the app. They are from ios/TEAMBench/BenchImages.
    private static let samples: [UIImage] = ["bench_15", "bench_3", "bench_17"].map { name in
        guard let url = Bundle.main.url(forResource: name, withExtension: "jpg"),
              let photo = UIImage(contentsOfFile: url.path) else {
            fatalError("add \(name).jpg to the app target")
        }
        return photo
    }
    private static let gap: CGFloat = 12
    private static let thumbnailSide: CGFloat = 52
    private static let thumbnailCorner: CGFloat = 8
    private static let dotSide: CGFloat = 16
    private static let lineWidth: CGFloat = 2

    var body: some View {
        VStack(spacing: EditorView.gap) {
            photoArea
            Text(problem ?? timing)
                .font(.footnote.monospacedDigit())
                .foregroundStyle(.secondary)
            Picker("Edit", selection: $editor.edit) {
                ForEach(Edit.allCases, id: \.self) { edit in
                    Text(edit.rawValue).tag(edit)
                }
            }
            .pickerStyle(.segmented)
            .disabled(editor.selection == nil)
            if editor.edit == .color {
                Slider(value: $editor.hue, in: 0...(2 * Double.pi))
            }
            photoChoices
        }
        .padding()
        .onAppear {
            // With the screen off the phone runs the model about 10 times slower, so keep it on.
            UIApplication.shared.isIdleTimerDisabled = true
        }
        .task {
            open(EditorView.samples[0])
        }
        .task(id: libraryChoice) {
            guard let data = try? await libraryChoice?.loadTransferable(type: Data.self),
                  let photo = UIImage(data: data) else { return }
            open(photo)
            libraryChoice = nil  // so that choosing the same photo again opens it again
        }
    }

    /// The photo. Tapping it or dragging a box on it selects an object.
    @ViewBuilder
    private var photoArea: some View {
        if let picture = editor.picture {
            Image(uiImage: picture)
                .resizable()
                .scaledToFit()
                .overlay {
                    GeometryReader { view in
                        touchArea(viewSize: view.size, photoSize: picture.size)
                    }
                }
                .frame(maxHeight: .infinity)
        } else {
            Text("Opening photo…")
                .frame(maxHeight: .infinity)
        }
    }

    /// A clear layer over the photo that turns touches into selections and marks where the
    /// user pointed. `viewSize` is the photo's size on screen, `photoSize` its size in pixels.
    private func touchArea(viewSize: CGSize, photoSize: CGSize) -> some View {
        func pointed(by finger: DragGesture.Value) -> Selection {
            Selection.gesture(from: finger.startLocation, to: finger.location,
                              viewSize: viewSize, photoSize: photoSize)
        }
        let toView = CGAffineTransform(scaleX: viewSize.width / photoSize.width,
                                       y: viewSize.height / photoSize.height)
        // The mark stays on screen only in Outline, so it does not sit on top of an edit.
        let marked = drawing ?? (editor.edit == .outline ? editor.selection : nil)

        return ZStack {
            Color.clear
            if let marked {
                mark(for: marked, toView: toView)
            }
        }
        .contentShape(Rectangle())
        .gesture(
            DragGesture(minimumDistance: 0)
                .updating($drawing) { finger, current, _ in
                    current = pointed(by: finger)
                }
                .onEnded { finger in
                    attempt { try editor.select(pointed(by: finger)) }
                }
        )
    }

    /// A dot for a tap, or a rectangle for a box. `toView` turns photo pixels into screen points.
    @ViewBuilder
    private func mark(for selection: Selection, toView: CGAffineTransform) -> some View {
        switch selection {
        case .tap(let point):
            Circle()
                .fill(.white)
                .overlay { Circle().stroke(.black, lineWidth: EditorView.lineWidth) }
                .frame(width: EditorView.dotSide, height: EditorView.dotSide)
                .position(point.applying(toView))
        case .box(let box):
            let frame = box.applying(toView)
            Rectangle()
                .stroke(.white, lineWidth: EditorView.lineWidth)
                .shadow(color: .black, radius: EditorView.lineWidth)
                .frame(width: frame.width, height: frame.height)
                .position(x: frame.midX, y: frame.midY)
        }
    }

    /// Buttons that open a sample photo or one from the library, and one that clears the selection.
    private var photoChoices: some View {
        HStack(spacing: EditorView.gap) {
            ForEach(EditorView.samples.indices, id: \.self) { i in
                Button {
                    open(EditorView.samples[i])
                } label: {
                    Image(uiImage: EditorView.samples[i])
                        .resizable()
                        .scaledToFill()
                        .frame(width: EditorView.thumbnailSide, height: EditorView.thumbnailSide)
                        .clipShape(RoundedRectangle(cornerRadius: EditorView.thumbnailCorner))
                }
            }
            PhotosPicker(selection: $libraryChoice, matching: .images) {
                Image(systemName: "photo.on.rectangle")
                    .frame(width: EditorView.thumbnailSide, height: EditorView.thumbnailSide)
            }
            Spacer()
            Button("Reset") { editor.clearSelection() }
                .disabled(editor.selection == nil)
        }
    }

    /// One line saying how long the phone took for what has happened so far.
    private var timing: String {
        guard let read = editor.readMs else { return " " }
        guard let found = editor.selectMs else {
            return String(format: "Photo read in %.0f ms. Tap an object, or drag a box around it.", read)
        }
        return String(format: "Photo read in %.0f ms, object found in %.0f ms, on this phone.", read, found)
    }

    private func open(_ photo: UIImage) {
        attempt { try editor.open(photo) }
    }

    /// Run `action`. If it fails, remember why, to show on screen.
    private func attempt(_ action: () throws -> Void) {
        do {
            try action()
            problem = nil
        } catch {
            problem = "That did not work: \(error)"
        }
    }
}
