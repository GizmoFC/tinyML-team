// BenchView.swift
// Minimal SwiftUI screen: pick encoder variant and compute units, run the benchmark, show median/p95
// and the accuracy check, share the CSV.
// Add bundled test images named bench_0.jpg ... bench_N.jpg to the app target.

import CoreML
import SwiftUI

enum UnitsChoice: String, CaseIterable, Identifiable {
    case allThree = "CPU, CPU+GPU, All"
    case neuralEngine = "All only"
    case gpu = "CPU+GPU only"
    var id: String { rawValue }
    var units: [MLComputeUnits] {
        switch self {
        case .allThree: return [.cpuOnly, .cpuAndGPU, .all]
        case .neuralEngine: return [.all]
        case .gpu: return [.cpuAndGPU]
        }
    }
}

struct BenchView: View {
    @State private var status = "Idle"
    @State private var stats: [LatencyStats] = []
    @State private var csvURL: URL?
    @State private var running = false
    @State private var encoderName = "L0_encoder_fp16"
    @State private var decoderName = "L0_decoder_fp16"
    @State private var unitsChoice = UnitsChoice.allThree
    @State private var accuracyCheck = true
    @State private var accuracy: [AccuracyStats] = []
    @State private var memory: [MemoryStats] = []

    private func loadImages() -> [UIImage] {
        (0..<50).compactMap { i in
            Bundle.main.url(forResource: "bench_\(i)", withExtension: "jpg").flatMap { UIImage(contentsOfFile: $0.path) }
        }
    }

    var body: some View {
        NavigationStack {
            List {
                Section("Model") {
                    TextField("Encoder model name", text: $encoderName)
                        .textInputAutocapitalization(.never).autocorrectionDisabled()
                    TextField("Decoder model name", text: $decoderName)
                        .textInputAutocapitalization(.never).autocorrectionDisabled()
                    Picker("Compute units", selection: $unitsChoice) {
                        ForEach(UnitsChoice.allCases) { Text($0.rawValue).tag($0) }
                    }
                    Toggle("Accuracy check vs CPU+GPU", isOn: $accuracyCheck)
                    Text("For memory: relaunch the app before each run, pick one setting, accuracy check off.")
                        .font(.caption).foregroundStyle(.secondary)
                    Button(running ? "Running…" : "Run benchmark") { start() }.disabled(running)
                    Text(status).font(.footnote).foregroundStyle(.secondary)
                    if let u = csvURL { ShareLink("Share CSV", item: u) }
                }
                if !accuracy.isEmpty {
                    Section("Accuracy vs CPU+GPU (1.000 = identical)") {
                        ForEach(accuracy) { a in
                            VStack(alignment: .leading, spacing: 2) {
                                Text(a.computeUnits).font(.subheadline.bold())
                                Text(String(format: "output cosine  mean %.4f  min %.4f", a.meanCosine, a.minCosine))
                                Text(String(format: "mask IoU       mean %.3f  min %.3f", a.meanMaskIoU, a.minMaskIoU))
                            }
                            .font(.footnote.monospacedDigit())
                        }
                    }
                }
                ForEach(Array(Set(stats.map(\.computeUnits))).sorted(), id: \.self) { cu in
                    Section(cu) {
                        if let mm = memory.first(where: { $0.computeUnits == cu }) {
                            HStack {
                                Text("memory (MB)")
                                Spacer()
                                Text(String(format: "peak %.0f  loaded %.0f  start %.0f", mm.peakMB, mm.afterLoadMB, mm.beforeLoadMB))
                                    .monospacedDigit()
                            }
                        }
                        ForEach(stats.filter { $0.computeUnits == cu }) { s in
                            HStack {
                                Text(s.metric)
                                Spacer()
                                Text(String(format: "p50 %.1f  p95 %.1f ms", s.median, s.p95)).monospacedDigit()
                            }
                        }
                    }
                }
            }
            .navigationTitle("TEAM bench")
        }
    }

    private func start() {
        running = true
        stats = []
        accuracy = []
        memory = []
        csvURL = nil
        let images = loadImages()
        var cfg = Benchmark.Config()
        cfg.encoderName = encoderName.trimmingCharacters(in: .whitespaces)
        cfg.decoderName = decoderName.trimmingCharacters(in: .whitespaces)
        cfg.computeUnits = unitsChoice.units
        cfg.accuracyCheck = accuracyCheck
        DispatchQueue.global(qos: .userInitiated).async {
            let bench = Benchmark(config: cfg, images: images)
            do {
                guard !images.isEmpty else { throw NSError(domain: "TEAMBench", code: 2,
                    userInfo: [NSLocalizedDescriptionKey: "No bench_*.jpg images in bundle"]) }
                let r = try bench.run { msg in DispatchQueue.main.async { status = msg } }
                let url = try bench.saveCSV()
                let acc = bench.accuracy, mem = bench.memory
                DispatchQueue.main.async { stats = r; accuracy = acc; memory = mem; csvURL = url; status = "Done: \(images.count) images"; running = false }
            } catch {
                DispatchQueue.main.async { status = "Error: \(error.localizedDescription)"; running = false }
            }
        }
    }
}
