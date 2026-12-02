// Benchmark.swift
// On-device latency benchmark (proposal Sec. 3.1 / 3.3).
//
// For each compute-unit setting it measures, per image:
//   encoder      : encoder.prediction only
//   decoder      : one-click decoder.prediction only (embedding cached)
//   first_mask   : uncached image + available prompt -> displayable mask image
//                  (preprocess + encoder + decoder + mask rendering)
//   repeat_prompt: new click on the same image (decoder + mask rendering, embedding reused)
// Warm-up runs are discarded. Images are interleaved across trials to spread out
// run-order and thermal effects. Results: median and p95 (ms) plus a CSV of raw samples.
//
// Accuracy check (on by default): before timing each setting, every image is encoded and decoded
// (center click) once, and compared with the same model run on CPU + GPU, the setting that matches
// PyTorch on the Mac. CSV rows acc_emb_cosine (encoder output cosine similarity) and acc_mask_iou
// (IoU of the chosen low-res masks) hold these values in the "ms" column; they are not times.
// ~1.0 = same output as CPU + GPU. The Neural Engine gave badly wrong FP16 masks on the Mac.
//
// Memory: the app's physical footprint (the number iOS uses to decide when to kill an app; includes
// Core ML's GPU buffers), read before loading the models, right after loading, and every 5 ms by a
// background sampler from loading to the end of the timed trials (peak). CSV rows mem_before_load_mb,
// mem_after_load_mb, mem_end_of_run_mb, mem_peak_mb hold MB in the "ms" column. Each photo's work runs
// in its own autorelease pool so its outputs are freed right away, as a real app would. For clean numbers: fresh app launch,
// one compute-unit setting, accuracy check off (it loads a second copy of the model first).

import CoreML
import Darwin
import Foundation
import UIKit

/// The app's physical footprint in MB (what iOS counts against the app's memory limit).
func physFootprintMB() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return kr == KERN_SUCCESS ? Double(info.phys_footprint) / 1_048_576 : .nan
}

/// Polls the footprint on a background thread and keeps the maximum, so short-lived peaks inside a
/// prediction are caught too.
final class MemorySampler: @unchecked Sendable {  // state guarded by lock
    private let lock = NSLock()
    private var peak = 0.0
    private var running = false

    func start() {
        lock.lock(); peak = physFootprintMB(); running = true; lock.unlock()
        Thread.detachNewThread { [self] in
            while true {
                let v = physFootprintMB()
                lock.lock()
                if !running { lock.unlock(); break }
                peak = max(peak, v)
                lock.unlock()
                usleep(5_000)
            }
        }
    }

    func stop() -> Double {
        lock.lock(); running = false; peak = max(peak, physFootprintMB()); let p = peak; lock.unlock()
        return p
    }
}

struct MemoryStats: Identifiable {
    let id = UUID()
    let computeUnits: String
    let beforeLoadMB: Double
    let afterLoadMB: Double
    let peakMB: Double
}

struct AccuracyStats: Identifiable {
    let id = UUID()
    let computeUnits: String
    let meanCosine: Double
    let minCosine: Double
    let meanMaskIoU: Double
    let minMaskIoU: Double
}

struct LatencyStats: Identifiable {
    let id = UUID()
    let computeUnits: String
    let metric: String
    let median: Double
    let p95: Double
    let n: Int
}

func computeUnitsName(_ cu: MLComputeUnits) -> String {
    switch cu {
    case .cpuOnly: return "cpuOnly"
    case .cpuAndGPU: return "cpuAndGPU"
    case .cpuAndNeuralEngine: return "cpuAndNeuralEngine"
    case .all: return "all"
    @unknown default: return "unknown"
    }
}

private func percentile(_ xs: [Double], _ p: Double) -> Double {
    let s = xs.sorted()
    guard !s.isEmpty else { return .nan }
    let r = p * Double(s.count - 1)
    let lo = Int(r.rounded(.down)), hi = Int(r.rounded(.up))
    return s[lo] + (s[hi] - s[lo]) * (r - Double(lo))
}

private func ms(_ block: () throws -> Void) rethrows -> Double {
    let t0 = DispatchTime.now().uptimeNanoseconds
    try block()
    return Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
}

final class Benchmark {
    struct Config {
        var encoderName = "L0_encoder_fp16"
        var decoderName = "L0_decoder_fp16"
        var computeUnits: [MLComputeUnits] = [.cpuOnly, .cpuAndGPU, .all]
        var warmup = 15   // untimed passes; the Neural Engine needed more than 5 to settle
        var trials = 30   // timed passes over the image set
        var accuracyCheck = true
        var accuracyReference: MLComputeUnits = .cpuAndGPU
    }

    let config: Config
    let images: [UIImage]
    private(set) var csv = "compute_units,metric,trial,image,ms\n"
    private(set) var accuracy: [AccuracyStats] = []
    private(set) var memory: [MemoryStats] = []

    init(config: Config = Config(), images: [UIImage]) {
        self.config = config
        self.images = images
    }

    private func url(_ name: String) throws -> URL {
        if let u = Bundle.main.url(forResource: name, withExtension: "mlmodelc") { return u }
        throw NSError(domain: "TEAMBench", code: 1, userInfo: [NSLocalizedDescriptionKey: "\(name).mlmodelc not in bundle"])
    }

    /// Center click: a fixed, image-independent prompt so timing does not depend on labels.
    private func click(for img: UIImage, offset: CGFloat = 0) -> Prompt {
        let w = CGFloat(img.cgImage!.width), h = CGFloat(img.cgImage!.height)
        return Prompt(points: [CGPoint(x: w * (0.5 + offset), y: h * (0.5 + offset))], labels: [1])
    }

    /// Encoder output and chosen mask for every image (center click), for the accuracy check.
    private func outputs(_ pipe: SAMPipeline) throws -> [([Float], [Bool])] {
        try images.map { img in
            try autoreleasepool {
                try pipe.encode(pipe.preprocess(img))
                let out = try pipe.decode(click(for: img), multimask: true)
                return (floats(pipe.embedding!), maskBits(out.0, index: out.1))
            }
        }
    }

    func run(progress: (String) -> Void) throws -> [LatencyStats] {
        var results: [LatencyStats] = []
        accuracy = []
        memory = []
        var reference: [([Float], [Bool])] = []
        if config.accuracyCheck {
            progress("Accuracy reference (\(computeUnitsName(config.accuracyReference)))")
            reference = try outputs(SAMPipeline(encoderURL: url(config.encoderName),
                                                decoderURL: url(config.decoderName),
                                                computeUnits: config.accuracyReference))
        }
        for cu in config.computeUnits {
            let name = computeUnitsName(cu)
            progress("Loading models (\(name))")
            var loadMs = 0.0
            var pipe: SAMPipeline!
            let memBefore = physFootprintMB()
            let sampler = MemorySampler()
            sampler.start()
            loadMs = try ms { pipe = try SAMPipeline(encoderURL: url(config.encoderName),
                                                     decoderURL: url(config.decoderName), computeUnits: cu) }
            let memLoaded = physFootprintMB()
            if config.accuracyCheck {
                progress("\(name): accuracy check")
                var cos: [Double] = [], iou: [Double] = []
                for (i, (emb, mask)) in try outputs(pipe).enumerated() {
                    cos.append(cosine(emb, reference[i].0))
                    iou.append(maskIoU(mask, reference[i].1))
                    csv += "\(name),acc_emb_cosine,0,\(i),\(String(format: "%.6f", cos[i]))\n"
                    csv += "\(name),acc_mask_iou,0,\(i),\(String(format: "%.6f", iou[i]))\n"
                }
                accuracy.append(AccuracyStats(computeUnits: name,
                                              meanCosine: cos.reduce(0, +) / Double(cos.count), minCosine: cos.min() ?? .nan,
                                              meanMaskIoU: iou.reduce(0, +) / Double(iou.count), minMaskIoU: iou.min() ?? .nan))
            }
            var samples: [String: [Double]] = ["encoder": [], "decoder": [], "first_mask": [], "repeat_prompt": []]

            for t in 0..<(config.warmup + config.trials) {
                let timed = t >= config.warmup
                progress("\(name): \(timed ? "trial \(t - config.warmup + 1)/\(config.trials)" : "warm-up \(t + 1)/\(config.warmup)")")
                // Rotate the starting image each trial (interleaving).
                for k in 0..<images.count {
                    // Free this photo's outputs, pixel buffer and mask images right away instead of
                    // letting them pile up until the whole loop ends (inflated the memory peak).
                    try autoreleasepool {
                        let i = (k + t) % images.count
                        let img = images[i]
                        var encT = 0.0, decT = 0.0
                        let first = try ms {
                            let pb = try pipe.preprocess(img)
                            encT = try ms { try pipe.encode(pb) }
                            var out: (MLMultiArray, Int, Float)!
                            decT = try ms { out = try pipe.decode(click(for: img), multimask: true) }
                            _ = pipe.maskImage(out.0, index: out.1)
                        }
                        let rep = try ms {
                            let out = try pipe.decode(click(for: img, offset: 0.1), multimask: true)
                            _ = pipe.maskImage(out.0, index: out.1)
                        }
                        if timed {
                            let tr = t - config.warmup
                            for (m, v) in [("encoder", encT), ("decoder", decT), ("first_mask", first), ("repeat_prompt", rep)] {
                                samples[m]!.append(v)
                                csv += "\(name),\(m),\(tr),\(i),\(String(format: "%.3f", v))\n"
                            }
                        }
                    }
                }
            }
            let memEnd = physFootprintMB()
            let memPeak = sampler.stop()
            memory.append(MemoryStats(computeUnits: name, beforeLoadMB: memBefore, afterLoadMB: memLoaded, peakMB: memPeak))
            csv += "\(name),model_load,0,-1,\(String(format: "%.3f", loadMs))\n"
            for (m, v) in [("mem_before_load_mb", memBefore), ("mem_after_load_mb", memLoaded),
                           ("mem_end_of_run_mb", memEnd), ("mem_peak_mb", memPeak)] {
                csv += "\(name),\(m),0,-1,\(String(format: "%.1f", v))\n"
            }
            for m in ["encoder", "decoder", "first_mask", "repeat_prompt"] {
                let xs = samples[m]!
                results.append(LatencyStats(computeUnits: name, metric: m,
                                            median: percentile(xs, 0.5), p95: percentile(xs, 0.95), n: xs.count))
            }
        }
        return results
    }

    /// Writes raw samples + device info to Documents/ and returns the file URL.
    func saveCSV() throws -> URL {
        let dev = UIDevice.current
        var sys = utsname(); uname(&sys)
        let model = withUnsafePointer(to: &sys.machine) {
            $0.withMemoryRebound(to: CChar.self, capacity: 1) { String(cString: $0) }
        }
        let units = config.computeUnits.map(computeUnitsName).joined(separator: "+")
        let ref = config.accuracyCheck ? computeUnitsName(config.accuracyReference) : "off"
        let header = "# device=\(model) ios=\(dev.systemVersion) encoder=\(config.encoderName) decoder=\(config.decoderName) " +
            "units=\(units) accuracy_ref=\(ref) " +
            "warmup=\(config.warmup) trials=\(config.trials) images=\(images.count) thermal=\(ProcessInfo.processInfo.thermalState.rawValue)\n"
        let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "-")
        let file = dir.appendingPathComponent("bench_\(config.encoderName)_\(stamp).csv")
        try (header + csv).write(to: file, atomically: true, encoding: .utf8)
        return file
    }
}

// MARK: Accuracy-check helpers

/// Copies a 4-D MLMultiArray (float16 or float32, any strides) into a flat Float array.
func floats(_ a: MLMultiArray) -> [Float] {
    let shape = a.shape.map(\.intValue), st = a.strides.map(\.intValue)
    precondition(shape.count == 4, "expected a 4-D array")
    var out = [Float](); out.reserveCapacity(a.count)
    let ptr = a.dataPointer
    let f16 = a.dataType == .float16
    for i in 0..<shape[0] { for j in 0..<shape[1] { for k in 0..<shape[2] { for l in 0..<shape[3] {
        let off = i * st[0] + j * st[1] + k * st[2] + l * st[3]
        out.append(f16 ? Float(ptr.assumingMemoryBound(to: Float16.self)[off]) : ptr.assumingMemoryBound(to: Float.self)[off])
    } } } }
    return out
}

/// Thresholds one of the decoder's low-res masks (1 x 4 x 256 x 256 logits) at 0.
func maskBits(_ masks: MLMultiArray, index: Int) -> [Bool] {
    let all = floats(masks), side = masks.shape[2].intValue * masks.shape[3].intValue
    return all[(index * side)..<((index + 1) * side)].map { $0 > 0 }
}

func cosine(_ a: [Float], _ b: [Float]) -> Double {
    var dot = 0.0, na = 0.0, nb = 0.0
    for i in 0..<min(a.count, b.count) {
        let x = Double(a[i]), y = Double(b[i])
        dot += x * y; na += x * x; nb += y * y
    }
    return dot / (na.squareRoot() * nb.squareRoot() + 1e-12)
}

func maskIoU(_ a: [Bool], _ b: [Bool]) -> Double {
    var inter = 0, uni = 0
    for i in 0..<min(a.count, b.count) {
        if a[i] && b[i] { inter += 1 }
        if a[i] || b[i] { uni += 1 }
    }
    return uni == 0 ? 1 : Double(inter) / Double(uni)
}
