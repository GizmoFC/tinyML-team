# TEAM demo app

Tap an object in a photo, or drag a box around it. Then edit it. Everything runs on the phone.

- **Outline** shows what got selected.
- **Color** turns the object's colors. There is a slider.
- **Blur** and **Gray** change the background.
- **Cut out** keeps only the object.
- The line under the photo shows how long the phone took.

It builds and runs on an iPhone. The tests in `../TEAMTests` have not been run yet.

## The files

- `Selection.swift`: a tap or a box, and the rule that tells them apart.
- `Edit.swift`: the five edits.
- `Editor.swift`: the open photo, the selected object and the chosen edit. It runs the model.
- `EditorView.swift`: the one screen.
- `TEAMApp.swift`: starts the app.
- `../TEAMBench/SAMPipeline.swift`: shared with the timing app, used as it is.

## What you need

None of these are in git, like the rest of `coreml/`.

- `TEAMEncoder.mlpackage`: a copy of the final encoder, pruned + 8-bit
  (`L0_stage4-50_stage3-25_neck-25_encoder_w8`, 26 MB).
- `TEAMDecoder.mlpackage`: a copy of the 2-point decoder (`L0_decoder_fp16_fixed2`, made by
  `scripts/export_decoder_fixed.py`).
- `bench_15.jpg`, `bench_3.jpg` and `bench_17.jpg` from `../TEAMBench/BenchImages`.

To try another encoder, swap the file. No code change.

## Build

1. Xcode: File > New > Project > iOS App. Name it `TEAM`. SwiftUI, Swift, Storage: None.
   Save it outside the repo.
2. Delete the `ContentView.swift` and `TEAMApp.swift` that Xcode made.
3. Copy the five `.swift` files, `SAMPipeline.swift`, the two models and the three photos into the
   project's `TEAM` folder. Xcode picks them up by itself.
4. Target > Signing & Capabilities: pick your team. That is your Apple ID, and a free one works.
5. Plug in the iPhone, choose it at the top (not "My Mac"), press Run.
6. First time only, on the phone: Settings > General > VPN & Device Management > trust your Apple ID.

## Good to know

- The first launch after installing takes a few seconds.
- With a free Apple ID the app stops opening after 7 days. Press Run again.
- If signing complains about iCloud or Push Notifications, remove those two capabilities.
  The app does not use them.
- A tap and a box both reach the decoder as 2 points, so one small decoder file is enough.
  More taps per object would need the 3 to 6 point decoders and a small change in `SAMPipeline`.
- Models load with CPU + GPU, the setting whose masks match PyTorch.
- The app keeps the screen on. With the screen off the phone runs the model about 10x slower.
- Color does nothing to white, gray or black objects. Pick something colorful.
- Tests are optional. Put the two files from `../TEAMTests` in a unit test target and press Cmd-U
  with the iPhone chosen.
