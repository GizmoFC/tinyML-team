# TEAM demo app

Tap an object in a photo. The phone finds it. Then you edit it.
No server and no Wi-Fi.

## What you can do

- **Outline:** see what got selected
- **Color:** change the object's color
- **Blur** or **Gray:** change the background
- **Cut out:** keep only the object

You can also drag a box around the object.

## Build it

1. In Xcode, make a new iOS App called `TEAM`. Pick SwiftUI and Storage: None.
2. Delete `ContentView.swift` and `TEAMApp.swift`.
3. Copy these into the project's `TEAM` folder:
   - the five `.swift` files here
   - `../TEAMBench/SAMPipeline.swift`
   - `TEAMEncoder.mlpackage` and `TEAMDecoder.mlpackage`
   - `bench_15.jpg`, `bench_3.jpg`, `bench_17.jpg` from `../TEAMBench/BenchImages`
4. Under Signing & Capabilities, pick your team. A free Apple ID works.
5. Choose your iPhone at the top and press Run.
6. First time only: on the phone, trust your Apple ID in
   Settings > General > VPN & Device Management.

## The two models

They are not in git. Make a copy of each and rename it.

- `TEAMEncoder` is `L0_stage4-50_stage3-25_neck-25_encoder_w8`
- `TEAMDecoder` is `L0_decoder_fp16_fixed2`

## Tips

- The first launch takes a few seconds.
- With a free Apple ID, press Run again after 7 days.
- Color needs a colorful object.

More notes are in `docs/details.md`, at the top of the repo.
