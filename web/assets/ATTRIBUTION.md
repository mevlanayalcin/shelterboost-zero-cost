# Demo Media Provenance & License Manifest

All 14 demo pet portraits under `web/assets/demo/` (`SB-0001.webp` through `SB-0012.webp`, `sample_personal_pet.webp`, and `sample_dim_intake.webp`) are **100% synthetic AI-generated fictional pet portraits** created specifically for the ShelterBoost interactive demo.

- **Zero Kaggle Competition Data:** No PetFinder.my Adoption Prediction or Pawpularity photograph, CSV row, or rescuer record is redistributed anywhere in this repository or static app.
- **License:** Released under CC0 1.0 / MIT alongside the project code.

| Asset ID | Demo Subject | File | Size | Dimensions |
|---|---|---|---|---|
| `SB-0001` | Biscuit | `assets/demo/SB-0001.webp` | 27.4 KB | 512×512 WebP |
| `SB-0002` | Mochi | `assets/demo/SB-0002.webp` | 29.2 KB | 512×512 WebP |
| `SB-0003` | Tofu | `assets/demo/SB-0003.webp` | 33.0 KB | 512×512 WebP |
| `SB-0004` | Juniper | `assets/demo/SB-0004.webp` | 33.9 KB | 512×512 WebP |
| `SB-0005` | Pebble | `assets/demo/SB-0005.webp` | 30.1 KB | 512×512 WebP |
| `SB-0006` | Nori | `assets/demo/SB-0006.webp` | 15.9 KB | 512×512 WebP |
| `SB-0007` | Waffles | `assets/demo/SB-0007.webp` | 49.4 KB | 512×512 WebP |
| `SB-0008` | Saffron | `assets/demo/SB-0008.webp` | 23.7 KB | 512×512 WebP |
| `SB-0009` | Cinder | `assets/demo/SB-0009.webp` | 26.5 KB | 512×512 WebP |
| `SB-0010` | Basil | `assets/demo/SB-0010.webp` | 54.1 KB | 512×512 WebP |
| `SB-0011` | Hazel | `assets/demo/SB-0011.webp` | 21.7 KB | 512×512 WebP |
| `SB-0012` | Pickle | `assets/demo/SB-0012.webp` | 23.1 KB | 512×512 WebP |
| `sample_personal_pet` | Bella (Sample Owner Pet) | `assets/demo/sample_personal_pet.webp` | 26.1 KB | 512×512 WebP |
| `sample_dim_intake` | Dim Kennel Intake Sample | `assets/demo/sample_dim_intake.webp` | 38.8 KB | 512×512 WebP |

## Demo reference codes

Each SVG under `web/assets/references/` encodes only its listing ID followed by `-SPOT`, such as `SB-0001-SPOT`. These QR codes contain no payment address, transfer instructions or external link. They illustrate the reference field a shelter can reconcile against a sample statement.

## Upstream Pretrained Models, Runtime & Dataset Attribution

Upstream pretrained weights and third-party runtimes retain their respective licenses and are not relicensed under MIT (per Kaggle Competition Rules B.5(a)):

| Component | Upstream Source | License | Role in ShelterBoost |
|---|---|---|---|
| `google/siglip-so400m-patch14-384` | Google (`huggingface.co/google/siglip-so400m-patch14-384`) | **Apache-2.0** | Frozen offline teacher vision embeddings (not shipped to browser) |
| `facebook/dinov2-large` | Meta AI (`huggingface.co/facebook/dinov2-large`) | **Apache-2.0** | Frozen offline teacher vision embeddings (not shipped to browser) |
| `MobileNetV3-Small` | PyTorch / TorchVision (`torchvision.models.mobilenet_v3_small`) | **BSD-3-Clause** | Distilled browser vision student backbone (`shelterboost_pawpularity_int8.onnx`, `3.89 MB`) |
| `onnxruntime-web@1.20.1` | Microsoft (`github.com/microsoft/onnxruntime`) | **MIT** | Client-side WebAssembly ONNX execution engine |
| `petfinder-adoption-prediction` & `petfinder-pawpularity-score` | PetFinder.my / Kaggle starter datasets | Competition Data (non-commercial / competition use; **0 bytes redistributed**) | Offline training & leakage-controlled grouped 5-fold CV only |
| ShelterBoost code & web app | `github.com/mevlanayalcin/shelterboost-zero-cost` | **MIT** | Original application, pipeline, tests, and Canvas studio |
| ShelterBoost documentation & writeup | `README.md`, `writeup/*`, `SPEC_V2.md` | **CC BY 4.0** | Technical report, pilot protocol, and walkthrough script |
