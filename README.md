# SignFlow: Continuous Indian Sign Language Recognition Prototype

A continuous gloss-recognition prototype for Indian Sign Language (ISL) built from scratch, inspired by the SignFlow architecture. It accepts a continuous video sequence containing multiple ISL signs and directly decodes an ordered gloss/token sequence.

```text
Input:  prerecorded video (.mp4) containing continuous ISL signs (e.g. i_want_water.mp4)
Output: Ordered gloss sequence (e.g. I WANT WATER)
```

---

## 1. Architecture Overview

SignFlow couples a spatio-temporal 3D CNN backbone with a temporal Transformer encoder and a Connectionist Temporal Classification (CTC) alignment head:

```text
       RGB Video Frames [B, C, T, H, W]
                      ↓
       Spatial Preprocessing & Resizing (112×112)
                      ↓
       Temporal Sampling (~6 FPS dynamic stride)
                      ↓
       ImageNet Normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                      ↓
       MC3-18 3D CNN (BasicStem + 4 Spatio-Temporal Residual Stages)
                      ↓
       Spatial Average Pooling (H×W → 1×1) ⇒ Spatio-Temporal Embeddings [B, T, 512]
                      ↓
       Linear Projection (512 → 256) + Sinusoidal Positional Encoding
                      ↓
       Transformer Encoder (2 Layers, 4 Attention Heads, d_model=256, d_ff=512)
                      ↓
       Linear Gloss Classifier [B, T, Vocab_Size]
                      ↓
       CTC Loss (Training, zero-infinity protection)
                      ↓
       Greedy CTC Decoding (Inference, collapse repeats & drop blanks)
                      ↓
       Ordered Gloss Sequence (e.g., "I WANT WATER")
```

### Mermaid Architecture Diagram

```mermaid
flowchart TD
    A["Raw Input Video (.mp4 / frames)"] --> B["Temporal Downsampler (~6 FPS)"]
    B --> C["Preprocessing & Normalization (112x112)"]
    C --> D["MC3-18 3D CNN Backbone (Kinetics-400 Pretrained)"]
    D --> E["Spatial Pooling (B, T, 512)"]
    E --> F["Positional Encoding & Projection (B, T, 256)"]
    F --> G["Transformer Encoder (2 Layers, 4 Heads)"]
    G --> H["Linear Classifier (B, T, Vocab)"]
    H --> I["Greedy CTC Decoding"]
    I --> J["Ordered Gloss / Token Sequence"]
```

---

## 2. Paper-Inspired Elements vs. Project Adaptations

To maintain strict scientific integrity, paper-grounded principles are explicitly delineated from prototype engineering adaptations:

| Aspect | Paper-Inspired / Original Principles | Project Adaptations for RTX 2050 (4 GB VRAM) |
| :--- | :--- | :--- |
| **Visual Backbone** | MC3-18 (Mixed 3D/2D Convolutions) capturing early spatio-temporal dynamics | Pretrained MC3-18 Kinetics-400 weights loaded locally; parameters frozen during initial feature alignment to prevent VRAM spikes. |
| **Temporal Downsampling** | Temporal reduction to ~6 FPS to align continuous signing gestures with CTC constraints | Stride $k = \max(1, \text{round}(fps / 6.0))$ with guaranteed minimum temporal frames $T \ge L_{\text{target}}$ to avoid CTC degeneracies. |
| **Temporal Modeling** | Transformer self-attention across video timesteps | Compact 2-layer Transformer encoder ($d_{\text{model}}=256$, 4 heads, $d_{\text{ff}}=512$) optimized for 4 GB VRAM budgets. |
| **Sequence Alignment** | Connectionist Temporal Classification (CTC) without frame-level alignment labels | PyTorch `nn.CTCLoss` with zero-infinity protection, variable-length padding masks, and greedy CTC decoding. |
| **Input Resolution** | 224×224 or higher | Reduced to 112×112 spatial resolution for fast training and low VRAM footprint. |
| **Dataset & Annotations** | Large-scale continuous gloss benchmarks (PHOENIX-2014T, CSL) | ISL-CSLRT Corpus (663 usable sequences, 97 sentences, 7 signers). Targets derived from `ISL Corpus sign glosses.csv`. |

> [!WARNING]
> **Important Label Limitation**:
> Dataset sentence names and CSV entries provide English-derived token sequences (`SIGN GLOSSES`) rather than phonetically or linguistically verified Indian Sign Language gloss annotations. In this project, they serve strictly as baseline engineering targets. Genuine linguistic ISL gloss recognition requires expert-validated ISL grammar annotations.

---

## 3. Dataset & Signer-Independent Split

The prototype utilizes the **ISL-CSLRT** (Indian Sign Language Continuous Sign Language Recognition and Translation) corpus:
- **Total Usable Sequences**: 663 sentence-level recordings
- **Unique Sentences**: 97 classes
- **Total Signers**: 7
- **Sequence Lengths**: 6 to 147 raw frames
- **Signer-Independent Split Strategy**:
  - **Training Set**: Signers `1`, `2`, `3`, `4`, `5` (~474 sequences)
  - **Validation Set**: Signer `7` (~93 sequences)
  - **Test Set**: Signer `6` (~96 sequences)

---

## 4. Setup Instructions

### Environment Setup

Ensure Python 3.10+ is available with PyTorch and OpenCV:

```powershell
# Create or activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install requirements
pip install -r requirements.txt
```

---

## 5. Training

To train the SignFlow model using the strict signer-independent split:

```powershell
python train_signflow.py `
  --frames-root "data\ISL_CSLRT_Corpus\Frames_Sentence_Level" `
  --gloss-csv "data\ISL_CSLRT_Corpus\corpus_csv_files\ISL Corpus sign glosses.csv" `
  --output-dir "artifacts\signflow_ctc" `
  --image-size 112 `
  --hidden-dim 256 `
  --num-layers 2 `
  --num-heads 4 `
  --target-fps 6.0 `
  --batch-size 8 `
  --epochs 25 `
  --lr 5e-4
```

### Checkpoint Contents

Checkpoints are saved to `artifacts\signflow_ctc\best.pt` containing:
- `model_state_dict`: Full weights for MC3-18 backbone and Transformer CTC head
- `vocabulary`: Bidirectional token mappings (`token_to_idx` and `idx_to_token`)
- `model_config`: Model hyperparameters (dimensions, layers, heads, dropout)
- `frame_size`: Frame resolution (112×112)
- `sampling_config`: Temporal sampling rate (~6 FPS), bounds, and mode
- `normalization_values`: ImageNet mean and std
- `best_val_ter`: Best validation Token Error Rate
- `signer_splits`: Documented signer subsets (Train: 1–5, Val: 7, Test: 6)

---

## 6. Video Inference

Run continuous gloss inference on any raw video file without relying on filenames or ground-truth annotations:

```powershell
python predict_video.py `
  --input "data\ISL_CSLRT_Corpus\Videos_Sentence_Level\bring water for me\bring water for me (1).MP4" `
  --checkpoint "artifacts\signflow_ctc\best.pt"
```

Expected standard output:
```text
Input video: data\ISL_CSLRT_Corpus\Videos_Sentence_Level\bring water for me\bring water for me (1).MP4
Frames used: 16
Predicted sequence: BRING WATER ME
```

### Optional Debug Mode

Pass `--debug` to inspect intermediate tensor representations, save sampled frames, and inspect logits:

```powershell
python predict_video.py `
  --input "path\to\video.mp4" `
  --checkpoint "artifacts\signflow_ctc\best.pt" `
  --debug `
  --debug-dir "artifacts\debug"
```

Debug outputs saved:
- `sampled_frames/`: Extracted and preprocessed RGB frames as `.jpg` images
- `logits.npy`: Raw logits tensor from the classifier
- `debug_summary.json`: Detailed tensor shapes, logit statistics, and decoded token IDs

---

## 7. Model Evaluation & Baseline Comparison

To evaluate performance across signer splits and compare against the ResNet-18 + BiLSTM baseline:

```powershell
python evaluate_model.py `
  --checkpoint "artifacts\signflow_ctc\best.pt" `
  --split test
```

Reports:
- Exact Signer Split (Test: Signer 6, Validation: Signer 7)
- Reference sequence vs. Predicted sequence
- Token Error Rate (TER / WER)
- Edit distance breakdown: Substitutions ($S$), Insertions ($I$), Deletions ($D$)
- Comparison table vs existing ResNet-18 + BiLSTM + CTC baseline

---

## 8. Verifying Video Grounding

To prove that model predictions originate strictly from decoded video frames and not from filenames or directory structures:

```powershell
python test_video_grounding.py `
  --checkpoint "artifacts\signflow_ctc\best.pt"
```

This test:
1. Copies two distinct ISL videos to anonymized paths (`neutral_sample_001.mp4` and `neutral_sample_002.mp4`).
2. Confirms that no label information exists in the filenames or paths.
3. Decodes the video frames and computes predictions purely through the neural network.
4. Asserts that logits and representations diverge based on visual pixel content.

---

## 9. Current Limitations

1. **Vocabulary Coverage**: 166 unique gloss tokens trained on 97 continuous sentence classes.
2. **Grammar & Semantics**: Uses greedy CTC decoding without external language model rescoring.
3. **ISL Grammar vs. Spoken English**: As documented, annotations reflect spoken English sentence mappings rather than linguistic ISL grammar rules (topic-comment, non-manual markers).
4. **Lighting & Angle**: Best suited for frontal signer views consistent with the ISL-CSLRT recording environment.
