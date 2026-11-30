# Residual-only MOS experiments

## Three-class author reference for rerunning 9197

Configuration: `src/configs/mos_semanticKitti_residual_stack_mfmos_reference.yaml`.
The existing `tools/train_temporal_mos_e2e.py` dispatches this explicitly enabled
mode to `helper.mfmos_reference_training`. Historical binary configurations retain
their original trainer/model/dataset behavior. This is a reconstructed MF-MOS (i)
motion-only experiment, without semantic branch, CA or SIEM.

The reference uses the author's already generated
`residual_images_1_MFMOS` through `residual_images_8_MFMOS` NPY directories for all
splits, with fixed offsets 1..8. The unchanged author parser handles Current
projection, 0/1/2 targets, spatial translation/Y flip and point dropout. As in the
released parser, precomputed residuals are not geometrically transformed; all
channels are masked by the augmented Current occupancy. Version markers, source
hashes, poses/calibration, all residual filenames and representative arrays are
checked before training. Per-run symlinks supply the original folder names.

The model is our `mfmos_motion` encoder/decoder with a three-class MOS head:
6,604,931 parameters. Loss uses the original Float32 class-statistic accumulation,
softmax/clamp/log/Double-NLL plus original Lovasz, with rank-local reduction.
BatchNorm reproduces the actual local DDP fallback, with buffer broadcast off.
Seed 1024, sampler seed 0, SGD .01/.9/.0001, one warmup epoch, decay .99,
batch 8/GPU, no AMP/accumulation/clipping, train `drop_last=True`.

Rank zero selects the best projected mean IoU on 4,064 validation scans
(`drop_last=True`, matching author run 10578). Final evaluation reloads
`best_mean_iou.pt`, uses all 4,071 validation scans and original author 3-class
argmax/KNN (5/5/1/1). Point predictions, CSV/JSON and the unchanged official
evaluator output are saved in the run's `evaluation/` folder. Ignore predictions
on labeled pixels are counted explicitly. This uses 100 epochs and the modern
v2 container; these remain deviations from the paper's 150-epoch protocol and
old runtime. The exact unpublished ablation entry is not claimed reproduced.

Start on the HPC:

```bash
cd /home_cu/s210891/LiDARSensorForecaster
bash submit_train_mfmos_residual_reference_p2.sh
```

For the controlled comparison with job 11056, use the separate configuration
that disables spatial scene augmentation in this repository's dataset adapter:

```bash
MF_REFERENCE_CONFIG=src/configs/mos_semanticKitti_residual_stack_mfmos_reference_no_spatial_aug.yaml \
  bash submit_train_mfmos_residual_reference_p2.sh
```

It sets `mfmos_reference.spatial_augmentation: false` and uses the run name
`MOS_residual_stack_mfmos_reference_no_spatial_aug_100ep`. Scans/labels receive
no random translation, Y flip or point dropout, so they keep the geometry of
the cached residuals. The eight fixed residual offsets, training selection,
model, losses, BatchNorm, batch size, 100 epochs and evaluation are identical
to the original reference configuration. The switch is recorded in run and
checkpoint metadata. Both the separate MF-MOS repository and all vendored
author sources remain unchanged. The original configuration keeps the prior
augmentation behavior for comparison.

The full launcher requests two A100 40GB GPUs on P2, 24 CPUs and 128GB RAM. The
real-data smoke run 11054 used about 9.05 GiB of allocated training VRAM at
batch 8 on one A100 40GB. The launcher
snapshots sources/config, stages and hashes the existing v2 image, then runs an
independent GPU forward/backward preflight before the real training process.
`--smoke` instead requests one A100 40GB, two real train/validation batches and
two point-evaluation frames. Logs are under
`logs/mos/MOS_residual_stack_mfmos_reference[_smoke]_job-<id>/`, with CSV and
TensorBoard in the timestamped child run. Slurm output is
`logs/slurm/mfmos-residual-reference-<id>.out/.err`.

Standalone evaluation uses `tools/evaluate_mfmos_residual_reference.py`
(`--checkpoint`, `--output-dir`, optional `--dataset-root`). The historical binary
benchmark's probability-threshold interface is not used for this three-class run.

`tests/test_mfmos_residual_reference.py` checks original-module forward/backward
parity, author loss/gradients, raw parser/augmentation parity, provenance failures,
binary checkpoint compatibility, rank-zero validation under two-process DDP,
checkpoint/resume and full official point evaluation on isolated fixture data.

### Descriptive temporal-channel dependency analysis

`tools/analyze_residual_temporal_channels.py` evaluates a fixed three-class
ResidualStack checkpoint with 25 paired input conditions: full, zeroing each
lag, replacing each lag by its nearest neighbor, individual lags, short/long
groups, repeated single lags, and all-zero residuals. Current occupancy, point
targets, model weights, BatchNorm evaluation state and original KNN stay fixed.
It also records input gradients, absolute Gradient x Input and signed input-gate
derivatives for the mean moving-versus-static logit margin on GT-moving pixels.

Run `sbatch hpc/analyze_residual_temporal_channels_p2.slurm` on the HPC; an
optional first argument selects another compatible checkpoint. The default is
11771's best projected-mean-IoU checkpoint. The job uses one P2 A100 40GB and
all 4,063 sequence-08 frames with offsets 1..8 available. Output goes to
`logs/mos/temporal_channel_analysis_job-<id>/analysis/`: per-frame CSVs,
manifest/model hashes, `results.json`, `summary.csv`, PNG and PDF. The script's
`--summarize-only` regenerates summaries from saved per-frame results.

These are descriptive observations: no bootstrap, CIs, p-values or model
updates are performed. Positive IoU drops indicate worse performance under
that particular intervention, not an independent additive channel contribution.
Attribution shares describe local sensitivity, not percentages of accuracy.
Residuals are already pairwise temporal comparisons, not raw historical scans.
Matched retraining is needed to establish whether eight lags improve attainable
performance over a single lag. Method selection and limitations are recorded in
`experiments/history_usage/temporal_channel_methods_review.json`.

### Siamese Current/History counterpart (job 9196)

`tools/analyze_siamese_temporal_usage.py` applies the same descriptive approach
to the confirmed raw-frame CA reference: `best_moving_iou.pt`, epoch 84, SHA256
`465a77d94a4e167589039513f9621ab0ec6889904517d17b5de8724f33071952`.
It accepts Current and one ego-motion-aligned History at lag 8, with normalized
XYZ, range and intensity. It does not reinterpret the residual-stack job 9197
as a Siamese model.

Use `sbatch hpc/analyze_siamese_temporal_usage_p2.slurm` on the HPC. The job
requests one P2 A100 40GB. Output is under
`logs/mos/siamese_temporal_usage_job-<id>/analysis/`.
The full baseline covers all 4,071 validation scans; paired comparisons and
gradients use the 4,063 frames with a complete lag-8 history. Interventions zero
normalized History values, invalidate its attention keys, replace History by
Current or an unrelated donor, zero Current/both inputs, bypass CA, or mask
encoded History/Current paths. Current feature masking includes every decoder
skip; Current occupancy and all point labels remain fixed throughout.

Binary KNN uses the historical evaluation's geometry and tie rule, sharing
label-independent neighbor searches across conditions. Tests and the first
real frame check parity against the unchanged original benchmark routine.
The normal feature-bank probe is also checked against the original forward.
Input Gradient x Input is saved by frame and feature, alongside bottleneck
Gradient x Activation and current-skip sensitivities. All are measured in eval
mode, avoiding artificial frame coupling through training-mode BatchNorm.
No training, bootstrap, statistical significance claims or parameter updates
are involved; checkpoint hashes are verified and model state hashes compared
before/after. `--summarize-only` rebuilds JSON/CSV/PNG/PDF summaries.

Two opt-in additions to the existing Current/History pipeline:

| Configuration | Processing |
| --- | --- |
| `src/configs/mos_semanticKitti_mfmos_residual_stack.yaml` | Eight channels jointly encoded by SalsaNext; no attention |
| `src/configs/mos_semanticKitti_mfmos_residual_attention.yaml` | Eight single-channel images through one shared encoder; offset 1 supplies Query and decoder skips, seven other residuals supply Keys/Values |

Existing temporal configurations and checkpoint parameter layouts remain supported.
Neither new model receives range, XYZ, intensity, a second residual stack, an
auxiliary task, or a semantic gate. Geometry is still used by preprocessing,
current-point label projection and optional point-space evaluation/KNN.

## Optional common MF-MOS Motion backbone

`mos_model_params.backbone_variant: mfmos_motion` adopts the active Motion-path
blocks from pinned `modules/MFMOS.py` and `modules/BaseBlocks.py`: one 32-channel
input context block, four average-pooling stages with kernel/stride `(2,4)` and
zero padding, the 256-channel bottleneck, and rectangular `(2,4)` pixelshuffle.
Decoder convolutions take `C/8` shuffled channels instead of `C/4`. The remaining
convolutions, dilations, channel widths and skip connections follow those blocks.
The binary task head and raw-logit loss interface stay common to our experiments;
the reference uses an additional ignored output class. This is the published
Motion-path topology without its semantic/MGA branch, not a released standalone
implementation of the paper's 64.96% ablation (none is provided in the repo).

At 64x2048 the bottleneck is `[B,256,4,8]`, and the output stays `[B,2,64,2048]`.
Height must be divisible by 16 and width by 256. The same variant is supported by
the joint residual stack, residual Siamese attention, Current/History temporal
E2E (including its optional movable head), and single-frame SalsaNextMOS.
All use the same encoder/decoder implementation; input channels and fusion remain
specific to the experiment. Attention still uses 256 feature channels, but its
spatial radius acts on the coarser grid and must be interpreted accordingly.

New comparison configurations, leaving historical configurations unchanged:

| Config file in `src/configs/` | Input / fusion |
| --- | --- |
| `mos_semanticKitti_residual_stack_mfmos_motion.yaml` | Eight residuals jointly encoded |
| `mos_semanticKitti_residual_attention_mfmos_motion.yaml` | Eight individually encoded residuals, Siamese cross-attention |
| `mos_semanticKitti_temporal_e2e_mfmos_motion.yaml` | Current/History XYZRI, Siamese cross-attention |
| `mos_semanticKitti_temporal_e2e_no_ca_mfmos_motion.yaml` | Current/History XYZRI, Siamese pointwise concat-MLP fusion (run B) |

All four currently use dropout 0.2, microbatch 8/GPU, accumulation 1, two loader
workers per rank, effective batch 16 on two GPUs, 100 epochs, SGD 0.01 and geometric
augmentation off. The user has disabled deterministic cuDNN selection consistently
in the comparison configs. Existing residual
caches can be reused. The temporal MF-MOS residual-group sampling stays enabled;
it is independent of geometric augmentation. We adopt the user's working
assumption that the paper runs omitted the commented residual flip, rather than
claiming this is established by the published ablation logs. No new geometric
augmentation is implemented.

The raw Current/History comparison retains its existing 19,130 training targets;
the residual models retain the author manifest's 8,379 targets. Identical
backbones remove a backbone-layout difference, but do not isolate input alone:
target selection, temporal coverage and fusion/input grouping still differ.
Paper training uses 150 epochs, so these 100-epoch configurations remain this
pipeline's controlled backbone comparison rather than a full paper reproduction.

Use the existing submission wrapper for any of these four configurations, e.g.:

```bash
bash submit_train_mfmos_residuals_2gpu.sh src/configs/mos_semanticKitti_residual_stack_mfmos_motion.yaml
```

Omitting `backbone_variant` (or setting `legacy`) preserves the old parameter
layout, initialization and `(2,2)` downsampling. Old and new layouts require
separate training runs; strict checkpoint loading/resume rejects mixing them.
New run configurations record the backbone layout and pinned block reference.
Checkpoint reconstruction in the benchmark uses the saved variant automatically.

`tests/test_mfmos_backbone.py` checks bit-exact context/residual/decoder block
outputs and input/parameter gradients against the pinned source with shared
weights and dropout inactive. It also checks full-resolution tensor shapes,
training/backward for all three inputs and the movable head, benchmark checkpoint
loading, resume, and two-rank accumulation with uneven validation. Numerical
block parity does not establish reproduction of the paper's unpublished ablation
training recipe or accuracy.

Backbone-change verification: 182 tests in the isolated
`/tmp/mfmos-backbone-verification/LiDARSensorForecaster` tree, 177 passed and five
hardware-dependent tests skipped. Historical fixtures were retained from the
previous isolated verification tree; production configurations were not replaced
with those fixtures. Log: `/tmp/mfmos-backbone-full-regression.log`.
The actual best checkpoint from job 8387 also strictly loaded under the default
legacy variant and produced finite outputs after the change. No full GPU
training run or new Slurm training job was started during implementation.

## Run B: Current/History without cross-attention

Run B copies A's data, optimizer, loss, tracking, MF-MOS backbone and training
settings. Only the run name and `mos_model_params.temporal_fusion: concat_mlp`
differ. `fusion: bottleneck_only` continues to specify the fusion location.
Omitting `temporal_fusion` selects the historical `cross_attention` implementation
with its original parameter layout, construction order and default initialization.
Both variants retain the same shared encoder and four Current decoder skips.

The new `BottleneckConcatFusion` has no attention module, Q/K/V projections,
softmax, spatial search, null token or semantic gate. At 64x2048:

1. Current and History encode to `[B,256,4,8]` each.
2. Invalid History features are replaced with zero using the pooled occupancy.
3. Concatenation gives `[B,512,4,8]`.
4. `Conv1x1(512,256) -> GELU -> Conv1x1(256,256)` predicts an update.
5. `fused = current + gamma * update * current_valid`, with per-channel gamma
   initialized to 0.001, matching A's residual-scale initialization.

The mask does not add a 513th feature channel. When no History is valid, the
MLP may still learn a Current-dependent update through its Current inputs and
biases; masking History is therefore different from bypassing the entire fusion.
This is fixed-lag pointwise fusion: it does not consume the lag as an embedding
and does not search A's local 3x3 neighborhood. Exactly one History frame with
a fixed configured offset is required (B uses 8, i.e. 0.8 seconds at 10 Hz).
Multiple History frames and temporal offset sampling are rejected explicitly.

Train from scratch with the existing two-GPU, 72-hour launcher:

```bash
MFMOS_TRAIN_GRES=gpu:a100_40gb:2 bash submit_train_mfmos_residuals_2gpu.sh src/configs/mos_semanticKitti_temporal_e2e_no_ca_mfmos_motion.yaml
```

Changing `MFMOS_TRAIN_GRES` to `gpu:a100_80gb:2` selects two 80-GB cards. The wrapper
always starts two training processes. No new job is submitted by implementation.

For run B on a single A100 80 GB, the separate
`mos_semanticKitti_temporal_e2e_no_ca_mfmos_motion_1gpu.yaml` keeps batch 8 and
two workers, with accumulation 2 to retain effective global batch 16. All model,
data, loss and tracking settings match B; its run name has a `1gpu` suffix.
Use the existing one-process launcher and override its older two-day default
explicitly to three days when submitting from the repository directory:

```bash
sbatch --partition=p2 --nodelist=iwlhpc02.intern.th-ab.de \
  --gres=gpu:a100_80gb:1 --time=3-00:00:00 --job-name=mos-no-ca-1gpu \
  --output=../logs/slurm/%x-%j.out --error=../logs/slurm/%x-%j.err \
  train_mos_p2_1gpu.slurm src/configs/mos_semanticKitti_temporal_e2e_no_ca_mfmos_motion_1gpu.yaml
```

B uses raw Current/History input and needs no residual-cache mount. The one-GPU
launcher starts exactly one process and binds the existing dataset. Accumulation
retains the effective batch count without making one-GPU and DDP optimization
numerically identical. The original two-GPU config and launcher remain available.

The model builder reconstructs both fusion types from saved configs. Resume
accepts an omitted versus explicit `cross_attention` default, but rejects
switching between attention and concat-MLP weights. Binary MOS evaluation,
point/KNN evaluation, masking History and bypassing fusion also support B.
Benchmark metadata records `temporal_fusion`; for B the old
`temporal_attention_gamma` field is null and the actual scale appears under
`temporal_fusion.gamma`. Normal attention checkpoints keep their existing fields.

Tracking retains real-backward branch gradients and the four paired training
probes. The historical metric name `bypass_temporal` now bypasses either fusion.
`train_usage_fusion_update_relative_l2` is common to both. Attention-only fields
such as null/history mass and `attention_update_relative_l2` are omitted for B,
not filled with artificial zeros. Gamma magnitude is logged for both variants.
Total and fusion parameter counts appear in epoch CSVs and run metadata; existing
training timing, benchmark inference time and peak memory measure compute cost.

A versus B compares local attention against pointwise learned fusion. These
have different matching capabilities and parameter counts; they are not a
parameter-matched isolation of the attention weighting alone. Shared random
seeds do not imply identical initial Decoder weights across different module
construction paths. The comparison uses independent scratch training.

Run-B verification: the full isolated regression ran 204 tests, with 197 passing
and seven hardware-dependent checks skipped (including CUDA/AMP). Log:
`/tmp/mos-concat-fusion-full-regression.log`; source/config SHA-256 manifest:
`/tmp/mos-concat-fusion-verification/verified-source-sha256.json`. The isolated tree
retains historical fixtures from the previous verification tree; no production
fixtures were replaced. The tests include full-resolution CPU inference, valid
and masked History gradients, pointwise behavior, monitoring invariance,
two-process Gloo accumulation, two-worker dataset training, checkpoint resume,
and pixel/point-KNN benchmark reload with all three temporal interventions.
The pre-change temporal class was also compared directly for legacy and MF-MOS
backbones, with and without the movable/gate branch: default CA initialization,
parameter keys, RNG state and evaluation outputs stayed bitwise identical.
No Slurm diagnostic step or training job was launched for this change.

## Current/History usage during training

The Current/History MF-MOS-backbone configuration enables:

```yaml
mos_train_params:
  temporal_usage_tracking:
    enabled: true
    every_n_batches: 100
```

Other configurations default to disabled; the residual-only models do not
support this Current/History diagnostic. The first microbatch and every 100th
microbatch thereafter are sampled on each rank, in each epoch. Counts are summed
across ranks (so two ranks contribute two observations per selected step).
Changing the period or disabling monitoring does not change optimization settings.

Each sampled **actual training backward** supplies pre-clipping, AMP-unscaled,
accumulation-corrected RMS gradients and mean absolute gradient-times-activation
for the current bottleneck, history bottleneck and four current decoder skips.
With optional auxiliary supervision, gradients reflect the combined optimizer
objective; the paired loss/IoU probes always measure MOS only. The reference
comparison has no auxiliary task.

Four additional no-grad feature forwards stay in `model.train()`, including
decoder dropout and BatchNorm. They reuse the actual encoder features rather
than rerunning the shared encoder:

| Probe | Feature intervention |
| --- | --- |
| `full` | Both feature paths retained; paired reference |
| `mask_history` | Zero history features and disable their attention validity; current intact |
| `mask_current` | Zero current bottleneck and ALL current decoder skips; history intact |
| `bypass_temporal` | Decode current bottleneck/skips directly without the attention update |

All use the same current MOS targets and target mask; spatial occupancy and
time offsets are retained except for the deliberately disabled history keys.
Masking history can still leave a learned null-token update, which is why the
separate attention-bypass probe is useful. Current masking retains the query
position, occupancy and layer biases; it is a feature intervention, not an
independently trained history-only model. Shared encoder BatchNorm can mix
statistics between frames, so none of these establishes strict raw-input
independence. Rerunning the encoder with zero inputs would itself change the
other path's features through BatchNorm and confound attention use.

Before each paired forward, RNG and all model buffers are reset to the same
post-backward state. Finally CPU/CUDA/Python/NumPy RNG and buffers are restored;
parameters, gradients and optimizer state are untouched. Restoration happens
after the real backward to preserve saved-tensor version checks. Four extra
attention/decoder forwards per sampled microbatch add measurable compute, but
no second encoder pass or extra optimization. Sampled probe time is logged.
Global batch 16 on two GPUs and the three-day Slurm limit remain unchanged.

Metrics appear per epoch in `csv/epochs.csv` as `train_usage_*`, and TensorBoard
as `train/usage_*` (also under the flat CSV-style names). Useful examples:

- `probe_mask_history_loss_delta`: masked MOS loss minus paired full loss.
- `probe_mask_history_moving_iou_drop`: full minus masked **pixel** Moving-IoU.
- Corresponding `mask_current` and `bypass_temporal` metrics.
- `history_bottleneck_grad_rms`, `current_bottleneck_grad_rms`,
  `current_skip0_grad_rms` through `current_skip3_grad_rms`.
- `attention_null_mass`, `attention_history_mass`,
  `attention_update_relative_l2`, `gamma_mean_abs`.
- `probe_batches`, `probe_samples`, `probe_valid_pixels`,
  `probe_moving_target_pixels`, `history_available_ratio`,
  `probe_nonfinite_batches`, `probe_seconds_per_rank`.

Positive loss delta or IoU drop means removing that feature path hurts on the
sampled training batches. IoUs are fractions (0.01 means one percentage point).
These sampled train-mode IoUs are distinct from full training/validation IoU
and point-space evaluation. No fixed percentage of prediction importance can
be inferred from attention mass or gradient ratios alone. Nonfinite probe
batches are excluded as a complete paired group and counted explicitly.

Training-usage verification: 194 tests in the isolated
`/tmp/mos-training-usage-verification/LiDARSensorForecaster` tree; 188 passed,
six hardware-dependent checks skipped, including the new CUDA/AMP trajectory
check. Log: `/tmp/mos-training-usage-full-regression.log`. The new CPU and
two-process Gloo tests establish bitwise-equal parameters, BatchNorm buffers,
optimizer and RNG states with monitoring enabled/disabled, including accumulation
and a short final group. Tests also check the zero-gamma control, nonzero history
effect, missing history, current skip masking, paired failure recovery, sampling,
ignored pixels, absent moving targets and real trainer CSV/checkpoint output.
Historical test fixtures were retained from the prior isolated verification
tree, without modifying production configurations. The tested source/config
copies were compared byte-for-byte with the workspace. No full training was
launched for this change.

## Reference and data protocol

MF-MOS repository: https://github.com/SCNU-RISLAB/MF-MOS

Pinned commit: `0c702445a39b978efc107cf7d0a2a33246f857ba`.
The raw current-anchored residual maps reproduce the author's Python preprocessing:

1. Transform past LiDAR points with `inv(T_current) @ T_past`, using `calib.txt`.
2. Spherical projection, 64x2048, FoV +3/-25 degrees. Strict 2<range<50m filtering
   happens before selecting the nearest point in each projected pixel.
3. `abs(current_range - aligned_past_range) / current_range`; no clipping.
4. Missing/invalid pairs are zero. A valid zero difference remains valid.

Train stride probabilities are 0.5/0.25/0.25. The groups are:

```
1: 1,2,3,4,5,6,7,8
2: 1,3,5,7,9,11,13,15
3: 1,4,7,10,13,16,19,22
```

These follow the author parser and multiprocessing generator (`1+stride*i`),
not the differing serial generator offset loop. Validation/test uses stride 3.
Training uses the exact upstream manifest (8,379 targets in 00-07,09,10),
stored with its license in `third_party/mfmos/`. Past scans retain original indices.
Per-sample stride draws depend on seed, epoch, sequence and frame; they do not
depend on model initialization, DataLoader workers or distributed rank.

The two models share the same eight maps. Attention uses signed differences of
residual comparison lags, `-(k_context-k_query)/scan_rate`, as its positional
coordinate. These are not distances between different scan anchors.

Current occupancy and residual-pair masks are separate from MOS target validity.
Labels remain full-range current-scan labels. The attention Query update uses
the union of available residual support so a missing short-lag pair does not
discard valid longer-lag evidence. All-empty context is handled by a null token.

## First step after implementation: prepare once

Do not start training before the caches are ready. Both configurations use the
same versioned `residual_images_mfmos_v1_<offset>/` cache below
`/tmp/mfmos_residuals_s210891/<sequence>/` on **iwlhpc02 (p2)**. Each NPZ contains
float32 `residual[H,W]` and bool `valid[H,W]`. Cache manifests fingerprint geometry
and the pose/calibration files. Writes are atomic; resuming validates existing
files and only computes missing ones. Never run competing preparation jobs on
the same cache directories.

Local size/target inspection, without creating caches:

```bash
python tools/generate_mfmos_residuals.py \
  --cfg_path src/configs/mos_semanticKitti_mfmos_residual_stack.yaml \
  --dataset-root /home/koehlbrandt/hpc/SemanticKitti/dataset/sequences --dry-run
```

Local preparation uses the same command without `--dry-run`, optionally with
`--workers 4`. A small preparation smoke test can use `--seq-id 08 --splits val
--max-frames 24`; this creates an intentionally incomplete cache, insufficient
for full training. All 16 offsets cost approximately 10 MiB per target frame
including bool masks, before NPZ headers; validation needs eight offsets.

Prepare on p2/iwlhpc02, CPU only (no GPUs requested):

```bash
bash submit_prepare_mfmos_residuals_p2.sh
```

Alternatively, use one A100 for batched transformation, range projection and
normalized residual calculation. The same cache is compatible with both backends
and both training configurations:

```bash
# Optional read-only reference check and compute benchmark on all sequences:
RESIDUAL_DEVICE=cuda RESIDUAL_TIME=00:10:00 bash submit_prepare_mfmos_residuals_p2.sh \
  src/configs/mos_semanticKitti_mfmos_residual_stack.yaml --verify-only

# Full train+validation cache preparation on one 40-GB A100:
RESIDUAL_DEVICE=cuda bash submit_prepare_mfmos_residuals_p2.sh
```

CUDA uses one process, batches the available offsets, and enables Apptainer
`--nv`. Float64 pose transforms are followed by float32 coordinates; spherical
projection selects nearest depth with `scatter_reduce_(amin)`. Points close to
pixel/range boundaries use NumPy to keep assignments consistent across devices.
Both backends reuse up to 64 recently read scans per worker. File reads and NPZ
writes remain on CPU. CUDA availability is required; there is no silent CPU fallback.

Before writing a sequence, CUDA checks up to three complete-history targets
(early/middle/late) against NumPy. Validity masks must match exactly; residual
values must satisfy `atol=2e-6, rtol=1e-5`. A failed check aborts preparation.
This checks representative frames, not every generated cache entry. `--verify-only`
performs these checks and reports compute timings, GPU name and peak tensor
allocation without writing residuals or cache manifests. Compute timing includes
device transfers and boundary corrections, and excludes file reads/cache writes;
it does not predict total preparation time or speedup versus parallel CPU workers.
`RESIDUAL_GRES=gpu:a100_80gb:1` selects an 80-GB card instead of the default
`gpu:a100_40gb:1`. The default requests one GPU; 40 GB is ample for preprocessing.

Validated on p2 with an NVIDIA A100-PCIE-40GB, job 8385: 33 actual targets across
all 11 train/validation sequences, all required offsets per probe, identical
validity masks, maximum absolute residual difference 1.91e-6. Aggregate compute
time was 10.31 times faster than the single-process NumPy reference; peak live
PyTorch tensor allocation was 456.64 MiB (excludes CUDA context/allocator reserve).
The check wrote no residual files. Logs:
`../logs/slurm/mfmos-residual-prepare-p2-8385.out` and `.err`.

The script uses the existing Apptainer SIF, a read-only dataset bind and an
explicit writable node-local cache bind. It does
not build/pull an image, submit training or delete existing caches. Set `IMAGE`
if the existing SIF lives elsewhere; `RESIDUAL_WORKERS` defaults to 4. These jobs
default to preparing all train and validation targets. Test preparation is
explicit: pass `--splits test`, with poses and calibration available.

## Training after preparation

```bash
bash submit_train_mfmos_residuals_2gpu.sh src/configs/mos_semanticKitti_mfmos_residual_stack.yaml
bash submit_train_mfmos_residuals_2gpu.sh src/configs/mos_semanticKitti_mfmos_residual_attention.yaml
```

Each training job requests two A100 40-GB cards by default. Both jobs can use
all four 40-GB cards concurrently when available. To select two 80-GB cards,
set `MFMOS_TRAIN_GRES=gpu:a100_80gb:2` when invoking the submission wrapper.
The shared training script requests a three-day wall-time limit (`3-00:00:00`).

Preparation and training are pinned to p2/iwlhpc02 so they see the same `/tmp`
cache (Slurm name `iwlhpc02.intern.th-ab.de`). `MFMOS_NODE` selects another p2
node for both jobs; prepare there first.
`MFMOS_CACHE_ROOT` overrides the cache root and is passed into the container.
`PREP_JOB_ID=<id>` adds an `afterok` dependency. The training job explicitly mounts
the cache read-only and fails if it is missing. Node-local `/tmp` can be cleaned;
regenerate the cache if it is removed. The loader checks all required files before training.
For a training smoke job append `--epochs 1 --max_batches 2`. A synthetic
`--dry-run` checks model forward/backward at configured resolution without data.
The training entry also accepts `--dataset-root` for local datasets.

Common protocol: SGD, CE+Lovasz, 100 epochs, baseline loss weights, seed 42,
checkpoint selection by mean IoU, moving-IoU also saved/reported. No pretraining.
The original legacy residual configs start conservatively at batch 2/GPU with
accumulation 4. The current MF-MOS-backbone comparison configs use batch 8/GPU,
accumulation 1 and two workers, also giving global batch 16 on two GPUs. Within
each comparison, matching microbatches keeps the CE/Lovasz aggregation protocol
identical. The shared
per-residual encoder naturally sees a different internal image batch from the
joint-stack encoder; their BatchNorm inputs differ with the architecture.
GPU memory still needs measurement on the actual node before long jobs.

Geometric augmentation is disabled for both: cached residuals must remain aligned
with current labels. Only stride augmentation is enabled. This intentionally
does not reproduce the full author training script, which augments scans/labels
while loading residuals unchanged. The experiment adopts MF-MOS residual
generation, offset distribution and target selection in this repository's
backbone and optimization protocol; it is not a complete MF-MOS reproduction.

## Evaluation

Use the existing benchmark entry; it now reads the exact same residual input
function as the dataset:

```bash
python tools/evaluate_mos_benchmark.py --checkpoint /path/to/checkpoint.pt \
  --dataset-root /hpc/SemanticKitti/dataset/sequences --sequences 08 \
  --mode both --device cuda --output-dir /hpc/logs/mos/evaluation_run
```

For attention, `--residual-ablation mask_context` removes only the seven context
inputs, without changing MOS evaluation coverage. `bypass_attention` skips the
entire attention update; it answers a different question. Legacy temporal
ablation flags are rejected for residual models. Optional attention diagnostics
include per-offset context weight mass and null-token mass; weights alone do not
measure causal importance.

Comparing the two configured models changes both joint-vs-separate encoding and
attention. It does not isolate the effect of the attention block alone.

## Checks

`tests/test_mfmos_residual.py` checks upstream projection/residual parity,
manifest identity, stride sampling, masks, cache resume/corruption, both model
backward paths, context intervention, training/resume, benchmark input parity
and multiprocess preparation using temporary synthetic data.

No full dataset preparation or cluster training is triggered by implementation
or these tests.

`tests/test_mfmos_residual_cuda.py` additionally checks the tensor projection on
large synthetic scans, pixel/range boundaries, empty scans, masked missing
history, cache equivalence, read-only verification and rejection of incorrect
validity masks. Its hardware test runs only when CUDA is available.

Implementation validation: 167 tests in an isolated `/tmp` verification tree,
163 passed and four hardware-dependent GPU tests skipped. Missing historical
configuration fixtures were supplied only in that tree; the residual auxiliary
fixture was restored from the existing test reference baseline and default weight.
This includes two-rank CPU training/accumulation and uneven validation for both
new models. Both also passed a CPU inference check at 64x2048. Actual CUDA
training and GPU memory sizing remain to be checked on a compute node.
The real-data preparation dry run found 8,379 train and 4,071 validation targets,
166,632 residual/validity files and approximately 101.7 GiB before NPZ headers.
Details: `/tmp/mfmos-residual-implementation-validation.json` and
`/tmp/mfmos-full-regression-final.log`.
