# regulome-lite

[![ci](https://github.com/sahil-37/regulome-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/sahil-37/regulome-lite/actions/workflows/ci.yml)

Predicting chromatin state from DNA sequence, built as infrastructure first: a pinned ENCODE data
pipeline, a reproducible dataset, then distributed training and biological evaluation.

**Status:** stages 1–6 done.
- **Stages 1–2:** a pinned ENCODE dataset, and a whole-genome model that beats a k-mer baseline on all 8 tracks.
- **Stage 3:** resumable checkpoints, a cost profile, and DDP/FSDP measured on 1–8 GPUs.
- **Stage 4:** model fixes, a variant-uncertainty study against a measured MPRA, and DNA + ATAC transfer to two new cell types.
- **Stage 5:** the recipe and the data checked against Borzoi's configs and ENCODE's QC, then one long training run.
- **Stage 6:** model bundles for inference (locus tracks, VCF scoring with tiers validated on chr9), a retraining loop with pre-flight and promotion checks, and a local web workbench (`regulome ui`) over all three.

Motif discovery, the language-model comparison and the agent come next (see Roadmap).

## Stage 1: data

### What's in the dataset

Eight K562 (human erythroleukemia) tracks from ENCODE, GRCh38:

| Track | Assay | What it marks |
|---|---|---|
| `atac`, `dnase` | ATAC-seq, DNase-seq | open chromatin |
| `ctcf` | TF ChIP-seq | CTCF binding: insulators, loop anchors |
| `gata1`, `tal1` | TF ChIP-seq | erythroid master regulators |
| `polr2a` | TF ChIP-seq | RNA polymerase II: active transcription |
| `h3k27ac` | Histone ChIP-seq | active enhancers and promoters |
| `h3k4me3` | Histone ChIP-seq | active promoters |

The exact files are pinned in [manifests/k562.tsv](manifests/k562.tsv): accession, MD5,
size, and the experiment, replicate set and analysis each file came from.

### How files are chosen

[configs/k562.yaml](configs/k562.yaml) names tracks by assay and target. `regulome manifest`
resolves them against the ENCODE REST API with fixed rules ([src/regulome/encode.py](src/regulome/encode.py)):

1. **Experiment:** released, unperturbed K562. Prefer the fewest ERROR audits, then the fewest
   NOT_COMPLIANT, then the most biological replicates, then the newest.
2. **Signal:** the bigWig of the configured type from the experiment's *default analysis*.
   ENCODE keeps superseded reprocessings alongside current ones, and this rule excludes them.
   Take the file pooling the most replicates.
3. **Peaks:** the narrowPeak file ENCODE flags as default for that analysis.

The manifest step warns when the best signal file doesn't pool all replicates. That warning
caught the 2025 K562 DNase sets, which have up to 30 replicates and no pooled track. DNase is
therefore pinned to ENCSR000EKS, which ENCODE uses in its cCRE Encyclopedia.

### Layout on disk

Each chromosome is stored as memory-mappable numpy arrays ([src/regulome/dataset.py](src/regulome/dataset.py)):

```
seq/<chrom>.npy       uint8, one code per base (A C G T N)
targets/<chrom>.npy   float16 [bins, tracks], mean signal per 32 bp bin
mask/<chrom>.npy      bool, bins overlapping the ENCODE blacklist
peaks/<track>.bed.gz  each experiment's peak calls, for evaluation
meta.json             tracks, bin size, chromosome lengths, train/valid/test split, manifest hash
```

The genome is the UCSC hg38 *analysis set*. It has the same coordinates as ENCODE GRCh38, with
falsely duplicated regions masked. Chromosomes 8 and 9 are held out for validation and test.

### Two ways to build it

| Where | Command | What moves |
|---|---|---|
| Laptop, dev slice (chr21 + chr22) | `regulome slice configs/k562.yaml` | Only the needed byte ranges of each bigWig (HTTP range requests); ~250 MB on disk incl. genome, ~6 min |
| Modal, whole genome | `modal run modal_app/data.py::main --config k562` | ENCODE → Modal Volume directly, in parallel containers; nothing large touches the laptop |

Both paths run the same `build_chrom` function, and every download is MD5-checked and skipped
when already present. On chr21 + chr22 the two paths produce **bit-identical** arrays
(sequence, all 8 tracks, blacklist mask), even though one reads whole files from a cloud volume
and the other reads byte ranges over HTTP.

### Checks

On the chr21 + chr22 slice (2.3 M bins of 32 bp, blacklist and N regions removed):

| Track | Peak enrichment (in-peak / out-of-peak mean) | Share of signal in peaks |
|---|--:|--:|
| ctcf | 28.5× | 16% |
| h3k4me3 | 27.6× | 31% |
| dnase | 24.4× | 23% |
| tal1 | 16.1× | 5% |
| polr2a | 12.4× | 11% |
| gata1 | 11.9× | 2% |
| h3k27ac | 10.7× | 22% |
| atac | 6.5× | 26% |

Correlations between tracks (log1p, 128 bp) follow the biology: H3K27ac–H3K4me3 0.63 (both
mark active promoters), ATAC–DNase 0.58 (two assays for open chromatin), H3K27ac–Pol II 0.46.

`regulome qc data/k562_dev` reports per track: coverage, dynamic range, and **peak enrichment**
(mean signal inside the experiment's own peaks vs outside). It also reports correlations between
tracks at 128 bp.

## Stage 2: model

### Architecture

[src/regulome/model.py](src/regulome/model.py) is a small Basenji/Borzoi-style network:

```
DNA codes [B, L]  -> one-hot [B, 4, L]
  stem conv (k=15) + pool 2
  4 residual conv stages, each + pool 2          -> one vector per 32 bp bin
  transformer encoder over all bins               (long-range: enhancer <-> promoter)
  crop edge bins, MLP head, softplus              -> [B, bins, 8 tracks]
```

- **Targets:** each track is divided by its mean over the training chromosomes, so all tracks
  are on one scale. DNase is read-depth normalized and about 10x smaller than the fold-change
  tracks.
- **Loss:** Poisson, as in Basenji. Targets are soft-clipped above 32x the mean.
- **Blacklisted bins:** excluded from both loss and metrics.
- **Augmentation:** training windows get a random 0-3 bp shift and, half the time, the reverse
  complement.

| Config | Input | Predicted | Params | Where |
|---|---|---|---|---|
| [dev](configs/train/dev.yaml) | 16 kb | central 12 kb | 1.2 M | laptop (Apple MPS), chr21 -> chr22 |
| [k562](configs/train/k562.yaml) | 131 kb | central 115 kb | 4.0 M | one Modal GPU, bf16, 21 chromosomes -> chr8 |

### A baseline to beat

`regulome baseline` fits ridge regression from 4-mer counts in the 1 kb around each bin.
4-mer counts capture GC content, CpG and very short motifs, and nothing longer-range. The
baseline is scored on the same windows, bins and metric (Pearson r of log1p signal).
Without it, a correlation of 0.4 is impossible to interpret.

### Laptop run (chr21 -> chr22)

3,000 steps, 18 min on an Apple M-series GPU. Best checkpoint at step 1,000, on 400
validation windows (154 k bins):

| Track | 4-mer ridge | Network | |
|---|--:|--:|--:|
| atac | 0.46 | 0.55 | +0.09 |
| dnase | 0.48 | 0.60 | +0.12 |
| ctcf | 0.15 | 0.28 | +0.13 |
| gata1 | 0.13 | 0.29 | +0.16 |
| tal1 | 0.10 | 0.27 | +0.17 |
| polr2a | 0.23 | 0.35 | +0.12 |
| h3k27ac | 0.21 | 0.34 | +0.13 |
| h3k4me3 | 0.32 | 0.41 | +0.09 |
| **mean** | **0.26** | **0.39** | |

The network beats the baseline on every track. The biggest gains are on the TF tracks (CTCF,
GATA1, TAL1), where the signal depends on specific motifs rather than GC content. This run
only checks that the loop works: one 46 Mb chromosome is about 4,500 windows, and validation
peaks early and then drifts. The whole-genome run is the real model.

### Whole-genome run (21 chromosomes -> chr8)

[configs/train/k562.yaml](configs/train/k562.yaml) on one NVIDIA A10 via
[modal_app/train.py](modal_app/train.py), bf16 autocast:
- 10,000 steps of 8 windows (80 k windows, about 2 passes over 39 k training windows).
- 25.9 min of training at 51.5 windows/s.
- About $0.75 of GPU, CPU and memory time at Modal list prices.

The dataset is copied from the Volume to local disk before training, so random reads don't go
over the network. Scored on 300 evenly spaced chr8 windows (1.07 M bins); best checkpoint at
step 9,000:

| Track | 4-mer ridge | Network | |
|---|--:|--:|--:|
| atac | 0.52 | 0.69 | +0.17 |
| dnase | 0.52 | 0.74 | +0.22 |
| ctcf | 0.16 | 0.40 | +0.24 |
| gata1 | 0.16 | 0.33 | +0.17 |
| tal1 | 0.11 | 0.30 | +0.19 |
| polr2a | 0.22 | 0.46 | +0.24 |
| h3k27ac | 0.24 | 0.42 | +0.18 |
| h3k4me3 | 0.28 | 0.43 | +0.15 |
| **mean** | **0.28** | **0.47** | |

Validation r was still rising at the last step (0.41 at step 1,000, 0.47 at 9,000), so this
model is limited by compute, not data. It is much smaller and shorter-trained than published
Basenji/Borzoi models, and the numbers should not be read as competitive with them. They show
that the pipeline trains a model that learns sequence features well beyond k-mer composition.
How long to train, and on how many GPUs, is the subject of stage 3.

`chr9` is untouched: it is scored once, at the end of stage 4.

## Stage 3: cost and scaling

### Checkpoints that survive interruption

Every `ckpt_every` steps, training writes `state.pt`, which holds:
- the weights and the AdamW optimizer state,
- the step count and best score so far,
- the random number generator states.

It writes to a temporary file and then renames it, so a run killed mid-save can't corrupt the
checkpoint. On Modal, the Volume is committed after each checkpoint and the function has
`retries=3`. If a container is preempted or crashes, the retry resumes from the last checkpoint
and loses at most `ckpt_every` steps.

The data order is a seeded, resumable stream (`ResumableSampler`). A resumed run therefore sees
exactly the batches the uninterrupted run would have. A test kills a run at step 6 and resumes
it: the step-12 weights are **bit-identical** to an uninterrupted run. Resuming into a
different model or data config is refused.

### Where the GPU time goes

`modal run modal_app/train.py::bench` times 30 real training steps per setting (131 kb windows,
the k562 model). It then profiles a few steps with `torch.profiler` and writes a trace viewable
at ui.perfetto.dev. Results on an NVIDIA A10 at $1.62/h (GPU + 8 cores + 32 GiB),
[results/bench_a10.json](results/bench_a10.json):

| Setting | Windows/s | GPU memory | $ per 1k windows |
|---|--:|--:|--:|
| fp32 | 11.2 | 7.5 GB | 0.040 |
| fp32 matmuls on tensor cores (TF32) | 12.3 | 7.5 GB | 0.037 |
| bf16 autocast (the first whole-genome run) | 55.6 | 4.4 GB | 0.0081 |
| bf16 + `torch.compile` | **65.6** | **2.5 GB** | **0.0069** |
| + fused AdamW, batch 16 | 65.7 | 4.9 GB | 0.0069 |
| + fused AdamW, batch 32 | 66.2 | 9.7 GB | 0.0068 |

What the numbers and the [profile](results/profile_a10.txt) say:

- **bf16 is 5x fp32,** not the usual 2x. Attention over 4,096 bins is the largest cost. In
  bf16, PyTorch runs it with FlashAttention kernels (28% of GPU time in the profile).
  FlashAttention only accepts 16-bit inputs. TF32, which speeds up fp32 matmuls and
  convolutions, gained only 10%. That points to attention, not convolution, as the fp32
  bottleneck (inferred: fp32 was not profiled separately).
- **`torch.compile` adds 18%** and halves memory. It fuses chains of small elementwise
  operations (BatchNorm, GELU, residual adds, casts) into generated GPU kernels, so
  intermediates aren't written to and read back from memory.
- **Bigger batches don't help.** At batch 8 the GPU is already saturated (step time scales
  linearly with batch).
- **The GPU never waits for data.** Data wait was 0% in every setting, so the container's CPU
  and memory were oversized. They were 39% of the hourly price. The defaults are now 4 cores
  and 16 GiB ($1.31/h on an A10).

Together these should make the same 10,000-step run cost about **$0.50 instead of $0.75**
(estimated from the benchmark; the next full run will measure it).
The profile also shows where the next gain is: attention runs at 32 bp resolution over
4,096 positions. Pooling to 128 bp before the transformer, as Enformer does, would make
attention about 16x cheaper. That is an architecture change, though, so it has to be checked
for accuracy, not just speed.

### Multi-GPU training

`torchrun --nproc_per_node N -m regulome.cli train <config>` runs one process per GPU
([src/regulome/dist.py](src/regulome/dist.py)), with `train.strategy` set to:

- **`ddp`:** each GPU holds the whole model and trains on its own slice of each global batch.
  Gradients are averaged across GPUs during the backward pass.
- **`fsdp`** (FSDP2, `fully_shard` per conv stage and transformer layer): weights, gradients and
  optimizer state are split across GPUs and gathered layer by layer. This is for models too big
  for one GPU; at 4 M parameters it can only add communication, and the sweep measures how much.

On Modal, `modal run modal_app/train.py --gpus 4 --gpu-type H100` sizes the container (CPU and
memory scale with the GPU count) and launches torchrun inside it.

Correctness details, each covered by a test that runs real `torchrun` with 2 processes:

- **Data order:** each global batch from the seeded stream is cut into one slice per GPU.
  N GPUs at batch b see exactly the windows 1 GPU at batch N·b would.
- **Evaluation:** each GPU scores its share of the validation windows and the Pearson sums are
  added across GPUs. Shares are padded to equal length (with masked-out windows) because FSDP's
  forward pass needs every GPU to take part.
- **BatchNorm statistics:** each GPU updates its running statistics from its own batches, so
  they are averaged before every evaluation and checkpoint. Without this, the GPUs evaluate
  slightly different models and the checkpoint keeps only GPU 0's statistics. The test found
  this as a validation score that didn't reproduce from the checkpoint.
- **Checkpoints:** saved unsharded, so they load into a plain single-GPU model. Checkpoints
  record samples seen rather than steps, so a run can resume on a different number of GPUs
  (tested: 2 processes -> 1).

The sweep: short real training runs (300–600 steps, the phase-1 model, compiled, bf16), with the
steady-state median of the logged throughput ([results/scaling.json](results/scaling.json)).
Generated by `python -m regulome.report results`:

<!-- scaling -->
| model | GPUs (DDP) | windows/s | scaling efficiency | $/h | $ per 1k windows |
|---|--:|--:|--:|--:|--:|
| 131 kb in, batch 8/GPU | 1 x A10 | 114 | - | 1.31 | 0.0032 |
| 131 kb, full attention (stage 3) | 1 x A10 | 66 | - | 1.31 | 0.0055 |
| 131 kb, full attention (stage 3) | 2 x A10 | 127 | 97% | 2.61 | 0.0057 |
| 131 kb in, batch 8/GPU | 1 x H100 | 536 | - | 4.61 | 0.0024 |
| 131 kb in, batch 8/GPU | 8 x H100 | 4,230 | 99% | 36.86 | 0.0024 |
| 16 kb in, batch 32/GPU | 1 x A10 | 925 | - | 1.31 | 0.0004 |
| 16 kb in, batch 32/GPU | 1 x H100 | 2,284 / 3,714 | - | 4.61 | 0.0004 |
| 16 kb in, batch 32/GPU | 2 x H100 | 5,435 | 73% | 9.22 | 0.0005 |
| 16 kb in, batch 32/GPU | 4 x H100 | 9,846 | 66% | 18.43 | 0.0005 |
| 16 kb in, batch 32/GPU | 8 x H100 | 17,222 | 58% | 36.86 | 0.0006 |

What it shows:
- **The 131 kb model is compute-bound, and it scales cleanly.** On 8 H100s DDP keeps 99% efficiency.
  One H100 does 4.7x the work of an A10 at 3.5x the price, so it is also 25% cheaper per window.
- **The attention change from phase 1 sped training up 1.7x on its own.** Pooled attention (128 bp
  tokens) took the A10 from 66 to 114 windows/s on the 131 kb model, before any hardware change.
- **The 16 kb model doesn't need an H100.** Its step is 9–14 ms on an H100, so the time goes to
  per-step overhead (Python, kernel launches, the host) rather than the GPU.
  - Two identical runs on one H100 gave 2,284 and 3,714 windows/s.
  - The multi-GPU efficiency is therefore only known to within a wide range: 58–119% depending on
    which baseline you take. It is not a measurement of DDP.
  - The A10 is as cheap per window ($0.0004 per 1k), so long runs of this model stay on one A10.
  - 8 H100s buy about 19x the speed for 1.5x the price per window, which is worth it only when time matters.
- The sweep cost $2.30 in training time (the runs' own logs); with container start-up, about $4–5 in all.

## Stage 4: a better model, then a test of ensemble uncertainty on measured variant effects

### Fixing what the first model got wrong

The first model put signal in the right places but predicted peaks at about a tenth of their real
height (`peak height` = mean predicted / mean measured over each track's top 1% of bins). Part of that
was the loss: targets are soft-clipped at 32x the track mean, which touches only 0.1–0.2% of bins, but
exactly the peaks. Each change below is one run against the same baseline, on a cheaper
16,384 bp-in / 12,288 bp-out setup (`configs/train/mini.yaml`); chr8 is validation.

| run (16 kb in, 1 x A10, 10k steps x 32) | chr8 r | r without seg. dups | peak height | windows/s | train min | cost |
|---|--:|--:|--:|--:|--:|--:|
| baseline: per-bin Poisson, clip 32 | 0.469 | 0.477 | 0.31 | 692 | 8.6 | $0.20 |
| clip 384 | 0.465 | 0.472 | 0.36 | 704 | 8.4 | $0.19 |
| Poisson-multinomial, no clip | 0.476 | 0.485 | 0.39 | 694 | 8.5 | $0.20 |
| attention over 128 bp tokens | 0.479 | 0.486 | 0.33 | 905 | 6.7 | $0.16 |
| both changes, seed0 | 0.487 | 0.495 | 0.41 | 911 | 6.7 | $0.16 |
| both changes, seed1 | 0.486 | 0.494 | 0.40 | 913 | 6.6 | $0.15 |
| both changes, seed2 | 0.483 | 0.492 | 0.41 | 907 | 6.7 | $0.16 |

- The 16 kb model already matches the 131 kb run (0.47) at about a quarter of the cost.
- **Poisson-multinomial loss** (Borzoi-style: a Poisson term on each window's total, a multinomial
  term on its shape, no clipping) brings peaks from 31% to 39% of their height and helps accuracy.
- **Attention over 128 bp tokens** (pool 4 bins before the transformer, upsample after, output still
  at 32 bp) is 31% faster and slightly more accurate.
- Three seeds of both changes land within ±0.002 of each other, so the single-run differences above
  (0.007–0.010) are larger than seed noise, and the combination is better than either change alone.
- `r without seg. dups` drops chr8 bins that sit in a segmental duplication of a training chromosome
  (UCSC `genomicSuperDups`: 1.6% of chr8 bins, 5.5% of chr9; `regulome homology`). Scores go *up* slightly without them,
  so leakage through duplications isn't inflating these numbers.

> **Correction (stage 5): the `peak height` column is biased.** It averages over the bins that *measured*
> highest. Those bins include upward noise, and any prediction that correlates imperfectly with the data
> regresses toward the mean on them. So the metric sits below 1 even for a well-calibrated model, and it
> rises whenever r rises.
>
> Compared between runs of similar r it still tracks scale. For example, the soft clip at 32 really did
> cap predictions. But "a tenth of the real height" overstated the problem. The unbiased check, grouping
> bins by *predicted* value, is in stage 5: the final model is calibrated to within about 10% up to its
> tallest predictions, except GATA1 and H3K27ac, which over-predict by about 24% in their top 0.1%.

### Does seed disagreement help prioritize non-coding variants?

Deep ensembles and their distillation are already established for genomic models (DEGU: Zhou, Rizzo,
Christensen, Tang & Koo, *npj AI* 2026). The narrower, applied question here: **does the disagreement
of an ensemble about a variant's effect improve variant prioritization beyond the predicted effect and
standard annotations?**

- **Ground truth:** the Siraj et al. MPRA (bioRxiv 2024.05.05.592437; Zenodo 15297965), which tested
  ~220k fine-mapped GWAS/eQTL variants in five cell lines including K562 and HepG2. An *emVar* is a
  variant with a significant allelic effect. Only variants on the held-out chromosomes are used
  (asserted in code): chr8 to develop the analysis, chr9 scored once at the end. SNVs only, lifted to
  hg38, alleles checked against the genome: 16,434 variants, ~1,100 emVars per cell line.
- **Scores:** for each of the 3 seeds *i*, Δ<sub>i</sub> = Σ log1p(alt) − log1p(ref) over the predicted
  DNase bins within ±128 bp of the variant, averaged over both strands (`regulome.variants`).
  μ = mean Δ<sub>i</sub>; σ = std Δ<sub>i</sub>. The variance is over per-seed effects, so each seed's error on
  the surrounding region cancels in its own Δ. Sanity check: inserting the CTCF motif raises predicted
  CTCF by +23 (all 3 seeds); a shuffle of the same bases gives about 0.
- **Annotations to beat:** mappability (Umap k100), repeat fraction, distance to TSS, K562 DNase/ATAC
  signal and peaks, segmental duplication, and the MPRA table's promoter / DHS / CRE / conservation /
  footprint flags. Logistic models are cross-validated with folds that never split a locus, and every
  CI is a 95% bootstrap over loci (variants within 50 kb are one locus), because fine-mapped variants
  come in LD clusters.
- **HepG2 as a distribution shift:** the same K562-trained ensemble, scored against the HepG2
  measurements of the same variants.

Results on chr9, scored once after the analysis was fixed on chr8 (differences in emVar average
precision, AP):

| chr9, scored once | K562 MPRA (8,207 variants, 587 emVars) | HEPG2 MPRA (8,212 variants, 485 emVars) |
|---|--:|--:|
| predicted effect: 3-seed mean vs 1 seed (AP) | +0.002 [-0.008, +0.012] | -0.005 [-0.016, +0.005] |
| predicted effect added to annotations (AP) | +0.052 [+0.033, +0.071] | +0.039 [+0.021, +0.058] |
| seed disagreement added to effect + annotations (AP) | +0.008 [-0.002, +0.017] | +0.000 [-0.011, +0.012] |
| keep 40% with lowest disagreement vs random (AP) | -0.156 [-0.189, -0.117] | -0.094 [-0.128, -0.050] |
| keep 40% with highest effect/disagreement vs highest effect (AP) | -0.009 [-0.039, +0.016] | -0.021 [-0.045, +0.005] |
| keep 40% most accessible in K562 vs random (AP) | +0.088 [+0.063, +0.111] | +0.062 [+0.041, +0.083] |

![risk-coverage](results/figures/risk_coverage_chr9.png)

*Each line keeps the given share of variants, most confident first, and scores the kept set. The thin
horizontal line is the emVar base rate.*

**Verdict.**
1. The model's predicted effect carries information the annotations don't: +0.05 AP in K562 and
   +0.04 in HepG2, a cell line it was never trained on.
2. Seed disagreement does not add to it (+0.008 and +0.000, CIs include 0), and averaging three seeds
   ranks variants no better than one seed.
3. Used as a confidence filter, raw disagreement is **harmful**: keeping the 40% of variants the seeds
   agree on most drops AP from 0.21 to 0.05, below the base rate. Disagreement grows with the size of
   the predicted effect (Spearman 0.43), so "most certain" mostly means "predicted to do nothing".
   Normalizing by effect size (|μ|/σ, chosen after looking at chr8) only matches ranking by |μ| alone.
   A plain annotation, K562 accessibility, is the best filter.
4. Limits: 3 seeds of one small architecture on one dataset is a low-diversity ensemble; MPRA
   measures a ~200 bp episomal reporter, not chromatin; and "emVar" thresholds are the study's own.

Absolute numbers for reference:

| emVar average precision, chr9 | K562 | HEPG2 |
|---|--:|--:|
| single_seed | 0.204 [0.174, 0.236] | 0.160 [0.130, 0.192] |
| ensemble_mu | 0.206 [0.175, 0.239] | 0.156 [0.125, 0.184] |
| annotations_only | 0.174 [0.147, 0.207] | 0.135 [0.114, 0.163] |
| mu+annotations | 0.226 [0.191, 0.263] | 0.174 [0.144, 0.205] |
| mu+annotations+sd | 0.234 [0.200, 0.272] | 0.174 [0.146, 0.204] |
| (emVar base rate) | 0.072 | 0.059 |

### Cross-cell transfer

A sequence-only model predicts the same profile in every cell type, because every cell has the same DNA.
The cross-cell model also reads the target cell's measured ATAC (log1p, projected and added after the conv
tower) and predicts CTCF, POLR2A, H3K27ac and H3K4me3.
- **Training:** K562 only (training chromosomes, 10k steps on 1 x A10, $0.16).
- **Scoring:** GM12878 and HepG2, which it has never seen, using each cell's own ENCODE ATAC as input and its
  own ChIP as truth. Both datasets were built with the same pipeline as K562.

It counts as transfer only if it beats three baselines:
- **atac_only:** the same architecture with the DNA hidden, so the gain must come from reading sequence.
- **sequence_only:** the K562 model from the ensemble above.
- **copy_k562:** K562's measured track used as the prediction.

<!-- xcell -->
| cell (chr8+chr9) | method | mean r | ctcf | polr2a | h3k27ac | h3k4me3 |
|---|--:|--:|--:|--:|--:|--:|
| k562 | dna+atac | 0.635 | 0.57 | 0.65 | 0.68 | 0.65 |
| k562 | atac_only | 0.534 | 0.47 | 0.53 | 0.60 | 0.54 |
| k562 | sequence_only | 0.456 | 0.43 | 0.51 | 0.43 | 0.45 |
| gm12878 | dna+atac | 0.462 | 0.43 | 0.42 | 0.48 | 0.52 |
| gm12878 | atac_only | 0.396 | 0.32 | 0.41 | 0.49 | 0.37 |
| gm12878 | sequence_only | 0.344 | 0.35 | 0.38 | 0.29 | 0.36 |
| gm12878 | copy_k562 | 0.323 | 0.28 | 0.36 | 0.27 | 0.38 |
| hepg2 | dna+atac | 0.492 | 0.49 | 0.43 | 0.58 | 0.47 |
| hepg2 | atac_only | 0.431 | 0.47 | 0.42 | 0.49 | 0.34 |
| hepg2 | sequence_only | 0.357 | 0.38 | 0.32 | 0.39 | 0.34 |
| hepg2 | copy_k562 | 0.332 | 0.30 | 0.30 | 0.37 | 0.36 |

**What the table shows:**
- **It passes all three baselines in both unseen cells, on mean r:**
  - +0.07 over ATAC-only and +0.12 over sequence-only in GM12878;
  - +0.06 and +0.14 in HepG2.
  - Copying K562 is the weakest baseline, so the cell types really differ on these chromosomes.
- **The DNA helps most for H3K4me3 and CTCF.** In GM12878, H3K4me3 rises from 0.37 to 0.52 and CTCF from
  0.32 to 0.43. These are marks with strong sequence grammar (CpG-rich promoters and the CTCF motif).
  - For H3K27ac and POLR2A the gain over ATAC alone is about zero in GM12878 and small in HepG2.
  - So for those two tracks the model is mostly reshaping the accessibility signal.
- **Accuracy drops from K562 (0.64) to the new cells (0.46–0.49).** Some of that is real shift. Some is data:
  different labs, depths and replicate counts behind each ENCODE experiment. This study can't separate the two.

**Limits:**
- Single seed per model, and no confidence intervals on these r values.
- Scored on 2,000 windows per cell on chr8+chr9 together. chr8 had been used for K562 model choices, but
  nothing here was tuned on GM12878 or HepG2.
- The aux input is the target cell's measured ATAC on the reference genome, so this model can't score
  variants (see above).

## Stage 5: checking the recipe and the data against published models

Before the long training run and the multi-GPU sweep, each choice was checked against a primary source:
- **Calico's own Borzoi training configs:** [params.json](https://github.com/calico/borzoi/blob/main/examples/params.json)
  and the tutorial's [params_micro.json / params_mini.json](https://github.com/calico/borzoi/tree/main/tutorials/latest/train_model).
- **ENCODE's quality numbers** for every experiment we train on, pulled from its API.

The Borzoi and Enformer papers, and ENCODE's standards pages, refused automated access, so none of their
numbers are quoted here.

### Model and training settings

| | this repo (phase 1) | this repo (now) | Borzoi micro (tutorial) | Borzoi (full) |
|---|--:|--:|--:|--:|
| sequence in / predicted out | 16 kb / 12 kb at 32 bp | same | 393 kb / 393 kb at 32 bp | 524 kb / 196 kb at 32 bp |
| conv tower | 96 → 256 ch, 5 stages | same | 128, then 160 → 320 ch, 6 stages | 512, then 608 → 1,536 ch |
| attention | 4 layers, 8 heads, 128 bp tokens | same | 4 layers, 4 heads, 128 bp tokens + U-net | 8 layers, 8 heads + U-net |
| parameters | 3.1 M | same | ~5 M (tutorial README) | not stated in the config |
| loss | Poisson-multinomial, count weight 0.2 | same | same (`poisson_mn`, `total_weight` 0.2) | same |
| optimizer | AdamW, lr 1e-3, batch 32 | same | Adam, lr 2e-4, batch 4 | Adam, lr 6e-5, batch 2 |
| warmup | 500 steps (16k windows) | **2,000 steps (64k windows)** | 10,000 steps (40k windows) | 20,000 steps (40k windows) |
| gradient clipping | norm 1.0 | same | norm 0.2 | norm 0.15 |
| augmentation | reverse complement, shift ±3 bp | same | same | same |
| training length | ~1 epoch | **~10 epochs** | 130–180 epochs | 130–180 epochs |

**What the comparison changed:**
- **The architecture stays.** It is already about the size and shape of Borzoi's small tutorial model.
- **Gradient clipping stays at 1.0.** Our gradient norm has a median of 0.16 and never reached 1.0, so it
  isn't limiting training. Borzoi's tighter values apply to its own loss scale.
- **Learning rate stays at 1e-3.** The square-root batch rule from Borzoi micro gives 5.7e-4; a pilot at
  5e-4 came out the same (table below).
- **Warmup now covers 64k windows,** close to Borzoi's 40k (it was 16k).
- **The real gap is training length.** Phase 1 saw each training window about once. Borzoi trains for
  more than 100 epochs.

### The data: ENCODE's own quality numbers

`regulome encode-qc manifests/*.tsv` ([src/regulome/encode_qc.py](src/regulome/encode_qc.py)) collects each
experiment's audits and its pipeline QC: FRiP, worst-replicate usable reads, library complexity
(NRF, PBC1), strand cross-correlation (RSC), TSS enrichment and SPOT.

<!-- data_qc -->
| cell | track | reps | FRiP | reads (worst rep) | NRF | PBC1 | RSC | TSS enr. | SPOT | ENCODE errors / not compliant |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| k562 | atac | 1,2,3 | 0.40 | 76M | 0.89 | 0.90 | - | 13.6 | - | - |
| k562 | dnase | 1 | - | - | 0.92 | 0.93 | 10.16 | - | 0.32 | - |
| k562 | ctcf | 1,2 | 0.17 | 22M | 0.85 | 0.87 | 1.84 | - | - | - |
| k562 | gata1 | 1,2 | 0.04 | 15M | 0.85 | 0.85 | 1.83 | - | - | - |
| k562 | tal1 | 1,2 | 0.14 | 20M | 0.88 | 0.88 | 1.83 | - | - | - |
| k562 | polr2a | 1,2 | 0.20 | 20M | 0.95 | 0.95 | 1.63 | - | - | - |
| k562 | h3k27ac | 1,2,3 | 0.45 | 4M | 0.78 | 0.74 | 1.28 | - | - | **extremely low read depth** |
| k562 | h3k4me3 | 1,2 | 0.34 | 25M | 0.89 | 0.90 | 1.25 | - | - | - |
| gm12878 | atac | 1,2,3 | 0.48 | 84M | 0.88 | 0.89 | - | 15.5 | - | - |
| gm12878 | dnase | 26 | - | - | - | - | - | - | - | - |
| gm12878 | ctcf | 1,2 | 0.18 | 7M | 0.85 | 0.84 | 2.65 | - | - | control insufficient read depth; insufficient read depth |
| gm12878 | polr2a | 1,2 | 0.37 | 19M | 0.81 | 0.87 | 1.11 | - | - | - |
| gm12878 | h3k27ac | 1,2 | 0.53 | 6M | 0.96 | 0.96 | 1.29 | - | - | control insufficient read depth; insufficient read depth |
| gm12878 | h3k4me3 | 1,2 | 0.16 | 28M | 0.93 | 0.94 | 1.13 | - | - | - |
| hepg2 | atac | 1,2,3 | 0.47 | 94M | 0.81 | 0.82 | - | 14.2 | - | - |
| hepg2 | dnase | 2 | - | - | - | - | - | - | - | - |
| hepg2 | ctcf | 1,2 | 0.33 | 20M | 0.72 | 0.79 | 1.45 | - | - | - |
| hepg2 | polr2a | 1,2 | 0.14 | 13M | 0.95 | 0.96 | 1.20 | - | - | - |
| hepg2 | h3k27ac | 1,2,3 | 0.60 | 5M | 0.87 | 0.88 | 1.30 | - | - | **extremely low read length**; insufficient read depth |
| hepg2 | h3k4me3 | 1,2 | 0.23 | 14M | 0.83 | 0.83 | 1.07 | - | - | - |

**What the table means:**
- **ATAC is the best-measured assay in every cell:** TSS enrichment 13.6–15.5 and FRiP 0.40–0.48. That
  suits the cross-cell model, which reads ATAC as its input.
- **H3K27ac is the weakest track everywhere.** One K562 replicate has 4M usable reads (an ENCODE ERROR
  audit), and GM12878 and HepG2 are flagged for depth too.
  - These are the only H3K27ac ChIP-seq experiments ENCODE has for these cell lines (checked through the
    API), so there is nothing better to swap in.
  - The cross-cell H3K27ac results should be read with that in mind.
- **K562 GATA1 has FRiP 0.04:** only 4% of reads fall in peaks. That is consistent with it being one of
  the hardest tracks for the model.
- **K562 DNase carries a low-SPOT warning (0.32).** ATAC is the better accessibility target in K562.
- **The selection code was right.** Every pick is the least-flagged experiment available. The audits
  don't change the manifests; they set expectations for each track.

### Missing signal in unmappable DNA

ENCODE keeps only reads that map to one place in the genome. Where 36 bp reads can't be placed uniquely,
the bigWig reads 0. That is missing data, not "no binding". Measured on chr21 and chr22 with Umap k36
([src/regulome/mappability.py](src/regulome/mappability.py)):
- 19% of usable bins are mostly unmappable (mean Umap below 0.5).
- In those bins, 42–82% of ChIP values are exactly 0, against 2–30% elsewhere.

`data.mappability` takes those bins out of the loss and the metrics, the same way blacklisted bins are.
Whether that helps is measured in the pilots below.

### Pilots: training length, mask, learning rate

Three 30k-step runs on one A10 each, re-scored on chr8 two ways: on all bins (the protocol so far) and on
mappable bins only ([results/pilot_eval.json](results/pilot_eval.json)):

<!-- pilots -->
| run (1 x A10, batch 32) | chr8 r, all bins | chr8 r, mappable bins | peak height (mappable) | train min | cost |
|---|--:|--:|--:|--:|--:|
| phase-1 config, 10k steps, warmup 500 (ensemble seed 0) | 0.487 | 0.479 | 0.41 | 7 | $0.16 |
| 30k steps, warmup 2,000 | 0.517 | 0.503 | 0.46 | 19 | $0.42 |
| 30k steps + mappability mask | 0.495 | 0.502 | 0.49 | 19 | $0.42 |
| 30k steps + mask, learning rate 5e-4 | 0.494 | 0.500 | 0.48 | 19 | $0.42 |
| **final: 100k steps (~10 epochs), warmup 2,000** | 0.554 | 0.535 | 0.52 | 60 | $1.32 |

**What the pilots show:**
- **Training longer is the gain:** +0.024–0.030 in r and taller peaks.
- **The mappability mask doesn't help on mappable bins** (0.502 against 0.503), and it loses on all bins.
  Without the mask the model learns to predict the zeros in repeats, which inflates the all-bins score.
  - The mask is kept as an option, not the default.
  - From here on, every number is reported on both protocols.
- **Learning rate 5e-4 matches 1e-3,** so it stays at 1e-3.

### The long run

The chosen recipe was run for 100k steps (3.2M windows, about 10 epochs) on one A10: 60 minutes and
$1.32. It is the last row of the table above.

| chr8 r per track | ATAC | DNase | CTCF | GATA1 | TAL1 | POLR2A | H3K27ac | H3K4me3 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| phase 1 (10k steps) | 0.70 | 0.75 | 0.41 | 0.33 | 0.30 | 0.48 | 0.43 | 0.49 |
| final (100k steps) | 0.77 | 0.81 | 0.46 | 0.37 | 0.38 | 0.54 | 0.52 | 0.58 |

**Results:**
- **Mean r rose from 0.487 to 0.554 on all bins** (0.479 to 0.535 on mappable bins), and every track improved.
- **The `peak height` metric went from 0.41 to 0.52–0.54.** It is biased by r; see the calibration check below.
- **The curve has flattened:** 0.549 at 80k steps, 0.553–0.554 from 85k to 100k, so more steps alone would add little.
- **The scores aren't inflated by duplicated sequence.** On chr8 bins with no segmental duplication from
  a training chromosome, r is 0.557, against 0.554 overall.
- **Not redone with this model:** the stage-4 variant study and the cross-cell models still use the
  10k-step recipe. Retraining the 3 seeds this way would cost about $4.

### How good is r = 0.554?

A Pearson r on its own says little. Three things limit it:
- **No ceiling to compare against:** measurements are noisy, so no model can reach 1.0.
- **It depends on bin size:** coarser bins average away noise and raise r with the same model.
- **It mixes two questions:** whether the model finds peaks, and whether it gets their heights right.

[src/regulome/ceiling.py](src/regulome/ceiling.py) (`modal run modal_app/train.py::deep_eval`) scores a
checkpoint on the same chr8 windows and bins in four more ways, with 1 Mb block-bootstrap intervals.

1. **Replicate ceiling.** ENCODE publishes each biological replicate's own track
   (`modal run modal_app/data.py::replicates`).
   - **What the model is scored against:** the pooled track, made from all k replicates. With average
     replicate-vs-replicate r, the best any prediction can reach against it is
     √(k·r / (1 + (k−1)·r)) (Spearman-Brown). For 2 replicates that is √(2r/(1+r)).
     So the ceiling is not the raw replicate agreement: GATA1's replicates agree at 0.14, but its ceiling is 0.50.
   - **The formula is checked twice.** A simulation in the tests confirms it equals what a perfect model
     reaches. Each track's pooled track is also compared with the mean of its replicates, because the
     formula assumes they are the same thing. They correlate at 0.997–1.000 for six tracks.
   - **H3K27ac fails that check (0.758).** Its replicates differ widely in depth, about 4M to 70M reads,
     so the pooled track is mostly the deep one. Its ceiling isn't valid and it is left out of the shares.
2. **r at 128 bp and 1 kb,** alongside 32 bp.
3. **Peak AUPRC:** how well the predicted signal ranks the bins inside the experiment's own peak calls.
4. **Within-peak r** and **calibration by peak height:** does the model get heights right where there
   is signal?

<!-- deep_eval_summary -->
| model | bins | r 32 bp (8 tracks) | share of ceiling: mean of track shares | share: mean r / mean ceiling | r 128 bp | r 1 kb | peak AUPRC | in-peak r |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| phase 1 (10k steps) | all bins | 0.487 [0.463, 0.507] | 64% [61%, 66%] | 64% | 0.509 | 0.602 | 0.277 (base 0.009) | 0.500 [0.465, 0.535] |
| phase 1 (10k steps) | mappable | 0.479 [0.450, 0.505] | 63% [60%, 65%] | 64% | 0.496 | 0.607 | 0.323 (base 0.011) | 0.510 [0.474, 0.543] |
| final (100k steps) | all bins | 0.554 [0.533, 0.573] | 73% [71%, 75%] | 74% | 0.580 | 0.683 | 0.403 (base 0.009) | 0.564 [0.525, 0.598] |
| final (100k steps) | mappable | 0.535 [0.506, 0.560] | 71% [69%, 73%] | 72% | 0.554 | 0.666 | 0.430 (base 0.011) | 0.592 [0.560, 0.621] |

Final minus phase 1, all bins, paired over the same blocks: r +0.068 [+0.056, +0.081], share of ceiling +9.4 points [+7.9, +11.1], in-peak r +0.064 [+0.042, +0.086].

The share of ceiling covers the 6 tracks with a valid ceiling. DNase has one replicate and H3K27ac
fails the check above. Two averages are shown because they answer different questions:
- **The mean of each track's share:** how close the model gets on a typical track.
- **Mean r over mean ceiling:** this weights the high-ceiling tracks.

Here they agree. The 32 bp r averages all 8 tracks, so it shouldn't be divided by the share.

Final model, all bins, per track:

<!-- deep_eval -->
| track | reps | rep vs rep r | pooled vs mean of reps r | ceiling | model r | of ceiling | r 128 bp | r 1 kb | peak AUPRC (vs base) | in-peak r | in-peak ceiling | of ceiling |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| atac | 3 | 0.79 | 0.999 | 0.96 | 0.77 | 81% | 0.78 | 0.79 | 0.421 (14x) | 0.64 | 0.99 | 65% |
| dnase | 1 | - | - | - | 0.81 | - | 0.82 | 0.84 | 0.426 (63x) | 0.69 | - | - |
| ctcf | 2 | 0.24 | 1.000 | 0.62 | 0.46 | 74% | 0.52 | 0.73 | 0.541 (129x) | 0.75 | 0.98 | 76% |
| gata1 | 2 | 0.14 | 0.999 | 0.50 | 0.37 | 73% | 0.41 | 0.56 | 0.154 (130x) | 0.50 | 0.92 | 54% |
| tal1 | 2 | 0.21 | 0.997 | 0.59 | 0.38 | 65% | 0.40 | 0.53 | 0.247 (103x) | 0.52 | 0.96 | 54% |
| polr2a | 2 | 0.49 | 0.999 | 0.81 | 0.54 | 67% | 0.55 | 0.64 | 0.391 (87x) | 0.37 | 0.98 | 38% |
| h3k27ac | 3 | 0.29 | 0.758 | 0.74 | 0.52 | n/a (see text) | 0.54 | 0.63 | 0.379 (25x) | 0.42 | 0.86 | n/a (see text) |
| h3k4me3 | 2 | 0.37 | 0.999 | 0.74 | 0.58 | 79% | 0.61 | 0.74 | 0.661 (77x) | 0.64 | 0.97 | 66% |

**What this says:**
- **On chr8 the model is at 73% [71, 75] of what the data allows on a typical track,** up 9.4 points
  [7.9, 11.1] from phase 1. On the held-out chr9 the figure is 67% [64, 70] (next section).
- **The low transcription-factor scores are mostly the data.** At 32 bp, GATA1, TAL1 and CTCF
  replicates agree at only r = 0.14–0.24, so their ceilings are 0.50–0.62. The model reaches 65–74% of
  those, about as close as it gets on ATAC (81%) and H3K4me3 (79%).
- **The model places peaks well:** AUPRC is 14–130x the base rate.
- **Bin size moves the number a lot.** The same model scores 0.554 at 32 bp, 0.580 at 128 bp and 0.683
  at 1 kb. Comparing with a published r means matching bins, targets and chromosomes.

**Peak heights: is it the data transform, the model, or the metric?**

The stored targets are fold change averaged per 32 bp bin, with no log, percentile scaling or clipping.
The final model trains on them with no soft clip. log1p appears only inside the r metric.

The right calibration test groups bins by *predicted* value and compares the mean measured value in each
group. Noise in the measurement doesn't bias that direction: a calibrated model scores about 1 in every
group, tall peaks included. The test suite checks this on simulated noisy data.

The last column shows the opposite direction, grouping by *measured* height, which is what the
`peak height` metric does. Any imperfect prediction looks flattened that way.

<!-- calibration -->
| track | predicted / measured: lowest 50% of predictions | 50-90% | 90-99% | 99-99.9% | top 0.1% | measured mean, top 0.1% | (biased) sorted by measured: top 1% of peak bins |
|---|--:|--:|--:|--:|--:|--:|--:|
| atac | 0.97 | 0.95 | 0.95 | 1.03 | 1.03 | 19.1 | 0.55 |
| dnase | 0.98 | 1.01 | 1.01 | 1.09 | 1.03 | 61.8 | 0.61 |
| ctcf | 0.95 | 0.97 | 0.97 | 0.96 | 1.00 | 55.9 | 0.50 |
| gata1 | 0.95 | 0.96 | 0.97 | 0.95 | 1.23 | 8.6 | 0.40 |
| tal1 | 0.94 | 0.94 | 0.96 | 0.92 | 1.06 | 20.1 | 0.29 |
| polr2a | 0.92 | 0.93 | 0.91 | 0.89 | 1.02 | 17.2 | 0.20 |
| h3k27ac | 0.92 | 0.93 | 0.98 | 1.13 | 1.24 | 15.6 | 0.33 |
| h3k4me3 | 0.94 | 0.94 | 0.96 | 0.96 | 0.98 | 49.2 | 0.54 |

- **The final model is calibrated.** Grouped by prediction, predicted over measured stays within 0.89–1.13
  for every track up to the 99.9th percentile, and is 0.98–1.06 in the top 0.1% for six of the eight tracks.
  - GATA1 and H3K27ac over-predict their very tallest predictions by about 24%.
- **The flattening in the last column (0.20–0.61) is regression to the mean,** not a scale error.
  Ranking by measured height picks bins with upward noise, and bins whose height the model couldn't
  anticipate.
- **So the remaining weakness is resolution, not scale.** The model is right on average but doesn't pick
  out exactly which bins will be tallest. That is the gap the 73%-of-ceiling number already measures.
  Changing the loss to fix heights, as suggested earlier, isn't supported.
- **An earlier version of this section said the opposite.** It read the measured-sorted ratios as model
  flattening. That was wrong; the prediction-sorted test above replaces it. The phase-1 soft clip at 32
  did cap predictions, which is why that change helped.

**Caveats:**
- **The ceiling may be set slightly high.** Fold-change replicates share a control, which correlates
  their noise and raises their agreement. The model's share is if anything understated.
- **The in-peak ceiling is flattered.** Peaks were called from these same replicates.
- **One seed per model.** The intervals cover where on chr8 the score is measured, not training
  randomness. The 3-seed ensemble put that at about ±0.002 in r for the phase-1 recipe.

### The held-out test: chr9, scored once

Every number above is on chr8, which also chose the best checkpoint and the recipe, so it may flatter
the model. chr9 had not been used for any decision about the track model. The variant study used it
only for MPRA variants. The same evaluation was run on chr9 once, after everything above was fixed
(`modal run modal_app/train.py::deep_eval --chrom chr9 --tag deep_eval_chr9`):

<!-- deep_eval_chr9 -->
| model | bins | r 32 bp (8 tracks) | share of ceiling: mean of track shares | share: mean r / mean ceiling | r 128 bp | r 1 kb | peak AUPRC | in-peak r |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| phase 1 (10k steps) | all bins | 0.513 [0.483, 0.537] | 59% [56%, 62%] | 60% | 0.530 | 0.608 | 0.328 (base 0.011) | 0.540 [0.507, 0.568] |
| phase 1 (10k steps) | mappable | 0.511 [0.486, 0.532] | 61% [58%, 63%] | 62% | 0.528 | 0.630 | 0.328 (base 0.013) | 0.516 [0.490, 0.543] |
| final (100k steps) | all bins | 0.573 [0.545, 0.596] | 67% [64%, 70%] | 68% | 0.592 | 0.663 | 0.438 (base 0.011) | 0.616 [0.588, 0.643] |
| final (100k steps) | mappable | 0.565 [0.536, 0.587] | 68% [65%, 70%] | 69% | 0.583 | 0.669 | 0.442 (base 0.013) | 0.589 [0.556, 0.620] |

Final minus phase 1 (chr9), all bins, paired over the same blocks: r +0.060 [+0.051, +0.069], share of ceiling +7.7 points [+6.7, +8.8], in-peak r +0.076 [+0.055, +0.096].

Calibration on chr9, bins grouped by prediction:

<!-- calibration_chr9 -->
| track | predicted / measured: lowest 50% of predictions | 50-90% | 90-99% | 99-99.9% | top 0.1% | measured mean, top 0.1% | (biased) sorted by measured: top 1% of peak bins |
|---|--:|--:|--:|--:|--:|--:|--:|
| atac | 1.51 | 1.22 | 1.10 | 1.12 | 1.03 | 21.5 | 0.58 |
| dnase | 1.61 | 1.24 | 0.96 | 1.00 | 1.05 | 91.3 | 0.46 |
| ctcf | 1.45 | 1.17 | 1.03 | 1.02 | 1.01 | 67.7 | 0.55 |
| gata1 | 1.38 | 1.19 | 1.06 | 1.06 | 0.94 | 12.4 | 0.18 |
| tal1 | 1.48 | 1.17 | 1.08 | 0.94 | 1.06 | 21.8 | 0.25 |
| polr2a | 1.49 | 1.05 | 1.01 | 1.05 | 1.19 | 15.3 | 0.42 |
| h3k27ac | 1.31 | 1.18 | 1.00 | 0.99 | 0.99 | 21.7 | 0.36 |
| h3k4me3 | 1.26 | 1.29 | 1.04 | 0.95 | 0.96 | 55.8 | 0.57 |

**What chr9 changes:**
- **On the test chromosome the model is at 67% [64, 70] of the replicate ceiling, not 73%.** Raw r is
  higher on chr9 (0.573), but its replicates agree better (TAL1 0.39 against 0.21 on chr8), so its
  ceilings are higher too. Quote 67%, measured on the held-out test chromosome. 73% is the
  development-chromosome figure.
- **The gain from the long recipe holds:** +0.060 r [+0.051, +0.069], +7.7 points of ceiling.
- **Calibration of the tall predictions holds** (0.94–1.19 in the top 1%). But chr9 shows something
  chr8 didn't: the model over-predicts the quietest half of bins by 1.3–1.6x. Those are small values
  in absolute terms, and chr9 has a large heterochromatic region. That is a calibration fault in the
  background, not in the peaks.
- **The ceiling-validity check behaves the same:** 6 tracks valid, H3K27ac excluded (0.85 on chr9).

## Stage 6: a workbench: model bundles, inference and a retraining loop

The next design asked for two things: a retraining loop (warm start, fine-tune several seeds,
promote only if held-out checks pass) and an inference interface (predict a locus, score a VCF). The
library, the command line, and a local web workbench (FastAPI + a static page) are built and tested.

### Bundles

A bundle is a directory of checkpoints (one per seed) plus `bundle.json`: tracks, split, held-out
results, and what the bundle may be used for. Three are built from runs above
(`python scripts/make_bundles.py`):

| bundle | what it is | use it for | held-out evidence |
|---|---|---|---|
| `k562-final` | 8 K562 tracks, sequence only, 1 seed, 100k steps | track prediction | chr9: r 0.573 [0.545, 0.596], 67% [64, 70] of replicate ceiling |
| `k562-ensemble` | the same tracks, 3 seeds of the 10k-step recipe | variant scoring | the tiers below, fixed on chr8 and checked on chr9 |
| `k562-dna-atac` | DNA + measured ATAC -> CTCF, POLR2A, H3K27ac, H3K4me3 | other cell types, given their ATAC | r 0.46 on GM12878 and 0.49 on HepG2 (stage 4) |

```bash
regulome predict-locus bundles/k562-final --genome hg38.fa --center chr8:127,736,231 -o myc.bw
regulome score-vcf bundles/k562-ensemble my.vcf --genome hg38.fa -o scores.tsv
regulome score-vcf bundles/k562-ensemble --variant "chr9:136905577 C>A" --genome hg38.fa
```

**Rules the code enforces, each from a measurement above:**
- **Variant scoring refuses a DNA + ATAC bundle.** Its ATAC input was measured on the reference
  allele, so it can't say what the alternate allele does.
- **Seed spread is reported, but not used to rank or tier.** On the chr9 MPRA test, filtering on seed
  disagreement did worse than a random filter (stage 4).
- **Tiers come from the size of the predicted effect.** Thresholds are the top 5% (high) and top 20%
  (review) of |predicted DNase effect| on chr8 K562 MPRA variants.
- **Units.** Outputs are in the units of the ENCODE bigWig each track was trained on: fold change over
  control for ChIP, read-depth normalized signal for DNase and ATAC.

### Do the tiers mean anything?

Thresholds were fixed on chr8, then applied unchanged to chr9 and to the HepG2 measurements of the
same library. CIs resample GWAS loci.

<!-- variant_tiers -->
| MPRA set | variants | emVar base rate | high tier | review tier | low tier |
|---|--:|--:|--:|--:|--:|
| K562 chr8 | 8,157 | 6.7% | 23.8% [19.1%, 27.8%] (n 408) | 9.6% [7.8%, 11.5%] (n 1,224) | 5.1% [4.5%, 5.7%] (n 6,525) |
| K562 chr9 | 8,207 | 7.2% | 26.9% [23.1%, 30.7%] (n 532) | 10.3% [8.8%, 11.9%] (n 1,407) | 4.8% [4.3%, 5.3%] (n 6,268) |
| HEPG2 chr8 | 8,164 | 5.5% | 20.0% [15.6%, 23.8%] (n 411) | 8.4% [6.9%, 9.9%] (n 1,221) | 4.0% [3.5%, 4.5%] (n 6,532) |
| HEPG2 chr9 | 8,212 | 5.9% | 19.9% [16.6%, 23.0%] (n 528) | 9.0% [7.3%, 10.9%] (n 1,405) | 4.0% [3.5%, 4.5%] (n 6,279) |

A high-tier variant is an MPRA emVar 3–4x as often as a random variant, in both cell types and on the
held-out chromosome, and the three tiers' CIs don't overlap. The claim has limits: about half of all
emVars (51% on K562 chr9, 61% on chr8) are in the low tier, so a low tier does not mean "no effect".

### Checks on the inference path

- **The local scorer matches the GPU one.** 40 chr9 MPRA variants were scored on a laptop CPU in fp32
  and compared with the stage-4 scores from Modal GPUs in bf16: r 0.9999, largest difference 0.014.
- **The bundle path reproduces training signal.** At the 30 strongest H3K4me3 sites on chr21 and chr22,
  the median of predicted / measured over the 12 kb output is 0.86–1.10 for every track. These are
  training chromosomes, so this checks the plumbing (scaling, strand averaging, sequence encoding), not
  accuracy.
- **A held-out example where the model falls short: MYC (chr8).** At this locus the accessibility and
  CTCF predictions have the right shape (log-scale r 0.67–0.72 against ENCODE's tracks). POLR2A,
  H3K27ac and H3K4me3, however, are 5–20x too low: measured H3K4me3 averages 13.7 over the window, the
  prediction 0.69. Calibration by prediction (stage 5) says a predicted value means what it says *on
  average*. It doesn't promise the model recognizes every strong promoter, and MYC is one it misses.

### The retraining loop

`modal run modal_app/train.py::retrain` runs a dry run by default (CPU only, under $0.01). It does the
pre-flight checks and a cost estimate. `--go` then trains, evaluates and decides
(`src/regulome/retrain.py`):

1. **Pre-flight, before any GPU time:**
   - Data identity: the dataset's signal files match the manifest, and SHA-256 of both is recorded.
   - Held-out chromosomes: chr8 and chr9 are not in training, **and not in the training set of the
     checkpoint the warm start copies from**. A warm start from a model that saw chr8 would leak it.
   - The chr8 homology mask exists.
   - Per-replicate tracks exist, so the result can be stated as a share of the replicate ceiling.

   On the Volume today all five checks pass. DNase has no second replicate, so its ceiling is missing.
2. **Fine-tuning, one run per seed** (`train.init_from`, `train.freeze_steps`, `model.aux_dropout`):
   - Copy the matching weights.
   - Train only the output heads (and the ATAC projection) for `freeze_steps`, then everything, under
     one warmup and cosine schedule.
   - Optionally zero the ATAC input for a share of windows, so a DNA + ATAC model can't lean on ATAC
     alone.
   - The defaults (1,000 head steps, 5,000 total, lr 3e-4) are a starting point to pilot, not tuned
     values. Three seeds are estimated at about $0.20 of A10 time.
3. **Promotion:** deep evaluation on chr8, each seed paired with the model in service over the same
   1 Mb blocks. The candidate is promoted only if:
   - every seed's 95% CI for the gain in **share of replicate ceiling (32 bp, all bins)** is above 0;
   - every seed is **calibrated within 0.8–1.25 with bins grouped by prediction** (the top 0.1% is
     reported but exempt).

   Otherwise the incumbent stays and the reasons are written to `results/<tag>.json`.

**Where this departs from the pasted design, and why:**

| design said | built | reason |
|---|---|---|
| chr8 test, chr10 validation | chr8 validation, chr9 test | chr8 already chose the recipe and the checkpoints; chr9 is the only untouched chromosome |
| promote on in-peak share of ceiling | share over all bins | inside peaks the ceiling is lower, which flatters the share |
| calibration slope | ratio per group of *predicted* values | grouping by measured value is biased by regression to the mean (stage 5) |
| filter variants by seed variance (max σ² slider) | effect-size tiers; σ shown, not used to rank. The UI keeps the slider, off by default, with a warning and the chr9 evidence beside it | the σ filter did worse than random on chr9 (stage 4) |
| score variants with the DNA + ATAC model | sequence-only bundles only | ATAC is measured on the reference allele |
| multinomial profile + log-count MSE loss | the Poisson-multinomial loss used for every model here | the pretrained weights were fit with it; switching loss is a separate ablation |
| 4–5x faster convergence from warm start | not claimed | not measured yet; the first `--go` run measures it |

### The web workbench

```bash
pip install -e '.[web]'
regulome ui                       # http://127.0.0.1:8000; bundles/, data/genome, data/k562_dev by default
regulome ui --allow-spend         # also lets the Retraining page launch paid Modal runs
```

A FastAPI server (`src/regulome/web/server.py`) over the same `Bundle` and retraining code the CLI
uses, and one page with three tabs. Screenshots are from this laptop, CPU only, with the bundles above.

**Locus tracks.** Each track gets its own row: the seed mean, a band of ± one standard deviation across
seeds (multi-seed bundles), and, where a local dataset covers the region, the measured ENCODE signal.
A banner says whether the chromosome was in training, validation or test, so agreement on a training
chromosome isn't read as generalization. Hovering shows every track's value at a position. Export is a
zip of bigWigs (mean and seed spread per track) or an `.npz`. DNA + ATAC bundles take an ATAC preset
or a bigWig path or URL.

![Locus tracks](results/figures/workbench_locus.png)

The example above is chr21, a training chromosome: shapes agree (log-scale r 0.78–0.95 for the
accessibility, CTCF, Pol II and histone tracks; 0.47–0.58 for GATA1 and TAL1). At the tallest bin, the
predicted Pol II, H3K27ac and H3K4me3 peaks are 2.4–3.8x lower than measured even here: the same height
problem seen at MYC, smaller on a training chromosome. (Over the 30 strongest H3K4me3 sites the average
ratio is 0.86–1.10, so the shortfall is at single tall bins rather than on average.)

**Variant scorer.** It takes pasted variants (`chr8:127736200 G>A`) or a VCF, at most 5,000 SNVs per
request. Each variant gets a rank by |DNase effect|, a tier, the seed spread, the strongest track, and
whether its chromosome was in training. Clicking a variant draws the reference and alternate
predictions around it. Under the table, the page shows what the tiers were measured to mean (emVar
rate per tier on chr8, chr9 and HepG2, with locus-bootstrap CIs) and the chr9 risk–coverage curves,
read from `results/`. For uploaded variants there is no ground truth, so the page shows how many of
them a minimum-|effect| filter keeps rather than a risk–coverage curve.

![Variant scorer](results/figures/workbench_variants.png)

The built-in example is seven K562 MPRA variants on chr9: four measured effects (emVars) and three
that were tested and showed none. The tiers get one emVar into high and one into review, put the other
two in low, and put all three non-effects in low. The top one, chr9:115038138 T>A, is predicted to gain
TAL1 and GATA1 signal at the variant.

**Retraining.** A form for the `retrain` entrypoint's arguments. The page runs
`modal run modal_app/train.py::retrain` as a subprocess and streams its output as server-sent events:
pre-flight checks become pass/warn/fail rows, the estimate becomes a cost line, and a `--go` run ends
with the promotion decision per seed. Rules:
- The default is the dry run.
- A paid run needs the server started with `--allow-spend` and the run's tag typed again to confirm.
- Only one job runs at a time.
- The job keeps running if the page is closed, because the local `modal run` process owns the remote
  run. Reloading the page re-attaches to it. Its log is written to `runs/ui/`.

![Retraining](results/figures/workbench_retrain.png)

The screenshot is a real dry run against the Volume: five checks pass and the estimate is $0.20.

**Endpoints:** `GET /api/config`, `GET /api/evidence`, `POST /api/predict/locus` (and `/export`),
`POST /api/predict/variants` (multipart), `POST /api/predict/variant-overlay`, `POST /api/retrain` (SSE),
`GET /api/retrain/stream` (re-attach), `GET /api/retrain/results`. OpenAPI docs are at `/api/docs`.
`tests/test_web.py` covers each endpoint on the synthetic genome, including the event stream (with a
stand-in `modal` script) and the spend guards.

**Timing on the laptop (CPU):** a locus takes under a second once the bundle is loaded (the first
request loads it, about 4 s). Seven variants with the 3-seed bundle take about 2 s, including encoding the
chromosome.

Departures from the pasted design for the UI:
- The page is plain JavaScript with SVG charts, not React. It ships inside the Python package, so
  `pip install` gives a working UI with no Node build step.
- The server binds to 127.0.0.1 and reads local paths (FASTA, ATAC bigWigs). It is a single-user tool,
  not a shared service: there is no authentication.

Not done yet: a measured fine-tuning run (`--go`), and DDP tests that pass on this laptop again (they
hang at the torchrun rendezvous; the code is unchanged since they last passed).

## Stage 7: research mode (platform phase 1)

Phase 1 of the platform design adds three things to the variant scorer:
- a second, stronger model per cell type;
- a calibrated probability of a measurable effect;
- a trust label on every variant;
- an answer to "if I can test N variants, how many real effects should I expect?".

### A second model: ENCODE's ChromBPNet, ported to PyTorch

- ENCODE publishes 1,529 human ChromBPNet models (407 biosamples). The catalog ships as
  `src/regulome/resources/chrombpnet_encode.tsv`. `regulome chrombpnet fetch K562 HEPG2` downloads the
  Keras files and converts all 5 folds to PyTorch.
- **The port is checked against TensorFlow.** On 24 random sequences per cell type, TF 2.15 on a Modal
  CPU and the port agree to 6e-5 (profile) and 1e-6 (log counts)
  (`modal_app/chrombpnet_check.py` → `results/chrombpnet_port_check.json`).
  A numpy test of each Keras layer runs offline.
- **Leakage rule:** a variant is scored only with folds whose *test* set contains its chromosome. For
  chr8 and chr9 that is fold 1, which matches this repo's validation and test chromosomes.
- Variant scores (log2 fold change of counts, Jensen–Shannon distance of the profile, and the
  reference log counts) are averaged over both strands. Scoring all 16,434 MPRA variants with both cell
  types took 46 minutes on the laptop GPU (MPS), at no cost.

### A combiner fit on chr8, tested once on chr9

- **Model:** an L2 logistic regression, pooled over K562 and HepG2 MPRA variants (Siraj et al. 2024
  emVars), using:
  - sequence-model scores;
  - four annotations computed by the same code at fit and serve time (`regulome.annotate`): repeat
    fraction, Umap k100 mappability, distance to the nearest TSS, and inter-chromosomal segmental
    duplication.
- **Specs compared:**
  - annotations only;
  - our ensemble + annotations;
  - ChromBPNet + annotations;
  - both models + annotations ("combined").
- **Procedure:** `scripts/platform_phase1.py freeze` picks the specs on chr8 and records input hashes.
  `test` scores chr9 once and refuses to run again.

Average precision for emVars (base rate 6–7%):

| Spec | chr8 (grouped CV) | K562 chr9 | HepG2 chr9 |
|---|---|---|---|
| annotations | 0.080 | 0.110 | 0.090 |
| our ensemble + annotations | 0.158 | 0.204 | 0.153 |
| ChromBPNet + annotations | 0.225 | 0.325 | 0.226 |
| combined | 0.235 | 0.325 | 0.238 |

### Pre-registered gates on chr9

| Gate | Rule | K562 | HepG2 |
|---|---|---|---|
| Ensemble | combined beats ChromBPNet + annotations, locus-bootstrap CI above 0 | **fail**: +0.000 [−0.008, +0.009] | pass: +0.013 [+0.003, +0.023] |
| Budget calibration | observed emVars in top 50/100/200/500 inside the 90% interval | pass: 38/66/111/192 vs 42/71/112/186 expected | **fail** at top 50: 27 vs 35 expected [30, 40]; pass at 100/200/500 |
| Trust labels | top-decile enrichment higher for *validated* than *plausible* | pass (point): 4.33 vs 3.94, diff CI [−1.5, +2.8] | pass (point): 3.89 vs 3.73, diff CI [−1.9, +2.3] |

What this means:
- **ChromBPNet is the stronger model here.** Its score alone (AP 0.288 on K562 chr9) beats our 3-seed
  ensemble plus annotations (0.204). Adding our ensemble on top helps a little in HepG2 and not at all
  in K562.
- **What ships:** the K562 gate failed, so the bundle ships ChromBPNet + annotations, as the script
  pre-registered. Our ensemble's columns stay in the table for comparison, but they do not feed
  P(effect).
- **The budget numbers can be trusted at 100 or more variants.** At the top 50 in HepG2, the
  probabilities are too optimistic (27 real effects found vs 35 promised). The genome-wide check below
  shows this happens on every chromosome, and fixes it.
- **The trust gate passes only on the point estimate.** The "plausible" group (low mappability or
  segmental duplication) holds about 680 variants and 28 emVars per cell type, too few for a firm
  answer. It also has a lower base rate (4% vs 6–7%) and lower AP (K562 0.23 vs 0.34). The label
  therefore carries real information about how often effects occur, but chr9 does not show that the
  *ranking* is worse inside it.
- **Direction:** among emVars where the two models agree on direction (73–77%), they are right 80–81% of the time.
  When they disagree, ChromBPNet is right 59–60% of the time.

### Genome-wide, out of fold (phase 1.5)

chr9 is only one chromosome. This check scores the rest of the MPRA, 370,343 variant tests on 21 more
chromosomes, without retraining anything.

- **Why it is fair:**
  - The combiner was fit on chr8 only.
  - ChromBPNet ships five folds, and each fold's test set is a different group of chromosomes. Each
    variant is scored only by the fold whose test set holds its chromosome, so no model saw that
    sequence in training.
  - Our sequence model is left out, because it trained on these chromosomes.
- **Set-up:** the Siraj 2024 core MPRA was lifted to hg38 and its alleles checked against the genome
  (99.7% kept).
- **Cost:** about 8 hours on the laptop GPU (Apple MPS), and $0.
- **Code and results:** [scripts/genomewide_chrombpnet.py](scripts/genomewide_chrombpnet.py) writes
  [results/platform_v1_genomewide.json](results/platform_v1_genomewide.json).
- **What was decided in advance:** the analyses and the Platt recalibration. The isotonic fix below was
  added after Platt failed. The script's docstring records both.

**Ranking holds up.** Average precision (AP) by cell type, excluding chr8 and chr9:

| | K562 | HepG2 |
|---|---|---|
| Variants (emVars) | 185,078 (12,293) | 185,265 (10,815) |
| Combiner (ChromBPNet + annotations) | **0.272** | **0.210** |
| ChromBPNet \|log2FC\| alone | 0.252 | 0.192 |
| Annotations only | 0.094 | 0.087 |
| Combiner − annotations (95% locus bootstrap CI) | +0.178 [+0.171, +0.186] | +0.123 [+0.116, +0.131] |
| Sign of ChromBPNet effect matches the MPRA, among emVars | 74.6% | 72.4% |

- **Every chromosome agrees.** The combiner beats annotations on all 22. Per-chromosome AP ranges from
  0.23 to 0.37 in K562 and from 0.17 to 0.25 in HepG2.
- **The trust labels now pass with confidence.** About 11,000 variants per cell type are *plausible*
  (low mappability or segmental duplication), compared with about 680 on chr9. Top-decile enrichment is
  4.07 vs 3.68 in K562 (difference CI [+0.02, +0.72]) and 3.81 vs 3.08 in HepG2 ([+0.40, +1.03]). The
  ranking is measurably weaker outside the validated scope, which is what the label claims.

**Calibration failed, and was fixed.** Each chromosome × cell type is treated as one list a user might
bring, giving 44 lists per budget. For each list we ask whether the real-effect count in its top N falls
inside the promised 90% interval.

| Probabilities | Lists inside the 90% interval, top 50 / 100 / 200 / 500 | Real effects found vs promised, top 50 |
|---|---|---|
| As shipped (chr8 fit) | 20% / 39% / 57% / 50% | 1,217 vs 1,604 |
| Platt scaling, cross-fit | 20% / 34% / 55% / 50% | 1,217 vs 1,617 |
| Isotonic, cross-fit | 80% / 73% / 68% / 52% | 1,217 vs 1,274 |
| **Isotonic + list-level spread, cross-fit (ships)** | **95% / 89% / 89% / 89%** | 1,217 vs 1,274 |

"Cross-fit" means the map is fit on odd-numbered chromosomes and tested on even ones, and the reverse.

- **There were two separate problems.**
  - *The top of the list was overconfident.* The chr8 combiner promised about 1.3 times the real
    effects its top 50 actually held, while deeper lists were about right. This is the HepG2 chr9 miss
    again, now seen on every chromosome. Platt scaling has one slope and one intercept, so it cannot bend
    only the top of the curve. Isotonic regression can. It keeps the ranking, so AP does not change,
    and only the probabilities move.
  - *Lists differ more than chance allows.* Even with the averages right, the real-effect rate of a
    whole list varies by about ±10% from one chromosome to another (tau = 0.10). That spread is beyond
    what independent coin flips would give, so the exact Poisson-binomial interval was too narrow. The
    interval now adds that spread: variance = Σp(1−p) + tau²·E².
- **chr9, held out from both fits, is inside on all 8 lists.** That includes HepG2's top 50: 25 found
  against 29.1 expected, interval [21, 37].
- **The cost is honesty about width.** A top-50 promise is now about ±8 rather than ±5.
- **A per-cell-type isotonic map** was also tried (77% inside before the spread term). Global ships
  because it is simpler and covered 89–95% at every budget. That choice was made after seeing these
  numbers.
- **What ships:** `bundles/platform-v1/prioritizer.json` now holds the isotonic map (88
  knots) and tau. Both are fit on every scored chromosome except chr9: chr8 is not in the table, and
  chr9 stays out so the record above stays clean. `scripts/genomewide_chrombpnet.py recalibrate`
  writes them.

### In the workbench

![Research mode](results/figures/workbench_research.png)

- **Inputs:** pick a cell type and an experiment budget on the Variant scorer tab.
- **Outputs:**
  - each variant gets P(effect), a trust label (hover shows the reasons), a direction, and both models'
    effects;
  - the top N rows are shaded;
  - a chart shows the expected number of real effects as the budget grows, with a 90% band.
- **Cell types:**
  - Cell types with an ENCODE ChromBPNet model but no MPRA are labeled *plausible*.
  - Cell types without any model are *exploratory* and are not ranked.
- **CLI:** `regulome prioritize my.vcf --cell-type K562 --budget 100` gives the same output.
- **Speed:** on CPU, 60 variants take about 40 s, mostly remote mappability lookups. `--umap none` skips
  them and marks mappability as unknown.

## Quickstart

```bash
conda env create -f environment.yml && conda activate regulome
pip install -e .
pytest --ignore=tests/test_dist.py        # offline tests on a synthetic genome, ~20 s (CI runs these on every push)
pytest tests/test_dist.py                 # 2-process DDP/FSDP training on CPU; passes in CI on Linux, can hang on macOS
regulome manifest configs/k562.yaml       # re-resolve (the committed manifest pins the result)
regulome slice configs/k562.yaml          # chr21 + chr22 dev dataset -> data/k562_dev
regulome qc data/k562_dev
modal run modal_app/data.py::main          # full genome into the Modal Volume 'regulome-data'
regulome train configs/train/dev.yaml     # laptop model on the slice -> runs/dev
regulome baseline configs/train/dev.yaml  # 4-mer ridge on the same windows
regulome evaluate runs/dev/best.pt
modal run modal_app/train.py              # whole-genome model on a Modal GPU (resumes if interrupted)
modal run modal_app/train.py::bench       # speed / cost / profile of training settings on one GPU
modal run modal_app/train.py --gpus 4     # DDP over 4 GPUs (torchrun inside the container)
modal run modal_app/train.py::scaling     # throughput vs GPU count and strategy -> results/scaling.json
regulome encode-qc manifests/*.tsv        # ENCODE audits + QC metrics per track -> results/data_qc.json
modal run modal_app/data.py::mappability  # per-bin Umap k36 mappability for the optional missing-signal mask
modal run modal_app/train.py::pilot       # recipe pilots (length, mask, learning rate) -> results/pilot.json
modal run modal_app/data.py::replicates   # single-replicate chr8 tracks for the replicate ceiling
modal run modal_app/train.py::deep_eval   # ceiling, 128 bp / 1 kb r, peak AUPRC, in-peak r -> results/deep_eval.json
python -m regulome.report results         # every README table, regenerated from results/*.json
python scripts/make_bundles.py            # bundles/ from downloaded checkpoints (+ results/variant_tiers.json)
regulome predict-locus bundles/k562-final --genome hg38.fa --center chr8:127736231 -o myc.bw
regulome score-vcf bundles/k562-ensemble my.vcf --genome hg38.fa -o scores.tsv
modal run modal_app/train.py::retrain    # pre-flight + cost estimate (dry run); --go to fine-tune and promote
pip install -e '.[web]' && regulome ui    # local web workbench on http://127.0.0.1:8000
regulome chrombpnet fetch K562 HEPG2     # ENCODE ChromBPNet models -> PyTorch (all 5 folds)
python scripts/score_chrombpnet_mpra.py  # ChromBPNet scores for the MPRA variants
python scripts/platform_phase1.py freeze # fit the combiner on chr8; then `test` scores chr9 once
regulome prioritize my.vcf --cell-type K562 --budget 100   # research mode from the CLI
python scripts/genomewide_chrombpnet.py prepare      # MPRA off chr8/chr9 -> hg38 (needs data/genome/hg38.fa)
python scripts/genomewide_chrombpnet.py score        # out-of-fold ChromBPNet, resumable (~8 h on Apple MPS)
python scripts/genomewide_chrombpnet.py evaluate     # -> results/platform_v1_genomewide.json
python scripts/genomewide_chrombpnet.py recalibrate  # isotonic map + list spread into the bundle
```

## Roadmap

1. **Data** (this stage): manifest, dataset, QC, cloud build. A Nextflow pipeline from raw reads
   will come later, validated against ENCODE's processed tracks.
2. **Model** (done): conv tower + transformer trunk predicting all tracks from 131 kb of sequence
   (Basenji/Borzoi-style, small), a k-mer baseline, optional Weights & Biases logging.
3. **Scaling** (done): bf16, torch.compile, DDP and FSDP on 1–8 GPUs on Modal, torch.profiler, and
   throughput and cost per window on A10 and H100. An Nsight trace is still to do.
4. **Biological evaluation** (largely done): loss and attention ablations; a 3-seed ensemble scored
   against a measured MPRA (does seed disagreement help prioritize variants? no, see above); a CTCF
   motif-insertion check; DNA + ATAC transfer to GM12878 and HepG2. Still to do: in silico mutagenesis
   with motif discovery, and a comparison with a LoRA-tuned genomic language model.
5. **Agent:** prompt → ENCODE query → config → training run → evaluation report.
6. **Workbench** (done): bundles, locus prediction, VCF scoring, a retraining loop with pre-flight and
   promotion checks, and a local web UI and API over them. Still to do: a measured fine-tuning run.
7. **Research mode** (phase 1 done): ChromBPNet as a second model, a combiner calibrated on MPRA data,
   trust labels and budgets. Gates on chr9: see Stage 7 (two of six cell-type gates failed). Phase 1.5
   (done): out-of-fold check on 21 more chromosomes; ranking and trust labels hold, and calibration
   was fixed with a cross-fit isotonic map and list-level spread.
