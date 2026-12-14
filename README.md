# Boosting-Crowd-Counting-via-Multifaceted-Attention
Official Implement of CVPR 2022 paper 'Boosting Crowd Counting via Multifaceted Attention'

This version replaces VGG19 with a Swin-Large backbone (2+2+18+2 = 24
attention blocks). The stage-4 feature is projected from 1536 to 512 channels
and passed to the original multibatch MAN Transformer encoder and density-map
head. The original Bayesian and cosine-consistency losses remain in use.
The CCST count head and CCST trainer are not used.
Training also includes an auxiliary count L1 loss with weight 0.005 by default.

[arxiv](https://arxiv.org/pdf/2203.02636.pdf) | [知乎](https://zhuanlan.zhihu.com/p/478023612) | [B站](https://www.bilibili.com/video/BV13Y411u7r5?share_source=copy_web)

![image](structure.png)

## Train

Install dependencies with `pip install -r requirements.txt`. The current CLI
defaults to `--model-name swin_t_trans --stage dora1` and local dataset/checkpoint
paths. Use explicit paths for your installation. `--stage both` trains the
baseline and then Q/V DoRA; `--stage all` also trains DoRA1 and fine-tunes the
shared MAN modules. Baseline uses day/train and day/val; DoRA uses night/train
and mix/val. The MAN head and custom Transformer stay frozen during DoRA
and DoRA1 training. Swin-T has 12 blocks; optional Swin-L has 24 blocks.

DoRA keeps the low-rank Q/V direction update and learns a separate magnitude
for every Q/V output vector. K remains unchanged. The magnitude is initialized
from the clean baseline, so attaching DoRA does not change the model output
before adaptation starts. The parallel DoRA1 branch is present but frozen
during this stage and is never called by the DoRA forward route.

The optional third stage trains a second DoRA branch named DoRA1 in parallel
with the trained DoRA branch. Both branches read the same frozen baseline Q/V
weight, and exactly one branch is evaluated per forward. During DoRA1 training,
the baseline and complete DoRA branch are frozen and DoRA is not called; only
DoRA1's direction and magnitude parameters are optimized. Both branches start
from the clean baseline output. K, the MAN encoder, and the density head are
shared and frozen.

```bash
python train.py
python train.py --stage baseline
python train.py --stage dora \
  --baseline-checkpoint model/swin_l_trans/baseline/RUN/best_model.pth

# Third stage: freeze baseline + DoRA and train only the DoRA1 branch.
python train.py --stage dora1 \
  --dora-checkpoint model/swin_t_trans/dora/RUN/best_model.pth \
  --dora1-train-dir /path/to/night/train \
  --dora1-val-dir /path/to/day/val \
  --dora-rank 4 --dora-alpha 4 \
  --dora1-rank 4 --dora1-alpha 4

# Run all four stages in sequence (also supply a trained router checkpoint).
python train.py --stage all \
  --dora1-train-dir /path/to/night/train \
  --dora1-val-dir /path/to/day/val
```

### Auxiliary count L1 loss

The training objective is `Bayesian + consistency + count_loss_weight * count_L1`.
For each crop, `count_L1` compares the sum of the predicted density map with
`targets.sum()`, takes the absolute difference, then averages over the batch.
The target preserves the existing fractional weights for people at crop
boundaries; empty crops have a target count of zero. No extra count head is used.

Use `--count-loss-weight 0.005` (default) to enable the auxiliary objective, or
`--count-loss-weight 0` for the original objective. The setting applies to each
stage being trained; existing baseline and adapter checkpoints remain loadable.
To train an adapter with this loss without retraining the baseline:

```bash
python train.py --stage dora \
  --baseline-checkpoint /path/to/baseline/best_model.pth \
  --count-loss-weight 0.1
```

TensorBoard records raw and weighted count loss at step and epoch level.
`train/crop_count_mae` uses fractional crop targets, whereas the existing
`train/mae` uses the number of retained annotation points. Full-image validation
MAE/RMSE and checkpoint selection are unchanged. Epoch `.tar` checkpoints record
`count_loss_weight`; the CLI value controls the objective when resuming.

The default training crop is **256×256**. The official ImageNet-22K
`swin_large_patch4_window12_384_22k.pth` is read from `pre_models/`, or from
`--pretrained-path`. Its filename describes pretraining; it does not set this
project's input size. The 12×12 Swin attention windows are padded as needed
for 256×256 crops. `--no-pretrained-backbone` starts from random weights.
The default `--model-name swin_t_trans` uses the 12-block Swin-T model and
torchvision ImageNet weights. Optional `swin_l_trans` has 24 blocks and uses
the local Swin-L checkpoint described above.

Dataset paths can be changed with `--data-dir`, `--dora-train-dir`,
`--dora-val-dir`, `--dora1-train-dir`, and `--dora1-val-dir`. The adapter
directory names are explicit, so experiments such as night training and day
validation do not depend on the runtime route names. Each split contains
`.jpg` images and matching `.npy` point
annotations. `--resume <epoch_ckpt.tar>` continues the selected stage; with
`--stage both`, it resumes the baseline before DoRA starts.

Training and validation progress are displayed with tqdm. TensorBoard scalar
logs are stored under `model/<model-name>/<stage>/<run>/tensorboard/` and can be viewed with:

```
tensorboard --logdir model
```

Epoch numbers shown in logs, progress bars, TensorBoard, and checkpoint names
are 1-based. The two stages have separate schedules:

| Stage | Epochs | Validate every | First validation index |
| --- | ---: | ---: | ---: |
| Clean baseline | `--pretrain-epochs 600` | `--pretrain-val-epoch 5` | `--pretrain-val-start 50` |
| Hazy/mix DoRA | `--dora-epochs 1200` | `--dora-val-epoch 5` | `--dora-val-start 200` |

The validation starts are **zero-based**. With these defaults, baseline first
validates after epoch 51 and DoRA first validates after epoch 201. `--max-epoch`,
`--val-epoch`, and `--val-start` are aliases for the three DoRA options.


## Test

```bash
python test.py --data-root SHA --split val \
  --baseline-checkpoint model/swin_l_trans/baseline/RUN/best_model.pth \
  --dora-checkpoint model/swin_l_trans/dora/RUN/best_model.pth \
  --dora1-checkpoint model/swin_l_trans/dora1/RUN/best_model.pth \
  --dora-rank 4 --dora-alpha 4 \
  --dora1-rank 4 --dora1-alpha 4 \
  --dual-route dora1
```

To route every mixed-set image by its filename, use a DoRA1-stage dual-DoRA
checkpoint. Files named `IMG_*` use the baseline+DoRA1 branch, while files named
`night_IMG_*` use the baseline+DoRA branch. The summary CSV contains overall
MAE/RMSE; the routing CSV records the selected branch and count error for every
image.

```bash
python test.py \
  --model-name swin_t_trans \
  --router-mode filename \
  --data-root /home/mmslab-1080/Desktop/img2img-turbo/SHA \
  --domains mix --split val \
  --dora1-checkpoint /path/to/dora1/best_model.pth \
  --output-csv filename_router_summary.csv \
  --routing-csv filename_router_details.csv
```

Filename routing evaluates only the dual-DoRA checkpoint; separate baseline and
DoRA checkpoint arguments are not needed in this mode.

### Image-content day/night router

Train the MobileNetV3-Small router with filename-derived labels. Filenames are
used only as training/validation targets; the trained router receives image
pixels only.

```bash
python train_router.py \
  --data-root /home/mmslab-1080/Desktop/img2img-turbo/SHA/mix \
  --epochs 20 --batch-size 32 --device cuda:0
```

Use its best checkpoint for content-based dynamic routing. The router resizes a
separate copy to 224x224; the crowd-counting input keeps its original size.

```bash
python test.py \
  --model-name swin_t_trans \
  --router-mode classifier \
  --router-checkpoint model/day_night_router/RUN/best_model.pth \
  --data-root /home/mmslab-1080/Desktop/img2img-turbo/SHA \
  --domains mix --split val \
  --dora1-checkpoint /path/to/dora1/best_model.pth \
  --output-csv classifier_router_summary.csv \
  --routing-csv classifier_router_details.csv
```

The routing CSV includes the filename-derived expected domain for evaluation,
the image-router prediction and confidence, the selected adapter, and the count
error. Runtime branch selection remains:

- predicted day -> baseline + DoRA1
- predicted night -> baseline + DoRA

Epoch `.tar` checkpoints contain stage, model name, optimizer, and both adapter
settings. Best `.pth` checkpoints contain model weights; supply the DoRA and
DoRA1 rank/alpha values when loading a parallel `.pth` checkpoint. The active
route is selected at runtime and is not stored as a learned parameter.


## Fine-tune the shared MAN modules

`--stage finetune` loads the best completed DoRA1 model, freezes the entire
Swin backbone (including its output norm), both DoRA branches, and the image
router. Only `feature_adapter`, the two-layer MAN `encoder` (including its
learnable region attention), and `reg_layer_0` are optimized. The frozen
backbone stays in evaluation mode; the trainable MAN modules use training mode.
`--stage all` now runs baseline -> DoRA -> DoRA1 -> fine-tune.

Fine-tuning defaults to `mix/train` and `mix/val`, Adam with LR `1e-7`, shared
`--weight-decay 1e-5`, and 50 epochs. It keeps the current Bayesian,
cosine-consistency, and count L1 losses (`--count-loss-weight 0.005` currently).
The model output stride is 16. The default fine-tune paths point to the local
`img2img-turbo/SHA/mix` dataset; override them for another installation.

```bash
python train.py --stage finetune \
  --dora1-checkpoint /path/to/dora1/best_model.pth \
  --finetune-train-dir /path/to/SHA/mix/train \
  --finetune-val-dir /path/to/SHA/mix/val \
  --router-checkpoint /path/to/router/best_model.pth \
  --model-name swin_t_trans \
  --dora-rank 12 --dora-alpha 12 \
  --dora1-rank 8 --dora1-alpha 8 \
  --finetune-lr 1e-7 --finetune-epochs 50
```

**Match rank/alpha to the source checkpoint.** The values above are the current
training defaults; older raw `.pth` weights may use 4/4 for both branches.
Metadata-bearing source checkpoints are checked against `--model-name` and
provide adapter settings when loading; the fine-tune settings must match.

The default `--router-mode classifier` runs the frozen router on a 224x224 copy
of each original full image, before random cropping or augmentation. Training
routes are cached once because the router is fixed. Day uses DoRA1; night uses
DoRA. Each batch is divided by route, with sample-weighted gradients accumulated
before one Adam step. Use `--router-mode filename` instead to select routes by
`night_` versus other filenames; this mode does not need a router checkpoint.

Validation runs once before any update as **epoch 0**, then after every training
epoch. TensorBoard contains mix, true-day, and true-night MAE/RMSE; true domains
come from filenames, independently of router predictions. Models are ranked by
mix `MAE + 2 * RMSE`; ties prefer earlier epochs. The run directory contains:

- Up to five `best_epoch_NNN.pth` files, with model and adapter metadata. Epoch 0
  can remain in the top five.
- `ranking.json`, sorted best first, with epoch, MAE, RMSE, score and filename.
- `last_checkpoint.tar`, containing the latest completed epoch, model, Adam
  state, ranking, configuration, and Python/NumPy/Torch/DataLoader RNG states.

Resume from `last_checkpoint.tar`, supplying the same data, router, loss, LR,
weight decay, model, batch, crop and seed settings used originally:

```bash
python train.py --stage finetune \
  --resume model/swin_t_trans/finetune/RUN/last_checkpoint.tar \
  --finetune-train-dir /path/to/SHA/mix/train \
  --finetune-val-dir /path/to/SHA/mix/val \
  --router-checkpoint /path/to/router/best_model.pth \
  --dora-rank 12 --dora-alpha 12 --dora1-rank 8 --dora1-alpha 8
```

Resume continues in the original run directory at the next epoch, without
repeating epoch 0. `--finetune-epochs` is the total target epoch and may be
increased. Image and annotation contents, router weights and loss implementation
are fingerprinted; incompatible settings or missing ranked weights cause an
error. Recovery is at epoch boundaries: an interrupted epoch is replayed.
Ranked weights and the latest checkpoint are saved with atomic replacement;
pruning happens after the latest checkpoint commits.

Compare the fine-tuned model with its original DoRA1 model on the same mix set:

```bash
python test.py \
  --finetune-checkpoint model/swin_t_trans/finetune/RUN/best_epoch_010.pth \
  --compare-before-after \
  --router-checkpoint /path/to/router/best_model.pth \
  --data-root /path/to/SHA --split val \
  --output-csv finetune_summary.csv --routing-csv finetune_routing.csv
```

Use `--router-mode filename` if that was the training route mode. The source
DoRA1 path is remembered; `--dora1-checkpoint` can supply its new location, but
its contents must match the original. Without `--compare-before-after`, only
the fine-tuned model is evaluated. This evaluation always uses `mix/<split>`;
it reports overall mix and filename-derived day/night metrics. The routing CSV
has one row per image per model (`before`/`after`), including true/predicted
domain, route, confidence, true/predicted count, and error. Fine-tune metadata
provides the model and adapter settings automatically. Router mode and classifier
weights must match training. `last_checkpoint.tar` is also loadable for testing.


## Citation
If you use this code for your research, please cite our paper:

```
@inproceedings{lin2022boosting,
  title={Boosting Crowd Counting via Multifaceted Attention},
  author={Lin, Hui and Ma, Zhiheng and Ji, Rongrong and Wang, Yaowei and Hong, Xiaopeng},
  booktitle={CVPR},
  year={2022}
}
```

## Night-only Feature Decomposition

研究目的：測試 Dual DoRA 已完成領域適應後，額外的特徵分解是否改善真實夜間計數。
此版本尚無真實資料訓練結果，不代表已驗證提升，也不保證 fine-tuning 後白天表現不變。

```text
Day:   image -> DoRA1 -> Swin feature adapter (512) -> bypass --------+
Night: image -> DoRA  -> Swin feature adapter (512) -> Common CBAM ---+-> shared MAN -> density head
FD paired training: normal and degraded images -> explicit DoRA route -> shared adapter
                    -> independent Common / Unique CBAM
                    -> Common -> frozen MAN/head -> counting losses
                    -> Common * Unique -> reconstruction KL against adapter features
```

實際 backbone 是 torchvision Swin-T／Swin-L，Dual DoRA 只改 Q/V；K 不變。
FD 位於 `models/swin_c_multibatch.py` 的 `feature_adapter` 與 `encoder` 之間。
不新增 head、不移植 VGG、不加入 residual gate、orthogonality 或 adaptive fusion。
模型原本的 `(density, consistency_features)` 輸出保持相容；僅顯式
`fd_training=True` 額外回傳分解特徵。一般推論完全不執行 Unique CBAM。

每個 CBAM 先做 CAM，再做 SAM。CAM 的 average/max global pooling 共用
`512 -> 32 -> 512` 兩層 1×1 無 bias Conv，中間 ReLU；相加後 sigmoid 乘回特徵。
SAM 把 channel average/max 串接，經無 bias 7×7 Conv 與 sigmoid 再乘回。
實際參數：CAM **32,768**、SAM **98**、單 CBAM **32,866**、雙 CBAM **65,732**。
`--fd-reduction-ratio`、`--fd-kernel-size` 可改設定，參數量會隨之改變。

實測 Swin-T、DoRA rank=12／DoRA1 rank=8 時：整體 **39,281,471** 參數；
FD stage 聯合更新 **10,997,445**（約 **27.9965%**）；fine-tuning 更新 **11,325,441**；
額外解凍 Common 時更新 **11,358,307**。Common-only／rec=0 的 FD stage 更新 **10,964,579**（其中 CBAM 為 **32,866**）。


| Stage | 更新參數 | 起點 |
|---|---|---|
| baseline | 原始 Swin、Feature Adapter、MAN、head 全部參數 | 原本 ImageNet 初始化流程 |
| dora | 夜間 DoRA Q/V direction + magnitude | baseline |
| dora1 | 日間 DoRA1 Q/V direction + magnitude | dora，保留夜間分支 |
| fd | Common、Unique CBAM、MAN encoder、regression head | dora1 |
| finetune | `feature_adapter.*`、`encoder.*`、`reg_layer_0.*` | fd，或保留原本 dora1 流程 |

Stage fd 將 Swin（含 patch/norm/MLP）、Dual DoRA、Feature Adapter 設為 frozen/eval，
FD、MAN encoder、regression head 為 train 並聯合更新；MAN 的 dropout 在訓練時啟用。
Router frozen/eval，且只用於 mixed validation，**不決定配對訓練路徑**。
計數 loss 更新 Common、MAN encoder 與 regression head；rec/con 不更新凍結的 Feature Adapter。
Feature Adapter 保持固定，讓 FD 的輸入與重建參考特徵維持固定表示。
由於 MAN/head 為日夜共用，即使 day bypass FD，FD stage 仍可能改變白天輸出。
Optimizer 僅含 `requires_grad=True` 參數；名稱、數量、比例寫入 log。
FD、MAN 與 head 共用現有 `--fd-lr`（預設 `1e-4`）；需要較保守更新時可降低此值。
當 reconstruction 權重為 0 時 Unique 額外凍結，避免 Adam weight decay 更新無監督的參數。
Common-only 不建立 Unique，必須獨立訓練。

Stage finetune 保留 mixed batch 按 route 樣本數比例加權，一個 batch 只 step 一次。
FD checkpoint 預設 day→DoRA1→bypass，night→DoRA→Common；FD frozen/eval。
`--finetune-unfreeze-fd` 僅額外解凍 Common；Unique 永遠不參與此階段。
共用 adapter/MAN/head 的更新仍可能影響白天輸出。

### 配對資料與 loss

`datasets/fd_crowd.py` 重用原本 Crowd 的一次 resize/crop/flip、標註與 fractional targets，
保留其隨機 grayscale augmentation。預設在空間增強後從同一份未 Normalize 的 RGB tensor
產生低光照；指定 `--fd-paired-night-dir` 時改讀取現成配對夜晚圖片，跳過退化。
兩張最後各自 ImageNet Normalize。未使用配對參數時，原本 Crowd 行為不變。
`datasets/low_illumination_degrading.py` 實作 inverse tone mapping、inverse gamma、
RGB→camera color correction、inverse WB、truncated-normal illumination、shot/read noise、
quantization noise、WB、camera→RGB、gamma。範圍沿用官方參考，最終額外 clamp 到 `[0,1]`
並檢查有限值。Python/NumPy/Torch RNG 均由 seed 與 worker initialization 控制。
它不是單純乘亮度；不保證每個像素都比原影像暗，也不能消除合成與真實夜間的 domain gap。

- `--fd-route-mode same_night`（預設）：normal/low 都用 DoRA。
- `--fd-route-mode domain_specific`：normal 用 DoRA1，low 用 DoRA。
- 兩張都經過同一 Common/Unique。Per-forward route override 在例外時也還原；validation
  與 mixed fine-tuning 結束同樣還原 route，不留下 FD mode override。

```text
L_original(image) = L_bayesian + L_MAN_cosine + count_loss_weight * L_count_L1
L_density = L_original(normal) + L_original(low)
L_rec = KL(Fn, Fn_common * Fn_unique) + KL(Fl, Fl_common * Fl_unique)
L_con = KL(Fn_common, Fl_common)
L_total = L_density + fd_lambda_rec * L_rec + fd_lambda_con * L_con
P = softmax(GAP(F1) / T); Q = softmax(GAP(F2) / T)
KL(F1,F2) = T² * [KL(P || Q) + KL(Q || P)]  # batchmean, T=4
```

`losses/fd_loss.py` 用 float32 GAP/log_softmax，兩向分布均保留梯度。
原本 Bayesian／MAN cosine／count L1 定義未修改。Common 接收 density/rec/con，
Unique 僅透過 rec 接收梯度；MAN cosine 與 FD consistency 是不同 loss。
Log/TensorBoard 記錄 normal/low 各項 counting loss、count 加權值、原始及加權 rec/con、
total、LR、trainable count，以及 FD 前後 mean/std/absolute mean，便於檢查 gating 幅度與
lambda=1000 是否壓過 counting loss。這些超參數尚未調校。

### Validation、checkpoint 與相容性

FD 每個 epoch 都評估 day/night/mix **validation**。Day 固定 DoRA1+bypass；night 固定
DoRA+Common；mixed 使用 `--router-mode classifier` 或 `filename`，log 明確記錄模式。
Stage fd 強制指定夜間及 mixed validation 目錄，day 預設 `data-dir/val`；請勿傳入 test set。
Epoch 0 記錄 FD off 與隨機 FD 的三組指標。隨機 FD 只用於顯式診斷，**不列入已訓練權重排名**。
完成第一個 epoch 後，以真實 night `MAE + 2×RMSE` 保留 Top-5。

每個 run 使用獨立時間目錄；`best_epoch_*.pth` 包含完整 metadata，`last_checkpoint.tar`
另含 optimizer、ranking、Python/NumPy/Torch/CUDA/loader RNG。
Config schema v2 記錄可訓練模組 `fd/encoder/reg_layer_0`；舊版 FD-only optimizer checkpoint
不相容於新的訓練範圍，不能直接 resume，請從 DoRA1 checkpoint 建立新 run；舊模型權重仍可推論。
Resume 檢查資料內容、loss/code
指紋、超參數與 router digest，不允許悄悄更換實驗。請保留同 run 的排名權重檔。
FD metadata 包含架構 `parallel_cbam_v1`、reduction/kernel/common-only、trained、推論模式、route mode。
原本 baseline、DoRA、DoRA1、finetune 權重與既有 migration 路徑保留；舊 finetune 可繼續用於推論，
resume 仍受原有 config/code digest 一致性限制。新增 FD 時先嚴格載入舊模型，再建立 FD；
新 FD checkpoint 嚴格載入所有權重，不以 `strict=False` 掩蓋非預期 missing/unexpected keys。
FD 權重與 metadata 必須同時存在，兩組 DoRA 權重均保留。

| `test.py --fd-mode` | Day route (DoRA1) | Night route (DoRA) |
|---|---|---|
| off | bypass | bypass |
| night_only | bypass | Common |
| all | Common | Common |

未指定 mode 時，舊 checkpoint 使用 off，已訓練 FD 使用 checkpoint 儲存模式（本訓練預設 night_only）。
缺少 trained FD／權重／metadata 時，不能要求啟用隨機 FD。FD 的 `.pth` 必須保留 metadata，
不能只匯出裸 state_dict 後要求推論端猜測設定。

### 完整命令範例

以下命令供手動執行；實作與單元測試不會自動啟動完整 GPU training。
請改成自己的 dataset/checkpoint 路徑。Dataset 每個目錄包含 `.jpg` 與同名 `.npy`，
訓練標註沿用原本 `[x, y, nearest_distance]` 格式。此範例明確使用 Swin-T、rank 12/8、crop 256。
DoRA1 的既有預設 train 是 night/train，這裡也明確列出；若研究改用 day/train，需另行記錄。

```bash
conda activate MAN
DATA=/path/to/SHA
RUNS=/path/to/new_experiments
ROUTER=/path/to/day_night_router/best_model.pth
BASELINE=/path/to/baseline/RUN/best_model.pth
DORA=/path/to/dora/RUN/best_model.pth
DUAL=/path/to/dora1/RUN/best_model.pth
FD=/path/to/fd/RUN/best_epoch_001.pth
FINE=/path/to/finetune/RUN/best_epoch_001.pth

# Stage 1: baseline
python train.py --stage baseline --model-name swin_t_trans \
  --data-dir "$DATA/day" --save-dir "$RUNS" \
  --crop-size 256 --batch-size 4 --downsample-ratio 16 --count-loss-weight 0.005

# Stage 2: night DoRA
python train.py --stage dora --model-name swin_t_trans \
  --baseline-checkpoint "$BASELINE" --dora-train-dir "$DATA/night/train" \
  --dora-val-dir "$DATA/mix/val" --save-dir "$RUNS" \
  --dora-rank 12 --dora-alpha 12 --dora1-rank 8 --dora1-alpha 8 \
  --crop-size 256 --batch-size 4 --count-loss-weight 0.005

# Stage 3: DoRA1, preserving trained night DoRA
python train.py --stage dora1 --model-name swin_t_trans \
  --dora-checkpoint "$DORA" --dora1-train-dir "$DATA/night/train" \
  --dora1-val-dir "$DATA/day/val" --save-dir "$RUNS" \
  --dora-rank 12 --dora-alpha 12 --dora1-rank 8 --dora1-alpha 8 \
  --crop-size 256 --batch-size 4 --count-loss-weight 0.005

# Stage 4: jointly train FD + MAN + regression on paired data; fixed Swin/DoRA/feature adapter
python train.py --stage fd --fd-enabled --model-name swin_t_trans \
  --dora1-checkpoint "$DUAL" --data-dir "$DATA/day" \
  --fd-train-dir "$DATA/day/train" --fd-day-val-dir "$DATA/day/val" \
  --fd-night-val-dir "$DATA/night/val" --fd-mixed-val-dir "$DATA/mix/val" \
  --router-mode classifier --router-checkpoint "$ROUTER" --save-dir "$RUNS" \
  --dora-rank 12 --dora-alpha 12 --dora1-rank 8 --dora1-alpha 8 \
  --crop-size 256 --batch-size 4 --count-loss-weight 0.005 \
  --fd-reduction-ratio 16 --fd-kernel-size 7 --fd-temperature 4 \
  --fd-lambda-rec 1000 --fd-lambda-con 1000 --fd-route-mode same_night \
  --fd-lr 1e-4 --fd-weight-decay 1e-5 --fd-epochs 100

# Stage 5: shared modules, FD frozen; add --finetune-unfreeze-fd for Common only
python train.py --stage finetune --model-name swin_t_trans \
  --fd-checkpoint "$FD" --finetune-train-dir "$DATA/mix/train" \
  --finetune-val-dir "$DATA/mix/val" --router-mode classifier --router-checkpoint "$ROUTER" \
  --dora-rank 12 --dora-alpha 12 --dora1-rank 8 --dora1-alpha 8 \
  --crop-size 256 --batch-size 4 --finetune-lr 1e-7 --finetune-epochs 50 \
  --count-loss-weight 0.005 --save-dir "$RUNS"

# Original Stage 5 without FD remains available
python train.py --stage finetune --model-name swin_t_trans \
  --dora1-checkpoint "$DUAL" --finetune-train-dir "$DATA/mix/train" \
  --finetune-val-dir "$DATA/mix/val" --router-mode classifier --router-checkpoint "$ROUTER" \
  --dora-rank 12 --dora-alpha 12 --dora1-rank 8 --dora1-alpha 8 \
  --crop-size 256 --batch-size 4 --save-dir "$RUNS"

# All five stages; without --fd-enabled, --stage all keeps the original four-stage pipeline
python train.py --stage all --fd-enabled --model-name swin_t_trans \
  --data-dir "$DATA/day" --dora-train-dir "$DATA/night/train" --dora-val-dir "$DATA/mix/val" \
  --dora1-train-dir "$DATA/night/train" --dora1-val-dir "$DATA/day/val" \
  --fd-train-dir "$DATA/day/train" --fd-day-val-dir "$DATA/day/val" \
  --fd-night-val-dir "$DATA/night/val" --fd-mixed-val-dir "$DATA/mix/val" \
  --finetune-train-dir "$DATA/mix/train" --finetune-val-dir "$DATA/mix/val" \
  --router-mode classifier --router-checkpoint "$ROUTER" --save-dir "$RUNS" \
  --dora-rank 12 --dora-alpha 12 --dora1-rank 8 --dora1-alpha 8 --crop-size 256 --batch-size 4

# FD resume: keep data, loss, routing, batch/workers and seed identical to the original run
python train.py --stage fd --resume /path/to/fd/RUN/last_checkpoint.tar \
  --data-dir "$DATA/day" --fd-train-dir "$DATA/day/train" --fd-day-val-dir "$DATA/day/val" \
  --fd-night-val-dir "$DATA/night/val" --fd-mixed-val-dir "$DATA/mix/val" \
  --router-mode classifier --router-checkpoint "$ROUTER" \
  --dora-rank 12 --dora-alpha 12 --dora1-rank 8 --dora1-alpha 8 \
  --crop-size 256 --batch-size 4 --fd-epochs 200

# Baseline / existing Dual DoRA routed comparison (old weights: FD defaults off)
python test.py --dora1-checkpoint "$DUAL" --data-root "$DATA" --split val \
  --domains day night mix --router-mode classifier --router-checkpoint "$ROUTER" \
  --dora-rank 12 --dora-alpha 12 --dora1-rank 8 --dora1-alpha 8 \
  --output-csv dual_val.csv --routing-csv dual_val_routes.csv
python test.py --baseline-checkpoint "$BASELINE" --dora-checkpoint "$DORA" \
  --dora1-checkpoint "$DUAL" --router-mode fixed --dual-route dora1 --fd-mode off \
  --data-root "$DATA" --split val --domains day night mix \
  --dora-rank 12 --dora-alpha 12 --dora1-rank 8 --dora1-alpha 8 --output-csv baseline_dual_val.csv

# Day / night validation with explicit fixed routes
python test.py --fd-checkpoint "$FD" --data-root "$DATA" --split val --domains day \
  --router-mode fixed --dual-route dora1 --fd-mode night_only --output-csv fd_day_val.csv
python test.py --fd-checkpoint "$FD" --data-root "$DATA" --split val --domains night \
  --router-mode fixed --dual-route dora --fd-mode night_only --output-csv fd_night_val.csv

# Mixed classifier routing; each mode uses the SAME weights, measures inference routing only
for MODE in off night_only all; do
  python test.py --fd-checkpoint "$FD" --data-root "$DATA" --split val --domains day night mix \
    --router-mode classifier --router-checkpoint "$ROUTER" --fd-mode "$MODE" \
    --output-csv "fd_${MODE}_val.csv" --routing-csv "fd_${MODE}_val_routes.csv"
done

# Fine-tuned FD model; router must match fine-tune metadata
python test.py --finetune-checkpoint "$FINE" --data-root "$DATA" --split val \
  --router-mode classifier --router-checkpoint "$ROUTER" \
  --output-csv fine_val.csv --routing-csv fine_val_routes.csv

# Held-out test AFTER selecting a checkpoint with validation only
python test.py --fd-checkpoint "$FD" --data-root "$DATA" --split test --domains day night mix \
  --router-mode classifier --router-checkpoint "$ROUTER" --fd-mode night_only \
  --output-csv fd_test.csv --routing-csv fd_test_routes.csv

# CPU-capable unit/integration tests (no full GPU training)
python -m unittest discover -s tests -v
# This workspace's verified interpreter:
/home/mmslab-1080/anaconda3/envs/MAN/bin/python -m unittest discover -s tests -v
```

上述 `FD`／`FINE` 請使用各自 `ranking.json` 排名第一的 filename，不應固定假設 epoch 1 最佳。
所有 FD training 範例都可改 `--router-mode filename` 省略 router checkpoint；此模式仰賴命名
`night_` 前綴，並非 image classifier，必須在報告中標示。

### Ablation 與研究限制

| 實驗 | 執行設定 |
|---|---|
| A baseline | baseline checkpoint |
| B Dual DoRA | dora1 checkpoint，FD off |
| C FD all routes | 已訓練 FD，推論 `--fd-mode all` |
| D Night-only FD | 已訓練 FD，推論 `--fd-mode night_only` |
| E D + fine-tuning | Stage 5 的 FD checkpoint 流程 |
| F Common-only | Stage fd 新 run：`--fd-common-only --fd-lambda-rec 0 --fd-lambda-con 0` |
| G without reconstruction | Stage fd 新 run：`--fd-lambda-rec 0 --fd-lambda-con 1000` |
| H without consistency | Stage fd 新 run：`--fd-lambda-rec 1000 --fd-lambda-con 0` |
| Density-only dual CBAM | Stage fd 新 run：`--fd-lambda-rec 0 --fd-lambda-con 0`；Unique 凍結且不更新 |

F/G/H 必須分別從相同 DoRA1 checkpoint 重新訓練；不能藉推論開關替代訓練 ablation。
C/D 若用同一 checkpoint，只能說明推論 route 影響。控制 paired training 資料、seed、batch、
epoch／step 數、DoRA route mode、validation 與更新參數，記錄各組 day/night/mixed MAE、RMSE、
trainable count。可另規劃「同樣 paired data、不加 FD、只更新共用 adapter/MAN/head」的控制組，
以區分資料增強與 FD 效果；此額外控制組目前未提供專用 CLI，也未執行。

參考：[論文](https://doi.org/10.1016/j.patrec.2025.12.005)、
[官方程式](https://github.com/hustaia/Feature_Decomposition_Counting)。已核對官方
`models/CBAM.py`、`models/vgg_c.py`、`datasets/low_illumination_degrading.py`、`datasets/crowd.py`、
`losses/kl_loss.py`、`utils/regression_trainer_MAN.py`、`train_MAN.py`。
CBAM 方程與 KL 公式保持一致；退化沿用官方 camera matrices、參數範圍與矩陣正規化行為，
以獨立程式表達，額外加入 final clamp／finite 檢查，並未聲稱逐 RNG draw 與官方 bitwise 相同。
官方使用 VGG + 四層 MAN、end-to-end 更新；本專案使用 Swin + Dual DoRA + 原本兩層 MAN，
先聯合訓練 FD、MAN encoder 與 regression head，再可選 mixed fine-tuning，並保留原本 multibatch cosine 與 count L1。
Night-only、same_night、凍結策略、候選 LR／epochs 均是本專案實驗設計。
兩次 sigmoid gating 可能縮小特徵、改變 MAN 輸入分布；DoRA/FD 可能功能重疊；
雙 CBAM 與 KL 並不保證完全解耦。尚未驗證真實資料精度、長程穩定性、GPU throughput 或最佳超參數。

本次實作驗證（2026-12-04）：MAN 環境 CPU 執行 `python -m unittest discover -s tests -v`，
**44 項全部通過**（原有 27 項 + 新增 17 項），約 17 秒；`git diff --check` 及兩個 CLI 的
`--help` 檢查通過。包含真實 Swin-T 的 frozen-weight／gradient／routing／checkpoint 測試，
及小型模型的 paired training、精確 resume、FD→fine-tuning 與 inference CSV 整合測試。
`torch.cuda.is_available()` 為 False；未執行 GPU 測試、完整真實資料訓練、真實 day/night/mixed
精度評估、Swin-L runtime 或完整 A–H 實驗。單元測試裡的合成資料指標不是研究結果。


### 使用已生成的夜晚訓練圖片

若已經有與白天一一對應、尺寸及人物位置相同的夜晚圖片，Stage fd 可直接使用，
不再執行 physics degradation。於原本 Stage 4 命令加入：

```bash
--fd-train-dir /path/to/SHA/day/train \
--fd-paired-night-dir /path/to/SHA/night/train \
--fd-night-prefix night_
```

配對規則為 `night filename = prefix + normal filename`，例如
`day/train/IMG_1.jpg` → `night/train/night_IMG_1.jpg`。
若兩個資料夾檔名相同，使用 `--fd-night-prefix ''`。
這些 CLI 路徑須指向實際存在的資料夾；不會自動將拼錯的路徑替換成其他目錄。

讀取現成配對時，白天／夜晚在同一次 augmentation 呼叫內共享 resize、crop、flip、
原有隨機 grayscale，以及白天 `.npy` 的位置／fractional targets；不依排序猜配對，
也不需要另寫夜晚標註。初始化即檢查每張配對存在及尺寸一致，錯誤時中止，
不會靜默略過圖片或回退即時退化。Dataset 只讀圖片及標註，**不修改、新增或刪除資料集檔案**。
Checkpoint config 記錄 paired source、夜晚路徑、檔名前綴及夜晚圖片內容指紋，
resume 時若更換圖片內容或配對設定會拒絕繼續。

此模式使用使用者的生成夜晚圖片，與官方 physics-inspired 合成資料來源不同，
需在實驗紀錄中註明。Validation 仍由原本 day/night/mixed validation 參數指定，
生成夜晚 train 圖片不會自動成為 validation 資料。
