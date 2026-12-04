# Codex 實作指令：Night-only Feature Decomposition

## 1. 任務與研究背景

- Repository: https://github.com/Yulu0520/Swin-Transformer
- Base branch: `finetune_l1`
- 建議開發分支：`feature/night-fd`
- 參考論文：An Illumination-Robust Feature Decomposition Approach for Low-Light Crowd Counting
- Paper: https://doi.org/10.1016/j.patrec.2025.12.005
- Official code: https://github.com/hustaia/Feature_Decomposition_Counting

目標：在現有 Swin + Dual DoRA + MAN + Day-Night Router 架構中新增夜間專用 FD，驗證在 DoRA 已完成領域適應後，特徵分解能否進一步改善夜間計數，並盡可能維持白天表現。

請先檢查現有模型、Trainer、Dataset、Loss、Router、Checkpoint 和測試，並閱讀官方 `models/CBAM.py`、`models/vgg_c.py`、`datasets/low_illumination_degrading.py`、`datasets/crowd.py`、`losses/kl_loss.py`、`utils/regression_trainer_MAN.py`、`train_MAN.py`。先提出簡短 implementation plan，再實際修改及測試。若描述與現有程式碼不符，以實際程式碼為準並說明差異。

## 2. 模型架構

```text
Day:   Input → Router → Swin + DoRA1 → Feature Adapter → Bypass FD ─┐
                                                                   ├→ Shared MAN → Regression Head → Density Map
Night: Input → Router → Swin + DoRA  → Feature Adapter → Common CBAM┘
```

FD 插在 Feature Adapter 與 MAN 之間。保留原有 Q/K/V、Dual DoRA、共用 Feature Adapter、MAN、Regression Head、輸出格式及路由機制。不要新增獨立夜間 head 或移植 VGG backbone。

## 3. FD 模組

建議新增 `models/feature_decomposition.py`。依官方 CBAM 實作兩個平行、參數獨立、架構相同的 CBAM：

```text
F → Common CBAM → Fc → Density Decoder
  → Unique CBAM → Fu → Reconstruction Loss（僅訓練）
```

每個 CBAM 依序執行 CAM、SAM，維持 B×C×H×W。

- CAM：空間 global average/max pooling；共用兩層 1×1 Conv MLP（C → C//16 → C），中間 ReLU；兩路相加、sigmoid、乘回輸入。Conv 無 bias。
- SAM：沿 channel average/max pooling，concat 後 7×7 Conv（2→1，padding=3，無 bias），sigmoid、乘回 CAM 輸出。
- C=512 時預期 CAM 32,768、SAM 98、單 CBAM 32,866、雙 CBAM 65,732 個參數；以實際模型確認。
- 推論只執行 Common CBAM，不執行 Unique CBAM。
- 第一版不加入 residual gate、orthogonality、decorrelation、contrastive loss 或 adaptive fusion。

## 4. 五階段訓練

| Stage | 更新參數 | 載入來源 |
|---|---|---|
| baseline | 原始模型全部參數 | 原本流程 |
| dora | DoRA | baseline checkpoint |
| dora1 | DoRA1 | dora checkpoint |
| fd | Common/Unique CBAM | dora1 checkpoint |
| finetune | Feature Adapter、MAN Encoder、Regression Head | fd checkpoint（亦保留舊流程） |

新增 `--stage fd`，建議 `utils/fd_trainer.py`，重用現有框架。Stage 4 凍結 Swin 全部參數（含 patch embedding/merging、attention、MLP、norm）、兩組 DoRA、Feature Adapter、MAN、Regression Head、Router。Optimizer 僅包含 FD 的 requires_grad=True 參數。凍結模組保持 eval；FD 為 train。不可用 no_grad 包住 FD 後的 MAN/head，否則 density loss 無法回傳 FD 梯度。列印可訓練參數名稱、數量及比例。

## 5. 配對資料

新增 FD 專用 Dataset 或選用模式，保留既有 Dataset 行為。從有標註的正常光照影像生成同場景合成低光照影像，回傳 normal_image、low_light_image、points、targets 及既有 Trainer 所需資訊。

兩張影像共用 resize、crop、flip、位置標註及 fractional targets；先完成空間增強，再對未 Normalize 的 RGB tensor 執行官方 physics-inspired degradation，最後分別 ImageNet Normalize。

退化流程依官方程式：inverse tone mapping、inverse gamma、inverse color correction、inverse white balance、illumination degradation、shot/read/quantization noise、重新 white balance/color correction/gamma。不要用單純亮度乘法替代。檢查輸出有限值、合法範圍及可重現性。

## 6. FD 訓練路由

訓練時正常與合成低光照影像皆經過同一組 FD（即使推論只在夜間啟用）。Trainer 明確控制路由，不使用 Router 分類決定 FD 訓練路徑。

- `--fd-route-mode same_night`（預設）：normal → DoRA；low → DoRA。
- `--fd-route-mode domain_specific`：normal → DoRA1；low → DoRA。

兩者均使用凍結的 backbone、adapter 與共用 FD。same_night 是為了減少不同 DoRA 權重造成的額外分布差異，屬本專案實驗設計，非原論文方法。避免 route/FD 狀態在 forward、batch、validation 間殘留。

## 7. Loss Function

保留原有 loss 定義，不修改 Bayesian Loss、MAN cosine consistency 或 count L1：

```text
L_original = L_bayesian + L_MAN_cosine + count_loss_weight * L_count_L1
L_density = L_original(normal) + L_original(low)
L_rec = KL(Fn, Fn_common * Fn_unique) + KL(Fl, Fl_common * Fl_unique)
L_fd_consistency = KL(Fn_common, Fl_common)
L_total = L_density + lambda_rec * L_rec + lambda_con * L_fd_consistency
```

Fn、Fl 為 FD 前特徵；`*` 為 Hadamard product。兩張影像共用 GT。注意 MAN cosine 與 FD consistency 不同。Unique 只透過 reconstruction loss 接收梯度。

新增 `losses/fd_loss.py`，依官方 `losses/kl_loss.py`：

```text
P = softmax(GAP(F1) / T)
Q = softmax(GAP(F2) / T)
KL = T² * (KL(P || Q) + KL(Q || P))
```

GAP 將 B×C×H×W 轉為 B×C；KL 對 batch 正規化（batchmean），使用 log_softmax 與正確的 F.kl_div 參數順序。預設 T=4；保留雙向梯度，不任意 detach FD 輸出，避免 NaN/Inf。可用 float32 計算 KL 以提升穩定性。

## 8. CLI 與初始超參數

以下為建議名稱，配合現有 CLI 慣例調整：

```text
--stage fd
--fd-enabled
--fd-reduction-ratio 16
--fd-kernel-size 7
--fd-temperature 4.0
--fd-lambda-rec 1000
--fd-lambda-con 1000
--fd-route-mode same_night
--fd-lr 1e-4
--fd-weight-decay 1e-5
--fd-epochs 100
```

Batch size、crop size、其他設定沿用現有專案。lambda=1000 參考官方 MAN 程式預設；lr、epochs、routing 為候選初始設定，未驗證最佳性。

Log 記錄 total loss、normal/low 各自 Bayesian、MAN cosine、count L1、rec/con 原始值及加權值、LR、可訓練參數量。注意加權 FD loss 是否壓過 density loss。

## 9. Validation 與 Checkpoint Selection

Stage 4 主要使用真實夜間 validation，固定 Night DoRA + Common CBAM，不需要配對影像或 FD loss。另記錄 day/night/mixed MAE、RMSE；day 繞過 FD，mixed 清楚記錄使用固定 domain 或 classifier routing。

Epoch 0 分別記錄原模型 FD off 與 FD 隨機初始化的表現。以 Night MAE + 2×RMSE 選擇 Top-5 checkpoint，優先重用現有 ranking。不要用 test set 選模型。

## 10. Stage 5 Fine-tuning

載入 Stage 4 checkpoint，保留原本 mixed routed batch training，按各 route 樣本比例加權 loss，整個 batch optimizer.step 一次。

- Day：DoRA1 → bypass FD。
- Night：DoRA → Common CBAM。
- 預設只更新 `feature_adapter.*`、`encoder.*`、`reg_layer_0.*`。
- 凍結 Swin、DoRA、DoRA1、FD、Router。
- 使用原有 counting loss；未配對 mixed dataset 不計算 FD rec/con。
- 可選 `--finetune-unfreeze-fd`，僅額外更新 Common CBAM，不更新 Unique CBAM，預設關閉。

保留原本未使用 FD 的 fine-tuning 流程。共用模組更新仍可能改變白天輸出，不能保證白天表現不變。

## 11. Checkpoint 相容性

支援舊 baseline、DoRA、DoRA1、finetune checkpoint，以及新 FD、finetune checkpoint。保留兩組 adapter 權重及既有 migration。只允許預期 FD missing keys；不得以 strict=False 靜默忽略所有問題。非預期 missing/unexpected keys 應明確報錯或按既有 migration 處理。儲存 FD config、啟用狀態、架構及 route mode；正確還原。不得覆蓋既有成果。

## 12. Inference

修改 `test.py`，保留固定 route 與 classifier routing：

| `--fd-mode` | Day | Night |
|---|---|---|
| off | bypass | bypass |
| night_only | bypass | Common CBAM |
| all | Common CBAM | Common CBAM |

舊 checkpoint 預設 off；含已訓練 FD 的新 checkpoint 預設 night_only。缺少 FD 權重時不得靜默啟用隨機 FD，應明確報錯。Unique CBAM 不參與推論。

## 13. Ablation Study

支援以下實驗，盡可能控制訓練資料、更新步數、評估資料及其他設定一致：

| 實驗 | 設定 |
|---|---|
| A | Baseline |
| B | Existing Dual DoRA |
| C | Dual DoRA + FD all routes |
| D | Dual DoRA + Night-only FD |
| E | D + Fine-tuning |
| F | Dual DoRA + Common-only CBAM，配對資料與 density loss 相同 |
| G | Dual DoRA + FD，lambda_rec=0 |
| H | Dual DoRA + FD，lambda_con=0 |

支援兩個 lambda 都為 0 的 density-only 設定。Common-only 應獨立訓練，而非只在推論關閉 Unique。不同 loss 設定需重新訓練；同 checkpoint 切換 off/night_only/all 僅能比較推論路由影響。記錄 day/night/mixed MAE、RMSE、可訓練參數量。建議另加相同配對資料但不使用 FD 的對照，以區分資料增強與 FD 效果；明確說明該對照更新哪些參數。

## 14. Unit Tests

建議新增 `tests/test_feature_decomposition.py`、`tests/test_fd_loss.py`、`tests/test_fd_training.py`、`tests/test_fd_routing.py`，以及必要 dataset/checkpoint 測試。

- [ ] Common/Unique shape 正確、參數獨立、參數量正確、不同 batch size 可 forward。
- [ ] KL 相同特徵接近零、有限值、雙向梯度正確。
- [ ] Common 接收 density/rec/con 梯度；Unique 僅接收 rec 梯度。
- [ ] Stage 4 只有 FD trainable；optimizer step 前後 frozen 權重完全相同。
- [ ] Density 梯度可穿過 frozen MAN/head 回到 FD。
- [ ] Stage 5 trainable prefixes 正確。
- [ ] off/night_only/all 路由正確；推論不執行 Unique。
- [ ] FD off 與原模型輸出一致；Stage 4 後 day bypass 輸出一致（eval、相同輸入及路由）。
- [ ] 不同 forward 間 route/FD 狀態不殘留。
- [ ] 配對資料 shape、空間增強、標註一致；退化先於 normalization。
- [ ] 舊 checkpoint 載入、新 checkpoint roundtrip、兩組 DoRA 權重保留。

執行新增與既有測試。缺少 GPU、資料或依賴時至少執行可行 CPU tests，列出未執行項目及原因，不得聲稱未執行測試通過。

## 15. README 與交付

更新 README，包含研究目的、原論文差異、架構、五階段訓練、凍結規則、loss、配對資料、路由、checkpoint 順序、參數量及 ablation。提供與實際 CLI 一致的完整 baseline/dora/dora1/fd/finetune、day/night/mixed test、off/night_only/all test 及 unit test 指令。

最終以繁體中文回報：修改及新增檔案、FD 架構與插入位置、各階段更新/凍結參數、loss 計算、配對資料、routing、實際參數量、checkpoint 相容性、完整執行指令、測試實際結果、未驗證事項與風險、與原論文差異。

## 16. 開發限制與研究風險

- 不覆蓋使用者未提交修改，不刪除既有成果，不進行無關重構，不自動啟動完整 GPU training。
- 保留 FD off 時的原始行為，採最小且可驗證的修改。
- 原論文為 end-to-end training；本設計只訓練 FD，並非原論文已驗證的方法。
- 標準 CBAM 的兩次 sigmoid gating 可能縮小特徵幅度，造成 frozen MAN 的輸入分布改變。記錄 FD 前後特徵統計及 epoch 0 表現，不要在第一版自行加入 residual 或改寫 CBAM。
- 合成低光照與真實夜間可能有 domain gap；DoRA 與 FD 可能功能重疊；雙 CBAM 不保證完全解耦。
- Night-only FD、same_night routing、初始超參數及凍結策略均為待驗證的研究設計，不得宣稱已證實提升。
