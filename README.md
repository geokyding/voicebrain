# VoiceForge - 可扩展语音生成框架

> 集语音克隆 (TTS)、说话人识别、语音转换于一体的 PyTorch 框架，支持中英双语。

---

## 目录

- [1. 项目简介与架构总览](#1-项目简介与架构总览)
- [2. 环境安装](#2-环境安装)
- [3. 数据准备](#3-数据准备)
  - [3.1 数据采集指南](#31-数据采集指南)
  - [3.2 数据清洗](#32-数据清洗)
  - [3.3 数据集制作](#33-数据集制作)
- [4. 模型训练](#4-模型训练)
  - [4.1 阶段一：说话人编码器](#41-阶段一说话人编码器训练)
  - [4.2 阶段二A：TTS 模型 (VITS)](#42-阶段二atts-模型训练-vits)
  - [4.3 阶段二B：说话人识别 (ECAPA-TDNN)](#43-阶段二b说话人识别训练-ecapa-tdnn)
  - [4.4 阶段三：语音转换](#44-阶段三语音转换训练)
  - [4.5 (可选) 独立声码器](#45-可选-独立声码器训练)
- [5. 模型调优与评估](#5-模型调优与评估)
- [6. 推理使用](#6-推理使用)
- [7. 部署上线](#7-部署上线)
- [8. 配置参考](#8-配置参考)
- [9. 项目结构](#9-项目结构)

---

## 1. 项目简介与架构总览

VoiceForge 是一个模块化、可扩展的语音生成框架，提供三大核心能力：

| 能力 | 模型 | 说明 |
|---|---|---|
| **语音克隆 (TTS)** | VITS / FastSpeech2 | 输入文本 + 参考音频，输出带目标音色的语音 |
| **说话人识别** | ECAPA-TDNN + AAM-Softmax | 声纹提取、身份验证、身份辨识 |
| **语音转换 (VC)** | AutoVC / VITS-VC | 保留语义内容，替换说话人音色 |

### 技术架构

```
                        +-----------------------+
                        |    TextFrontend       |
                        | (中英双语 G2P)         |
                        +----------+------------+
                                   |
                                   v
+-------------------+    +---------+---------+    +-------------------+
|  Speaker Encoder  |    |    TTS Model      |    |  Speaker Recog.   |
|  (GE2E / ECAPA)   |--->|  (VITS / FS2)     |    |  (ECAPA-TDNN +    |
|  256D embedding   |    |  text -> waveform  |    |   AAM-Softmax)    |
+--------+----------+    +---------+---------+    +-------------------+
         |                         |
         v                         v
+--------+----------+    +---------+---------+
|  Voice Conversion |    |     Vocoder       |
|  (AutoVC/VITS-VC) |    |    (HiFi-GAN)     |
|  mel -> mel/wav   |    |    mel -> wav      |
+-------------------+    +-------------------+
         |                         |
         +------------+------------+
                      v
              +-------+-------+
              |   Pipeline    |
              | (统一推理 API) |
              +---------------+
```

### 多阶段训练策略

```
阶段一                   阶段二                     阶段三
Speaker Encoder   -->   TTS (VITS)            -->   Voice Conversion
(GE2E Loss)             Speaker Recognition         (需要 Speaker Encoder)
                        (可并行训练)
```

---

## 2. 环境安装

### 系统要求

- Python >= 3.9
- PyTorch >= 2.0 (建议 CUDA 版本)
- 显存 >= 8GB (训练 VITS 建议 >= 16GB)
- 磁盘空间 >= 50GB (含数据集)

### 安装步骤

```bash
# 1. 克隆项目
git clone <your-repo-url> voiceforge
cd voiceforge

# 2. (推荐) 创建虚拟环境
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 3. 安装 PyTorch (根据你的 CUDA 版本选择)
# CUDA 12.x:
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
# CPU only:
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# 4. 安装 VoiceForge
pip install -e ".[dev]"        # 开发模式 (含 pytest, ruff)
# 或
pip install -e ".[demo]"      # 含 Gradio demo
# 或
pip install -e ".[export]"    # 含 ONNX 导出
```

### 验证安装

```bash
# 验证基础依赖
python -c "import voiceforge; print(voiceforge.__version__)"
# 输出: 0.1.0

# 验证 PyTorch GPU
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"

# 运行测试套件
pytest tests/ -v
```

---

## 3. 数据准备

### 3.1 数据采集指南

#### 录音要求

| 参数 | 推荐值 | 说明 |
|---|---|---|
| 采样率 | >= 22050 Hz | 框架统一重采样到 22050 Hz |
| 位深 | 16-bit 或 24-bit | PCM 格式 |
| 声道 | 单声道 (mono) | 立体声会自动转换 |
| 格式 | WAV / FLAC / MP3 | 推荐无损 WAV |
| 环境 | 安静、无回声 | SNR > 20dB |
| 单条时长 | 2~15 秒 | 过短缺信息，过长显存溢出 |

#### 公开数据集推荐

**中文：**

| 数据集 | 规模 | 说话人数 | 适用任务 |
|---|---|---|---|
| AISHELL-1 | 178h | 400 | 说话人识别 / 编码器预训练 |
| AISHELL-3 | 85h | 218 | 多说话人 TTS |
| BZNSYTH (标贝) | 12h | 1 (女声) | 单说话人 TTS |
| DiDiSpeech | 800h | 6000 | 说话人识别 |

**英文：**

| 数据集 | 规模 | 说话人数 | 适用任务 |
|---|---|---|---|
| LibriTTS | 585h | 2456 | 多说话人 TTS |
| VCTK | 44h | 110 | 语音转换 / TTS |
| LJSpeech | 24h | 1 (女声) | 单说话人 TTS |
| VoxCeleb1/2 | 2000h+ | 7000+ | 说话人识别 |

#### 数据量建议

| 任务 | 最低数据量 | 推荐数据量 |
|---|---|---|
| 单说话人 TTS | 1~2 小时 | 5~10 小时 |
| 多说话人 TTS | 每人 20 分钟 × 10+ 人 | 每人 1h × 50+ 人 |
| 说话人编码器 | 50h / 100+ 说话人 | 500h+ / 1000+ 说话人 |
| 说话人识别 | 100h / 500+ 说话人 | 1000h+ / 5000+ 说话人 |
| 语音转换 | 每人 30 分钟 × 2+ 人 | 每人 2h × 10+ 人 |

### 3.2 数据清洗

#### 第一步：整理目录结构

将原始音频按说话人组织到子目录中，每个子目录名即为说话人 ID：

```
data/raw/
  speaker_001/
    001_0001.wav
    001_0002.wav
    ...
  speaker_002/
    002_0001.wav
    002_0002.wav
    ...
```

#### 第二步：音频质量检查

```python
import soundfile as sf
from pathlib import Path

audio_dir = Path("data/raw")
bad_files = []

for wav_path in audio_dir.rglob("*.wav"):
    try:
        data, sr = sf.read(wav_path)
        duration = len(data) / sr
        # 过滤过短或过长的音频
        if duration < 1.0 or duration > 20.0:
            bad_files.append((wav_path, f"duration={duration:.1f}s"))
        # 检查是否静音 (能量过低)
        if (data ** 2).mean() ** 0.5 < 0.001:
            bad_files.append((wav_path, "silence"))
    except Exception as e:
        bad_files.append((wav_path, str(e)))

for f, reason in bad_files:
    print(f"[BAD] {f}: {reason}")
```

#### 第三步：静音裁剪

使用框架内置的 VAD 工具去除首尾静音：

```python
from voiceforge.audio.processor import AudioProcessor
from voiceforge.audio.io import load_wav, save_wav

processor = AudioProcessor(sample_rate=22050)

for wav_path in Path("data/raw").rglob("*.wav"):
    data, sr = load_wav(str(wav_path), sr=22050)
    import torch
    wav_tensor = torch.from_numpy(data)
    trimmed = processor.trim_silence(wav_tensor, threshold_db=30)
    save_wav(trimmed.numpy(), str(wav_path), sr=22050)  # 原地覆盖
```

#### 第四步：数据增强 (可选，适用于说话人识别)

```python
from voiceforge.audio.augment import add_noise, speed_perturb, random_gain

# 速度扰动 (0.9x ~ 1.1x)
augmented = speed_perturb(wav_tensor, sample_rate=22050, speed_factor=0.9)

# 随机增益
augmented = random_gain(wav_tensor, min_gain_db=-6, max_gain_db=3)

# 添加噪声
noise = torch.randn_like(wav_tensor) * 0.005
augmented = add_noise(wav_tensor, noise, snr_db=20)
```

### 3.3 数据集制作

#### 第一步：准备文本标注

为 TTS 训练准备文本标注文件，每行一条：

```
# data/raw/transcripts.txt (制表符或竖线分隔)
speaker_001/001_0001.wav|今天天气真不错
speaker_001/001_0002.wav|我们一起去公园散步吧
speaker_002/002_0001.wav|Hello, welcome to VoiceForge.
```

#### 第二步：运行预处理

```bash
python scripts/preprocess.py \
  --audio-dir data/raw \
  --output-dir data/processed \
  --sample-rate 22050 \
  --n-mels 80
```

该命令会：
1. 递归扫描 `data/raw/` 下所有音频文件
2. 按说话人提取 mel 频谱特征 (`.npy` 文件)
3. 生成 `data/processed/filelist.txt` (格式: `audio_path||speaker_id`)
4. 生成 `data/processed/speaker_map.json` (说话人名称到 ID 的映射)

#### 第三步：制作 Filelist

VoiceForge 使用竖线分隔的 filelist 格式，不同任务要求不同字段：

**TTS filelist** (`data/filelists/train.txt`)：
```
/abs/path/to/001_0001.wav|今天天气真不错|0
/abs/path/to/001_0002.wav|我们一起去公园散步吧|0
/abs/path/to/002_0001.wav|Hello welcome to VoiceForge|1
```
格式：`音频路径|文本|说话人ID`

**说话人识别 filelist** (`data/filelists/speaker_train.txt`)：
```
/abs/path/to/001_0001.wav||0
/abs/path/to/001_0002.wav||0
/abs/path/to/002_0001.wav||1
```
格式：`音频路径||说话人ID` (文本字段留空)

**语音转换 filelist** (`data/filelists/vc_train.txt`)：
```
/abs/path/to/001_0001.wav||0
/abs/path/to/002_0001.wav||1
```
格式同说话人识别。

#### 第四步：划分训练/验证集

```python
import random
from pathlib import Path

lines = Path("data/processed/filelist.txt").read_text(encoding="utf-8").strip().split("\n")
random.seed(42)
random.shuffle(lines)

split = int(len(lines) * 0.95)  # 95% 训练，5% 验证
train_lines = lines[:split]
val_lines = lines[split:]

Path("data/filelists").mkdir(parents=True, exist_ok=True)
Path("data/filelists/train.txt").write_text("\n".join(train_lines), encoding="utf-8")
Path("data/filelists/val.txt").write_text("\n".join(val_lines), encoding="utf-8")

print(f"Train: {len(train_lines)}, Val: {len(val_lines)}")
```

#### 最终数据目录结构

```
data/
  raw/                          # 原始音频 (按说话人分目录)
    speaker_001/
    speaker_002/
  processed/                    # 预处理后的特征
    speaker_001/*.npy           # mel 频谱
    speaker_002/*.npy
    filelist.txt
    speaker_map.json
  filelists/                    # 训练用 filelist
    train.txt                   # TTS 训练集
    val.txt                     # TTS 验证集
    speaker_train.txt           # 说话人训练集
    speaker_val.txt             # 说话人验证集
    vc_train.txt                # 语音转换训练集
    vc_val.txt                  # 语音转换验证集
```

---

## 4. 模型训练

### 训练顺序总览

```
  +-----------------------+
  |  阶段一：Speaker Encoder  |  <-- 最先训练，其他模型依赖它
  |  (GE2E, ~50K steps)  |
  +-----------+-----------+
              |
     +--------+--------+
     |                  |
     v                  v
+----+------+    +------+------+
| 阶段二A    |    | 阶段二B      |   <-- 可并行训练
| TTS(VITS) |    | Speaker     |
| ~800K     |    | Recognition |
| steps     |    | ~200K steps |
+----+------+    +-------------+
     |
     v
+----+------+
| 阶段三     |   <-- 依赖 Speaker Encoder
| Voice     |
| Conversion|
| ~200K     |
+----+------+
```

### 通用训练操作

**TensorBoard 监控** (在训练期间开另一个终端)：

```bash
tensorboard --logdir logs/ --port 6006
```

**从检查点恢复训练**：

所有训练脚本自动检测 `checkpoints/` 下的最新检查点并恢复。也可手动指定：

```bash
python scripts/train_tts.py --config configs/tts/vits_base.yaml \
  training.resume_checkpoint=checkpoints/vits_step_100000.pt
```

**多 GPU 训练** (DDP)：

```bash
# 2 GPU
torchrun --nproc_per_node=2 scripts/train_tts.py \
  --config configs/tts/vits_base.yaml

# 4 GPU
torchrun --nproc_per_node=4 scripts/train_tts.py \
  --config configs/tts/vits_base.yaml \
  training.batch_size=8
```

### 4.1 阶段一：说话人编码器训练

说话人编码器是整个系统的基石。它将任意长度的语音映射为固定维度的说话人嵌入向量 (256D)，供下游 TTS、VC 模型使用。

```bash
python scripts/train_speaker_encoder.py \
  --config configs/base.yaml \
  training.num_speakers_per_batch=64 \
  training.num_utts_per_speaker=10 \
  training.max_steps=50000 \
  training.learning_rate=1e-4
```

**关键参数说明：**

| 参数 | 默认值 | 说明 |
|---|---|---|
| `num_speakers_per_batch` | 64 | 每批包含的说话人数 (N) |
| `num_utts_per_speaker` | 10 | 每个说话人的语音条数 (M) |
| `learning_rate` | 1e-4 | 学习率 |
| `max_steps` | 50000 | 总训练步数 |

**原理简述：** GE2E Loss 构建 N x M 的相似度矩阵，最大化同一说话人不同语句间的相似度，最小化不同说话人的相似度。batch 越大 (N 越大)，学到的区分度越好。

**监控指标：**
- `ge2e_loss`：应持续下降，最终稳定在 0.01~0.1
- `eer` (等错误率)：应持续下降，目标 < 5%

**收敛判断：** loss 在连续 5000 步内波动 < 5%，或 EER < 5%。

**输出：** `checkpoints/speaker_encoder_step_XXXXX.pt`

### 4.2 阶段二A：TTS 模型训练 (VITS)

VITS 是一个端到端的条件 VAE + 归一化流 + GAN 模型，直接从文本生成波形，无需单独的声码器。

```bash
python scripts/train_tts.py \
  --config configs/tts/vits_base.yaml \
  training.batch_size=16 \
  training.max_steps=800000 \
  speaker_encoder.checkpoint=checkpoints/speaker_encoder_step_50000.pt
```

**关键参数说明：**

| 参数 | 默认值 | 说明 |
|---|---|---|
| `training.batch_size` | 16 | 训练批大小 (16GB 显存建议 16) |
| `training.learning_rate` | 2e-4 | 生成器学习率 |
| `training.disc_learning_rate` | 2e-4 | 判别器学习率 |
| `training.lr_decay` | 0.999875 | 指数衰减系数 |
| `training.segment_size` | 8192 | 训练音频段长度 (采样点) |
| `training.c_mel` | 45.0 | mel 重建损失权重 |
| `training.c_kl` | 1.0 | KL 散度损失权重 |
| `model.n_speakers` | 0 | 说话人数 (0=使用 speaker encoder) |
| `model.use_speaker_encoder` | true | 使用预训练说话人编码器 |

**GAN 训练注意事项：**

1. **G/D 平衡**：观察生成器和判别器的 loss，若判别器 loss 快速降为 0，说明判别器太强，可降低 `disc_learning_rate`
2. **初期不稳定是正常的**：前 10K~50K 步音质可能很差，持续训练即可
3. **显存不足**：减小 `batch_size` 或 `segment_size`，开启混合精度 (`training.mixed_precision=true`，默认已开启)

**TensorBoard 监控重点：**

| 指标 | 正常范围 | 异常情况 |
|---|---|---|
| `loss/g/total` | 持续下降 | 持续上升 = 训练崩溃 |
| `loss/d/total` | 0.5~3.0 波动 | 趋近 0 = D 太强 |
| `loss/g/mel` | 持续下降到 < 0.5 | 不降 = 学不到频谱 |
| `loss/g/kl` | 0.5~5.0 | > 10 = KL 崩溃 |

**里程碑参考：**

| 步数 | 预期效果 |
|---|---|
| 50K | 能生成含噪语音，基本可辨识内容 |
| 200K | 音质明显改善，发音基本准确 |
| 500K | 接近自然语音质量 |
| 800K | 充分训练，稳定产出高质量语音 |

### 4.3 阶段二B：说话人识别训练 (ECAPA-TDNN)

该模型用于说话人身份验证 (两段语音是否同一人) 和身份辨识 (这段语音是谁说的)。可与 TTS 并行训练。

```bash
python scripts/train_speaker_recognition.py \
  --config configs/speaker/ecapa_tdnn.yaml \
  model.n_classes=218 \
  training.batch_size=128 \
  training.max_steps=200000
```

**关键参数说明：**

| 参数 | 默认值 | 说明 |
|---|---|---|
| `model.n_classes` | 7000 | 训练集说话人总数 (**必须根据数据修改**) |
| `model.channels` | 1024 | 模型通道数 |
| `model.embedding_dim` | 192 | 说话人嵌入维度 |
| `model.aam_margin` | 0.2 | AAM-Softmax 角度间距 |
| `model.aam_scale` | 30 | AAM-Softmax 缩放因子 |
| `training.min_num_frames` | 200 | 最短 mel 帧数 (~2.3s) |
| `training.max_num_frames` | 400 | 最长 mel 帧数 (~4.6s) |

**AAM-Softmax 调参建议：**
- `margin`：增大 (如 0.3) 可增强区分度，但训练更难收敛
- `scale`：增大 (如 40) 让模型更"自信"，但可能过拟合
- 说话人少 (< 100 人)：margin=0.1, scale=20
- 说话人多 (> 1000 人)：margin=0.2~0.3, scale=30

**评估指标：**
- **EER (等错误率)**：越低越好，目标 < 3%
- **Top-1 准确率**：分类准确率，目标 > 95%

```bash
# 运行评估
python tools/evaluate.py \
  --model-dir checkpoints/ \
  --test-filelist data/filelists/speaker_val.txt \
  --task speaker_verification
```

### 4.4 阶段三：语音转换训练

将一个人的语音转换为另一个人的音色，同时保留语义内容。

#### 方案选择

| 方案 | 优点 | 缺点 | 适用场景 |
|---|---|---|---|
| **AutoVC** | 稳定、易训练 | 需要单独声码器、质量略逊 | 快速验证、研究 |
| **VITS-VC** | 端到端、质量高 | 训练更难、需要预训练 VITS | 生产部署 |

#### AutoVC 训练

```bash
python scripts/train_vc.py \
  --config configs/vc/autovc.yaml \
  training.batch_size=4 \
  training.max_steps=200000 \
  speaker_encoder.checkpoint=checkpoints/speaker_encoder_step_50000.pt
```

#### VITS-VC 训练

VITS-VC 可以从预训练的 VITS 模型初始化，复用后验编码器、归一化流和解码器：

```bash
python scripts/train_vc.py \
  --config configs/vc/autovc.yaml \
  model.name=vits_vc \
  training.batch_size=4 \
  training.pretrained_vits=checkpoints/vits_step_800000.pt \
  speaker_encoder.checkpoint=checkpoints/speaker_encoder_step_50000.pt
```

**关键参数：**

| 参数 | 说明 |
|---|---|
| `model.freq_downsample` | 时域下采样倍数 (AutoVC 信息瓶颈) |
| `training.lambda_recon` | 重建损失权重 |
| `data.segment_len` | mel 帧段长度 (默认 128) |

### 4.5 (可选) 独立声码器训练

VITS 内置 HiFi-GAN 解码器，无需单独声码器。但如果使用 FastSpeech2 或 AutoVC (输出 mel)，则需要独立训练声码器。

```bash
python scripts/train_vocoder.py \
  --config configs/vocoder/hifigan_v1.yaml \
  training.batch_size=16 \
  training.max_steps=500000
```

**关键参数：**

| 参数 | 默认值 | 说明 |
|---|---|---|
| `model.upsample_rates` | [8,8,2,2] | 总上采样倍数 = 256 (等于 hop_length) |
| `training.lambda_feat_match` | 10.0 | 特征匹配损失权重 |
| `training.lambda_mel` | 45.0 | mel 重建损失权重 |

---

## 5. 模型调优与评估

### 5.1 超参调优指南

#### 学习率策略

```yaml
# Warmup + 余弦退火 (推荐用于说话人识别)
training:
  scheduler: "warmup_cosine"
  warmup_steps: 2000
  learning_rate: 1e-3

# 指数衰减 (推荐用于 VITS)
training:
  scheduler: "exponential"
  lr_decay: 0.999875     # 每步衰减

# Noam 调度 (推荐用于 FastSpeech2)
training:
  scheduler: "noam"
  warmup_steps: 4000
```

#### 显存 vs batch_size 参考

| GPU 显存 | VITS batch_size | ECAPA-TDNN batch_size |
|---|---|---|
| 8 GB | 4~8 | 64 |
| 16 GB | 16 | 128 |
| 24 GB | 32 | 256 |
| 32 GB+ | 48~64 | 512 |

显存不足时的优化手段：
1. 减小 `training.segment_size` (VITS 默认 8192，可减到 4096)
2. 开启混合精度 `training.mixed_precision=true` (默认已开启)
3. 减小 `model.hidden_channels` (192 -> 128)
4. 使用梯度累积 (手动修改训练脚本)

#### 梯度裁剪

```yaml
training:
  grad_clip: 1.0          # L2 范数裁剪 (默认)
```

建议：VITS 训练中如果出现 loss 突变，可减小到 0.5。

### 5.2 评估方法

#### TTS 评估

| 指标 | 计算方式 | 目标值 |
|---|---|---|
| **MCD** (梅尔倒谱失真) | 合成 vs 真实 mel 距离 | < 6.0 dB |
| **RTF** (实时率) | 生成耗时 / 音频时长 | < 0.1 (GPU) |
| **说话人相似度** | 合成 vs 参考音频的余弦相似度 | > 0.85 |

```python
from voiceforge.utils.metrics import compute_mel_cepstral_distortion

mcd = compute_mel_cepstral_distortion(synthesized_mel, reference_mel)
print(f"MCD: {mcd:.2f} dB")
```

#### 说话人识别评估

```bash
python tools/evaluate.py \
  --model-dir checkpoints/ \
  --test-filelist data/filelists/speaker_val.txt \
  --task speaker_verification
```

输出：
```
EER: 2.31%
Threshold @ EER: 0.724
Top-1 Accuracy: 97.5%
```

#### 语音转换评估

| 指标 | 说明 |
|---|---|
| MCD | 转换后 vs 目标说话人的 mel 距离 |
| 说话人相似度 | 转换后 vs 目标说话人的嵌入余弦相似度 |
| 可懂度 | ASR 识别转换后语音的 WER |

### 5.3 常见问题排查

| 问题 | 可能原因 | 解决方案 |
|---|---|---|
| VITS 训练 loss 不降 | 学习率过大 / 数据量太少 | 降低 lr 到 1e-4；增加数据量 |
| 生成语音有电音/杂音 | 训练不足 / segment_size 太小 | 继续训练；增大 segment_size |
| 说话人相似度低 | Speaker Encoder 质量差 | 用更多说话人数据训练编码器 |
| 中文发音不准 | 文本前端 G2P 错误 / 多音字 | 检查 pypinyin 输出；提供拼音标注 |
| 训练中途 NaN | 学习率过大 / 数据异常 | 降低 lr；检查数据中的静音/极端值 |
| 显存 OOM | batch/segment 过大 | 减小 batch_size 和 segment_size |
| 判别器 loss 趋近 0 | D 太强、G 学不动 | 降低 disc_learning_rate |

---

## 6. 推理使用

### 6.1 Python API

#### 统一 Pipeline (推荐)

```python
from voiceforge.inference.pipeline import VoiceForgePipeline

# 从检查点目录加载
pipeline = VoiceForgePipeline.from_pretrained(
    model_dir="./checkpoints/",
    device="cuda",
    language="auto"
)

# --- 语音合成 (TTS + 语音克隆) ---
wav = pipeline.synthesize(
    text="你好，欢迎使用 VoiceForge 语音合成系统。",
    speaker="reference_audio.wav",   # 参考音频路径
    speed=1.0,                       # 语速 (>1 更慢)
    output_path="output.wav"         # 可选：保存文件
)

# --- 说话人验证 ---
is_same, score = pipeline.verify("audio_a.wav", "audio_b.wav")
print(f"Same speaker: {is_same}, Score: {score:.4f}")

# --- 说话人辨识 ---
# 先注册说话人
pipeline.enroll_speaker("Alice", ["alice_01.wav", "alice_02.wav", "alice_03.wav"])
pipeline.enroll_speaker("Bob", ["bob_01.wav", "bob_02.wav"])

# 辨识
results = pipeline.identify("unknown.wav", top_k=3)
for name, score in results:
    print(f"  {name}: {score:.4f}")

# --- 语音转换 ---
wav = pipeline.convert(
    source_audio="source.wav",
    target_speaker="target_speaker.wav",
    output_path="converted.wav"
)

# --- 提取说话人嵌入 ---
embedding = pipeline.encode_speaker("audio.wav")
print(f"Embedding shape: {embedding.shape}")  # [256]
```

#### 单独使用各推理模块

```python
import torch
from voiceforge.inference.synthesizer import Synthesizer
from voiceforge.inference.identifier import SpeakerIdentifier
from voiceforge.inference.converter import VoiceConverter

# 单独使用合成器
synthesizer = Synthesizer(
    tts_model=model,
    speaker_encoder=encoder,
    device="cuda"
)
wav = synthesizer.synthesize("Hello world", speaker="ref.wav")

# 单独使用说话人识别
identifier = SpeakerIdentifier(
    encoder=encoder,
    device="cuda"
)
embedding = identifier.encode("audio.wav")
is_same, score = identifier.verify("a.wav", "b.wav")
```

### 6.2 CLI 命令行

```bash
# 语音合成
voiceforge synthesize \
  --text "大家好，这是语音克隆测试。" \
  --model-dir ./checkpoints/ \
  --speaker reference.wav \
  --output output.wav \
  --speed 1.0 \
  --language auto

# 说话人验证
voiceforge verify \
  --audio1 speaker_a.wav \
  --audio2 speaker_b.wav \
  --model-dir ./checkpoints/

# 说话人辨识
voiceforge identify \
  --audio test.wav \
  --model-dir ./checkpoints/ \
  --enrolled-dir ./enrolled_speakers/ \
  --top-k 5

# 语音转换
voiceforge convert \
  --source source.wav \
  --target-speaker target.wav \
  --model-dir ./checkpoints/ \
  --output converted.wav

# 提取说话人嵌入
voiceforge encode \
  --audio speaker.wav \
  --model-dir ./checkpoints/ \
  --output embedding.npy

# 数据预处理
voiceforge preprocess \
  --audio-dir ./data/raw/ \
  --output-dir ./data/processed/ \
  --sample-rate 22050

# 查看系统信息
voiceforge info
```

### 6.3 Gradio Web Demo

```bash
# 安装 Gradio 依赖
pip install -e ".[demo]"

# 启动 Web Demo
python tools/demo_gradio.py \
  --model-dir ./checkpoints/ \
  --device cuda \
  --port 7860 \
  --share              # 生成公网链接
```

Demo 包含 4 个标签页：
1. **TTS / 语音克隆** - 输入文本 + 参考音频，生成语音
2. **说话人验证** - 上传两段音频，判断是否同一人
3. **语音转换** - 上传源音频 + 目标说话人音频
4. **说话人嵌入** - 上传音频，查看嵌入向量

---

## 7. 部署上线

### 7.1 模型导出

#### ONNX 导出

```bash
# 导出说话人编码器
python scripts/export_onnx.py \
  --model-dir ./checkpoints/ \
  --output exports/speaker_encoder.onnx \
  --model-type speaker_encoder

# 导出声码器
python scripts/export_onnx.py \
  --model-dir ./checkpoints/ \
  --output exports/vocoder.onnx \
  --model-type vocoder
```

#### TorchScript 导出

```python
import torch

# 加载模型
model = ...  # 你的模型
model.eval()

# 导出 TorchScript
scripted = torch.jit.script(model)
scripted.save("exports/model_scripted.pt")

# 加载并推理
loaded = torch.jit.load("exports/model_scripted.pt")
output = loaded(input_tensor)
```

### 7.2 FastAPI 服务部署

创建 `server.py`：

```python
import io
import numpy as np
import soundfile as sf
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from voiceforge.inference.pipeline import VoiceForgePipeline

app = FastAPI(title="VoiceForge API")

# 启动时加载模型 (只加载一次)
pipeline = VoiceForgePipeline.from_pretrained(
    model_dir="./checkpoints/",
    device="cuda"
)


@app.post("/synthesize")
async def synthesize(
    text: str = Form(...),
    speaker: UploadFile = File(None),
    speed: float = Form(1.0),
    language: str = Form("auto"),
):
    """文本转语音，可选传入参考音频做语音克隆。"""
    speaker_input = None
    if speaker:
        audio_bytes = await speaker.read()
        # 保存临时文件
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio_bytes)
            speaker_input = f.name

    wav = pipeline.synthesize(
        text=text,
        speaker=speaker_input,
        speed=speed,
    )

    # 清理临时文件
    if speaker_input:
        os.unlink(speaker_input)

    # 返回 WAV 音频流
    buffer = io.BytesIO()
    sf.write(buffer, wav, 22050, format="WAV")
    buffer.seek(0)
    return StreamingResponse(buffer, media_type="audio/wav")


@app.post("/verify")
async def verify(
    audio1: UploadFile = File(...),
    audio2: UploadFile = File(...),
):
    """说话人验证：判断两段音频是否为同一人。"""
    import tempfile, os

    paths = []
    for audio in [audio1, audio2]:
        data = await audio.read()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(data)
            paths.append(f.name)

    is_same, score = pipeline.verify(paths[0], paths[1])

    for p in paths:
        os.unlink(p)

    return {"is_same_speaker": is_same, "similarity_score": round(score, 4)}


@app.post("/convert")
async def convert(
    source: UploadFile = File(...),
    target_speaker: UploadFile = File(...),
):
    """语音转换：将源音频转换为目标说话人音色。"""
    import tempfile, os

    paths = []
    for audio in [source, target_speaker]:
        data = await audio.read()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(data)
            paths.append(f.name)

    wav = pipeline.convert(source_audio=paths[0], target_speaker=paths[1])

    for p in paths:
        os.unlink(p)

    buffer = io.BytesIO()
    sf.write(buffer, wav, 22050, format="WAV")
    buffer.seek(0)
    return StreamingResponse(buffer, media_type="audio/wav")
```

启动服务：

```bash
pip install fastapi uvicorn python-multipart

# 开发模式
uvicorn server:app --host 0.0.0.0 --port 8000 --reload

# 生产模式 (多 worker)
uvicorn server:app --host 0.0.0.0 --port 8000 --workers 4
```

### 7.3 Docker 部署

创建 `Dockerfile`：

```dockerfile
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 ffmpeg && \
    rm -rf /var/lib/apt/lists/*

# 安装 Python 依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir fastapi uvicorn python-multipart

# 复制项目代码
COPY . .
RUN pip install --no-cache-dir -e .

# 复制模型检查点 (或通过挂载卷)
# COPY checkpoints/ ./checkpoints/

EXPOSE 8000

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
```

构建并运行：

```bash
# 构建镜像
docker build -t voiceforge-api .

# 运行 (挂载模型目录)
docker run -d \
  --gpus all \
  -p 8000:8000 \
  -v /path/to/checkpoints:/app/checkpoints \
  --name voiceforge \
  voiceforge-api
```

### 7.4 性能优化建议

| 优化手段 | 效果 | 操作方式 |
|---|---|---|
| **半精度推理** | 速度 x1.5~2, 显存减半 | `model.half()` |
| **ONNX Runtime** | CPU 推理加速 30~50% | 导出 ONNX + `onnxruntime-gpu` |
| **Batch 推理** | 吞吐量提升 N 倍 | 攒多个请求一起推理 |
| **模型量化** | 模型大小减半、推理加速 | `torch.quantization` |
| **TorchScript** | 消除 Python 开销 | `torch.jit.script()` |
| **GPU 预热** | 避免首次推理延迟 | 启动时跑一次空推理 |

```python
# 半精度推理示例
pipeline = VoiceForgePipeline.from_pretrained("./checkpoints/", device="cuda")
# 将模型转为 FP16
pipeline.tts_model.half()
pipeline.speaker_encoder.half()
```

### 7.5 生产环境注意事项

1. **输入校验**：限制文本长度 (建议 <= 500 字)，限制音频大小 (建议 <= 10MB)
2. **限流**：使用 Nginx 或 FastAPI middleware 限制 QPS
3. **日志监控**：记录每次请求的耗时、输入长度、错误信息
4. **模型版本管理**：每个检查点目录附带 `config.json` 记录训练配置
5. **优雅重启**：使用 `gunicorn` + `uvicorn` worker 实现零停机更新

---

## 8. 配置参考

### CLI Override 语法

所有训练脚本支持 dotlist 格式的命令行参数覆盖：

```bash
python scripts/train_tts.py --config configs/tts/vits_base.yaml \
  training.batch_size=16 \
  training.learning_rate=1e-4 \
  model.hidden_channels=256 \
  paths.checkpoint_dir=my_checkpoints
```

优先级：`base.yaml` < `task config` < `CLI override`

### 核心配置参数速查

#### audio (全局音频参数)

| 参数 | 默认值 | 说明 |
|---|---|---|
| `sample_rate` | 22050 | 统一采样率 (Hz) |
| `n_fft` | 1024 | FFT 窗口大小 |
| `hop_length` | 256 | 帧移 (每帧 256 采样点) |
| `win_length` | 1024 | 窗长 |
| `n_mels` | 80 | mel 滤波器组数量 |
| `fmin` | 0 | 最低频率 |
| `fmax` | 8000 | 最高频率 |

#### training (通用训练参数)

| 参数 | 默认值 | 说明 |
|---|---|---|
| `seed` | 42 | 随机种子 |
| `mixed_precision` | true | FP16 混合精度 |
| `grad_clip` | 1.0 | 梯度裁剪范数 |
| `batch_size` | 32 | 批大小 |
| `num_workers` | 4 | DataLoader 线程数 |
| `max_steps` | 500000 | 最大训练步数 |
| `log_interval` | 100 | 日志记录间隔 (步) |
| `eval_interval` | 1000 | 评估间隔 (步) |
| `save_interval` | 5000 | 检查点保存间隔 (步) |
| `learning_rate` | 2e-4 | 学习率 |
| `weight_decay` | 0.01 | 权重衰减 |
| `warmup_steps` | 4000 | 学习率预热步数 |

---

## 9. 项目结构

```
voiceforge/
├── configs/                          # YAML 配置文件
│   ├── base.yaml                     #   全局默认配置
│   ├── tts/
│   │   ├── vits_base.yaml            #   VITS 模型配置
│   │   └── fastspeech2.yaml          #   FastSpeech2 配置
│   ├── speaker/
│   │   └── ecapa_tdnn.yaml           #   ECAPA-TDNN 配置
│   ├── vc/
│   │   └── autovc.yaml               #   AutoVC 配置
│   └── vocoder/
│       └── hifigan_v1.yaml           #   HiFi-GAN 配置
│
├── voiceforge/                       # 核心源码
│   ├── __init__.py                   #   版本号
│   ├── config/                       #   配置系统
│   │   ├── config.py                 #     OmegaConf 加载/合并
│   │   └── registry.py              #     Registry 模式 (模型注册)
│   │
│   ├── audio/                        #   音频处理
│   │   ├── io.py                     #     音频读写 (WAV/FLAC/MP3)
│   │   ├── processor.py             #     音频预处理 (归一化/裁剪/重采样)
│   │   ├── features.py              #     特征提取 (mel/MFCC/pitch/energy)
│   │   ├── vad.py                   #     语音活动检测 (能量 VAD)
│   │   └── augment.py              #     数据增强 (噪声/速度/增益)
│   │
│   ├── text/                         #   文本前端 (中英双语)
│   │   ├── symbols.py               #     统一音素表 (~200 tokens)
│   │   ├── cleaners.py              #     文本规范化 (数字/标点)
│   │   ├── mandarin.py              #     中文 G2P (pypinyin)
│   │   ├── english.py               #     英文 G2P (g2p_en)
│   │   ├── mix_lingual.py           #     混合语言检测与分割
│   │   └── frontend.py              #     统一文本前端接口
│   │
│   ├── data/                         #   数据管线
│   │   ├── dataset.py               #     基础数据集 (filelist 解析)
│   │   ├── tts_dataset.py           #     TTS 数据集
│   │   ├── speaker_dataset.py       #     说话人数据集
│   │   ├── vc_dataset.py            #     语音转换数据集
│   │   ├── collate.py               #     动态 padding collate
│   │   ├── sampler.py               #     说话人批采样器 / 长度桶采样器
│   │   └── preprocessor.py          #     离线特征预处理
│   │
│   ├── models/                       #   模型架构
│   │   ├── speaker_encoder/         #     说话人编码器
│   │   │   ├── ge2e.py              #       GE2E (3-LSTM + GE2E Loss)
│   │   │   ├── ecapa_tdnn.py        #       ECAPA-TDNN (SE-Res2Block)
│   │   │   └── resnet_se.py         #       ResNetSE34
│   │   │
│   │   ├── tts/                     #     语音合成模型
│   │   │   ├── vits/                #       VITS (VAE + Flow + GAN)
│   │   │   │   ├── model.py         #         完整模型 (forward + infer)
│   │   │   │   ├── text_encoder.py  #         Transformer 文本编码器
│   │   │   │   ├── posterior_encoder.py  #    WaveNet 后验编码器
│   │   │   │   ├── flow.py          #         残差耦合流
│   │   │   │   ├── decoder.py       #         HiFi-GAN 解码器
│   │   │   │   ├── duration_predictor.py  #   时长预测器
│   │   │   │   ├── modules.py       #         共享模块
│   │   │   │   └── losses.py        #         损失函数
│   │   │   └── fastspeech2/         #       FastSpeech2
│   │   │       ├── model.py         #         完整模型
│   │   │       ├── variance_adaptor.py  #     变量适配器
│   │   │       └── losses.py        #         损失函数
│   │   │
│   │   ├── speaker_recognition/     #     说话人识别
│   │   │   ├── losses.py            #       AAM-Softmax / SubCenter-ArcFace
│   │   │   ├── classifier.py        #       说话人分类器
│   │   │   └── verification.py      #       验证/辨识逻辑
│   │   │
│   │   ├── voice_conversion/        #     语音转换
│   │   │   ├── autovc/model.py      #       AutoVC (内容瓶颈)
│   │   │   └── vits_vc/model.py     #       VITS-VC (流式转换)
│   │   │
│   │   └── vocoder/                 #     声码器
│   │       ├── base.py              #       抽象基类
│   │       └── hifigan/             #       HiFi-GAN
│   │           ├── generator.py     #         生成器
│   │           └── discriminator.py #         MPD + MSD 判别器
│   │
│   ├── training/                     #   训练引擎
│   │   ├── trainer.py               #     基础训练器 (DDP/AMP/日志)
│   │   ├── gan_trainer.py           #     GAN 训练器 (G/D 交替)
│   │   ├── schedulers.py            #     学习率调度器
│   │   ├── optimizers.py            #     优化器工厂
│   │   └── callbacks.py             #     回调 (BestModel/EarlyStopping)
│   │
│   ├── inference/                    #   推理引擎
│   │   ├── synthesizer.py           #     TTS 合成器
│   │   ├── identifier.py            #     说话人识别器
│   │   ├── converter.py             #     语音转换器
│   │   └── pipeline.py              #     统一 Pipeline API
│   │
│   └── utils/                        #   工具模块
│       ├── logging.py               #     日志系统
│       ├── checkpoint.py            #     检查点存取
│       ├── metrics.py               #     评估指标 (EER/MCD/余弦相似度)
│       └── distributed.py           #     分布式训练工具
│
├── scripts/                          # 训练/推理脚本
│   ├── preprocess.py                #   数据预处理
│   ├── train_tts.py                 #   TTS 训练
│   ├── train_speaker_encoder.py     #   说话人编码器训练
│   ├── train_speaker_recognition.py #   说话人识别训练
│   ├── train_vc.py                  #   语音转换训练
│   ├── train_vocoder.py             #   声码器训练
│   ├── synthesize.py                #   语音合成推理
│   ├── identify.py                  #   说话人识别推理
│   ├── convert.py                   #   语音转换推理
│   └── export_onnx.py              #   ONNX 模型导出
│
├── tools/                            # 辅助工具
│   ├── cli.py                       #   Typer CLI (voiceforge 命令)
│   ├── demo_gradio.py               #   Gradio Web Demo
│   └── evaluate.py                  #   批量评估工具
│
├── tests/                            # 测试 (53 tests)
│   ├── test_audio.py                #   音频处理测试
│   ├── test_text_frontend.py        #   文本前端测试
│   ├── test_models.py               #   模型烟雾测试
│   └── test_inference.py            #   推理/配置/工具测试
│
├── data/                             # 数据目录
│   ├── raw/                         #   原始音频 (按说话人分目录)
│   ├── processed/                   #   预处理后的特征
│   └── filelists/                   #   训练用 filelist
│
├── pyproject.toml                    # 项目元数据与依赖
├── requirements.txt                  # 依赖锁定
├── Makefile                          # 快捷命令
└── .gitignore
```

---

## License

MIT License
