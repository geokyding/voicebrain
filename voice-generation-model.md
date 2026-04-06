# VoiceForge - 语音生成框架实现计划

## Context

用户需要一个基于 PyTorch 的可扩展语音框架，涵盖语音克隆（TTS）、说话人识别、语音转换三大核心功能，支持中英双语。项目定位为可扩展框架，模块化设计，方便后续替换不同模型架构和算法。

## 架构概览

```
┌──────────────────────────────────────────────────────────────┐
│                        VoiceForge                            │
│                                                              │
│  ┌──────────┐   ┌───────────────┐   ┌────────────────┐      │
│  │   TTS    │   │   Speaker     │   │   Voice        │      │
│  │  Engine  │   │   Recognition │   │   Conversion   │      │
│  └────┬─────┘   └──────┬────────┘   └──────┬─────────┘      │
│       └────────────────┼────────────────────┘                │
│                   共享组件层                                   │
│  ┌─────────────┐ ┌────────────┐ ┌──────────────────┐        │
│  │ Speaker     │ │  Audio     │ │   Text Frontend  │        │
│  │ Encoder     │ │  Features  │ │   (中英双语)      │        │
│  │ (GE2E)      │ │  (mel等)   │ │                  │        │
│  └─────────────┘ └────────────┘ └──────────────────┘        │
│                                                              │
│  ┌──────────┐   ┌──────────────┐   ┌──────────────────┐     │
│  │ Python   │   │   CLI        │   │  Gradio Demo     │     │
│  │ API      │   │   Tools      │   │                  │     │
│  └──────────┘   └──────────────┘   └──────────────────┘     │
└──────────────────────────────────────────────────────────────┘
```

## 技术选型

| 功能 | 推荐架构 | 选型理由 |
|------|---------|---------|
| TTS 语音克隆 | VITS (VAE + Flow + GAN) | 端到端，无需独立 vocoder，zero-shot 克隆效果好 |
| 说话人编码器 | GE2E Loss + 3-layer LSTM | 语音克隆标配，轻量且嵌入质量高 |
| 说话人识别 | ECAPA-TDNN + AAM-Softmax | VoxSRC 冠军架构，参数效率极高 |
| 语音转换 | VITS-based VC (共享 VITS backbone) | 与 TTS 共享架构，降低维护成本 |
| 声码器 | HiFi-GAN V1 (内嵌于 VITS) | VITS 自带解码器 |
| 备选 TTS | FastSpeech2 + 独立 HiFi-GAN | 训练更稳定，需独立 vocoder |
| 备选 VC | AutoVC | 架构简洁、训练稳定 |

## 项目结构

```
c:\dev\ai\voiceforge\
├── pyproject.toml                     # 项目元数据与依赖
├── requirements.txt
├── Makefile
├── .gitignore
│
├── configs/                           # YAML 配置 (OmegaConf)
│   ├── base.yaml                      # 公共默认参数
│   ├── tts/
│   │   ├── vits_base.yaml
│   │   └── fastspeech2.yaml
│   ├── speaker/
│   │   └── ecapa_tdnn.yaml
│   ├── vc/
│   │   └── autovc.yaml
│   └── vocoder/
│       └── hifigan_v1.yaml
│
├── voiceforge/                        # 核心 Python 包
│   ├── __init__.py
│   │
│   ├── config/                        # 配置系统
│   │   ├── config.py                  # OmegaConf 加载/合并/验证
│   │   └── registry.py               # 组件注册表 (工厂模式)
│   │
│   ├── audio/                         # 共享音频处理
│   │   ├── processor.py               # 重采样/归一化/trim
│   │   ├── features.py                # mel-spec, MFCC, pitch
│   │   ├── vad.py                     # Voice Activity Detection
│   │   ├── augment.py                 # noise/reverb/speed-perturb
│   │   └── io.py                      # 音频读写
│   │
│   ├── text/                          # 文本前端 (中英双语)
│   │   ├── frontend.py                # 统一入口
│   │   ├── mandarin.py                # pypinyin + 多音字
│   │   ├── english.py                 # g2p_en
│   │   ├── symbols.py                 # 统一音素表 (~200 tokens)
│   │   ├── cleaners.py                # 文本清洗
│   │   └── mix_lingual.py             # 中英混合分段处理
│   │
│   ├── models/
│   │   ├── speaker_encoder/           # 共享说话人编码器
│   │   │   ├── ge2e.py                # GE2E Loss Speaker Encoder
│   │   │   ├── ecapa_tdnn.py          # ECAPA-TDNN
│   │   │   └── resnet_se.py           # ResNetSE34
│   │   │
│   │   ├── tts/
│   │   │   ├── vits/                  # VITS 主力
│   │   │   │   ├── model.py           # 完整模型
│   │   │   │   ├── text_encoder.py    # Transformer 编码器
│   │   │   │   ├── posterior_encoder.py
│   │   │   │   ├── flow.py            # Normalizing Flow
│   │   │   │   ├── decoder.py         # HiFi-GAN 解码器
│   │   │   │   ├── duration_predictor.py
│   │   │   │   ├── modules.py         # WaveNet 残差块
│   │   │   │   └── losses.py
│   │   │   └── fastspeech2/           # 备选
│   │   │       ├── model.py
│   │   │       ├── variance_adaptor.py
│   │   │       └── losses.py
│   │   │
│   │   ├── speaker_recognition/       # 说话人识别
│   │   │   ├── classifier.py          # AAM-Softmax 分类头
│   │   │   ├── verification.py        # 余弦相似度验证
│   │   │   └── losses.py
│   │   │
│   │   ├── voice_conversion/          # 语音转换
│   │   │   ├── autovc/
│   │   │   │   └── model.py
│   │   │   └── vits_vc/
│   │   │       └── model.py
│   │   │
│   │   └── vocoder/
│   │       ├── base.py                # Vocoder 抽象基类
│   │       └── hifigan/
│   │           ├── generator.py
│   │           └── discriminator.py
│   │
│   ├── data/                          # 数据处理
│   │   ├── dataset.py                 # 通用基类
│   │   ├── tts_dataset.py
│   │   ├── speaker_dataset.py
│   │   ├── vc_dataset.py
│   │   ├── collate.py                 # 动态 padding
│   │   ├── sampler.py                 # 按说话人/长度分桶
│   │   └── preprocessor.py            # 离线预处理
│   │
│   ├── training/                      # 训练引擎
│   │   ├── trainer.py                 # 通用 Trainer (DDP)
│   │   ├── gan_trainer.py             # GAN 交替训练
│   │   ├── schedulers.py
│   │   ├── optimizers.py
│   │   └── callbacks.py
│   │
│   ├── inference/                     # 推理引擎
│   │   ├── synthesizer.py             # TTS: text -> wav
│   │   ├── identifier.py              # 说话人识别
│   │   ├── converter.py               # 语音转换
│   │   └── pipeline.py                # 统一 Pipeline API
│   │
│   └── utils/
│       ├── logging.py
│       ├── checkpoint.py
│       ├── metrics.py                 # MOS/WER/EER/CER
│       └── distributed.py             # DDP 工具
│
├── scripts/                           # 训练/推理入口
│   ├── preprocess.py
│   ├── train_tts.py
│   ├── train_speaker_encoder.py
│   ├── train_speaker_recognition.py
│   ├── train_vc.py
│   ├── train_vocoder.py
│   ├── synthesize.py
│   ├── identify.py
│   ├── convert.py
│   └── export_onnx.py
│
├── tools/
│   ├── cli.py                         # Typer CLI
│   ├── demo_gradio.py                 # Gradio Web 演示
│   └── evaluate.py
│
└── tests/
    ├── test_audio.py
    ├── test_text_frontend.py
    ├── test_models.py
    └── test_inference.py
```

## 关键设计决策

### 1. VITS 作为核心骨架
VITS 端到端模型同时服务 TTS 和 VC：
- Text Encoder -> TTS
- Posterior Encoder + Flow -> VC (跳过 Text Encoder，替换 speaker embedding)
- HiFi-GAN Decoder -> 共享声码器

### 2. Speaker Encoder 独立训练，嵌入共享
GE2E 3-layer LSTM 产出 256 维 speaker embedding，被三个任务共用：
- TTS: 作为 conditioning 注入实现声音克隆
- Speaker Recognition: 作为声纹特征用于识别/验证
- VC: 提供目标说话人音色信息

### 3. 中英双语统一音素空间
```
中文 -> pypinyin -> 拼音 -> ┐
                            ├-> 统一 IPA 音素序列 (~200 tokens) -> 模型
英文 -> g2p_en -> ARPAbet -> ┘
```
`mix_lingual.py` 负责中英混合文本的自动检测与分段处理。

### 4. Registry 模式保证可扩展性
所有模型/组件通过装饰器注册，新增模型只需：(1) 写模型类 (2) `@register` (3) YAML 配置，无需改现有代码。

### 5. OmegaConf 配置层次
```
base.yaml (全局默认) -> task/model.yaml (任务特定) -> CLI override
```

## 多阶段训练策略

```
Stage 1: Speaker Encoder (GE2E)
  数据: VoxCeleb1/2 + CN-Celeb  |  ~500K steps
  产出: speaker_encoder.pt (后续所有任务依赖)
        ↓ 冻结
Stage 2a: TTS (VITS)              Stage 2b: Speaker Recognition (ECAPA-TDNN)
  数据: AISHELL-3 + LibriTTS       数据: VoxCeleb + CN-Celeb
  ~800K steps, GAN 交替训练         ~200K steps, AAM-Softmax
        ↓
Stage 3: Voice Conversion (VITS-VC)
  基于 Stage 2a 权重微调
  ~200K steps
```

## 统一推理 API

```python
pipeline = VoiceForgePipeline.from_pretrained("./checkpoints/")

# TTS 语音克隆
wav = pipeline.synthesize("你好世界", speaker="ref.wav")

# 说话人识别
name, conf = pipeline.identify(audio, enrolled_speakers)

# 说话人验证
is_same, score = pipeline.verify(audio1, audio2)

# 语音转换
wav = pipeline.convert(source_audio, target_speaker="tgt.wav")
```

## 实施步骤

### Sprint 1: 基础设施
- 项目骨架 (pyproject.toml, .gitignore, Makefile)
- 配置系统 (config.py, registry.py, base.yaml)
- 音频处理层 (processor.py, features.py, vad.py, augment.py, io.py)
- 文本前端 (frontend.py, mandarin.py, english.py, symbols.py, cleaners.py, mix_lingual.py)
- 数据管线 (dataset.py, collate.py, sampler.py, preprocessor.py)
- 工具模块 (logging.py, checkpoint.py, metrics.py, distributed.py)

### Sprint 2: 说话人编码器
- GE2E Speaker Encoder 实现
- ECAPA-TDNN / ResNetSE34 实现
- 训练脚本 + 测试

### Sprint 3: TTS (VITS)
- VITS 完整模型 (text_encoder, posterior_encoder, flow, decoder, duration_predictor, modules, losses)
- Trainer + GANTrainer
- 训练脚本 + 推理脚本

### Sprint 4: 说话人识别
- ECAPA-TDNN 分类头 + AAM-Softmax
- 验证模式 (余弦相似度)
- 训练脚本 + 推理脚本

### Sprint 5: 语音转换
- VITS-VC 模型
- AutoVC 备选
- 训练脚本 + 推理脚本

### Sprint 6: 备选方案 + 声码器
- FastSpeech2 实现
- 独立 HiFi-GAN 训练

### Sprint 7: 集成与演示
- 统一 Pipeline (pipeline.py)
- CLI 工具 (cli.py)
- Gradio Web Demo (demo_gradio.py)
- ONNX 导出
- 集成测试

## 依赖

```
torch>=2.0, torchaudio>=2.0, soundfile, librosa, scipy
pypinyin, cn2an, g2p_en          # 中英文本前端
omegaconf>=2.3                   # 配置管理
gradio>=4.0, typer, rich         # 推理与演示
tensorboard, tqdm                # 训练监控
numpy, matplotlib, scikit-learn  # 工具
pytest, pytest-cov               # 测试
```

## 验证方式

1. **单元测试**: `pytest tests/` 覆盖音频处理、文本前端、模型前向传播
2. **模型烟雾测试**: 随机输入前向传播无报错，梯度正常回传
3. **端到端测试**: 使用小数据集完成一轮训练，验证 loss 下降
4. **推理测试**: Pipeline API 从文本生成音频，验证输出格式和质量
5. **CLI 测试**: 验证所有 CLI 命令可正常执行
