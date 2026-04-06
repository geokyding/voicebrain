# **零样本语音克隆 (Zero-Shot Voice Cloning)**

下面是完整操作路线图。核心理念先记住：

## 不需要为每个人训练一个模型

工作原理是这样的：

```
                       训练一次 (需要多说话人数据)
                      ========================
    100+ 说话人数据  ──→  通用声纹模型 + 通用 TTS 模型
                              │
                              │ 训练好之后，面对任何新声音：
                              ▼
    a同学.wav ──→ [提取声纹] ──→ 256维向量 ──→ [TTS模型] + 文本 ──→ a同学的声音说的话
    陌生人.wav ──→ [提取声纹] ──→ 256维向量 ──→ [TTS模型] + 文本 ──→ 陌生人的声音说的话
    任何人.wav ──→ [提取声纹] ──→ 256维向量 ──→ [TTS模型] + 文本 ──→ 任何人的声音说的话
```

**模型学的是"如何从任意录音中提取声音特征并模拟"的通用能力**，而不是记住某一个人的声音。

## 四步操作 (已创建 `quick_start.py`)

### 第一步：准备多说话人数据



```
data/raw/
  speaker_001/       ← 每个人一个文件夹
    001.wav
    002.wav
  speaker_002/
    001.wav
  ...至少 10+ 个人，每人 10+ 条录音
```

如果你手头只有 a同学 一个人的数据，需要搭配公开数据集（如 AISHELL-3 中文 218 人 / LibriTTS 英文 2456 人）一起放进去。

```bash
python quick_start.py step1_prepare --audio-dir data/raw
```

### 第二步：训练说话人编码器（学会"听声辨人"）

```bash
python quick_start.py step2_train_encoder --max-steps 10000
```

### 第三步：训练 TTS 模型（学会"用指定声音说话"）

```bash
python quick_start.py step3_train_tts --max-steps 50000
```

### 第四步：克隆任何人的声音

```bash
# 克隆 a同学 的声音
python quick_start.py step4_clone --text "你好世界" --speaker a同学.wav

# 克隆另一个陌生人 —— 不需要重新训练
python quick_start.py step4_clone --text "你好世界" --speaker 陌生人.wav
```

## 创建的文件

| 文件                     | 作用                                                   |
| :----------------------- | :----------------------------------------------------- |
| `quick_start.py`         | 四步操作脚本，从数据准备到语音克隆                     |
| `example_clone_voice.py` | 5 个完整示例：克隆、验证、提取声纹、语音转换、批量生成 |
| `README.md`              | 完整教程文档（之前已创建）                             |