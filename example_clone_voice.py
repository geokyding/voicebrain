"""
VoiceForge 最简示例：语音克隆 (训练完成后使用)
==============================================

前提：已通过 quick_start.py 完成 step1~step3 训练。

用法：
    python example_clone_voice.py

这个文件展示了所有你能做的事情。
"""

import torch
import numpy as np
from pathlib import Path


def example_1_clone_voice():
    """示例 1：语音克隆 - 输入一段录音 + 文本 → 输出该人声音说的话。"""
    from voiceforge.inference.pipeline import VoiceForgePipeline

    # 加载已训练好的模型 (只需加载一次)
    pipeline = VoiceForgePipeline.from_pretrained(
        model_dir="./checkpoints/",
        device="auto",       # 自动选 GPU/CPU
        language="auto",     # 自动识别中英文
    )

    # ---- 克隆 a同学 的声音 ----
    wav = pipeline.synthesize(
        text="大家好，这是用人工智能合成的语音。",
        speaker="a同学.wav",               # 提供一段 a同学 的录音
        speed=1.0,                         # 语速 (1.0=正常, >1=慢)
        output_path="output_a同学.wav",     # 保存到文件
    )
    print(f"a同学的声音已生成: output_a同学.wav ({len(wav)/22050:.2f}秒)")

    # ---- 克隆一个陌生人的声音 ----
    # 不需要重新训练！只要给一段音频就行
    wav = pipeline.synthesize(
        text="Hello, this is a voice cloning demo.",
        speaker="陌生人.wav",              # 任何人的任何一段录音
        output_path="output_陌生人.wav",
    )
    print(f"陌生人的声音已生成: output_陌生人.wav ({len(wav)/22050:.2f}秒)")

    # ---- 同一个声音说不同的话 ----
    for i, text in enumerate([
        "今天天气真不错，我们出去走走吧。",
        "人工智能正在改变世界。",
        "The quick brown fox jumps over the lazy dog.",
    ]):
        wav = pipeline.synthesize(
            text=text,
            speaker="a同学.wav",           # 始终用 a同学 的声纹
            output_path=f"output_{i+1}.wav",
        )
        print(f"  [{i+1}] {text[:20]}... → output_{i+1}.wav")


def example_2_speaker_verification():
    """示例 2：声纹验证 - 判断两段音频是否是同一个人说的。"""
    from voiceforge.inference.pipeline import VoiceForgePipeline

    pipeline = VoiceForgePipeline.from_pretrained("./checkpoints/")

    # 比较两段音频
    is_same, score = pipeline.verify("audio_1.wav", "audio_2.wav")
    print(f"是否同一人: {'是' if is_same else '否'}")
    print(f"相似度分数: {score:.4f} (越接近 1 越像)")


def example_3_speaker_embedding():
    """示例 3：提取声纹嵌入向量 - 将一个人的声音编码成一个数字向量。"""
    from voiceforge.inference.pipeline import VoiceForgePipeline

    pipeline = VoiceForgePipeline.from_pretrained("./checkpoints/")

    # 提取声纹向量
    embedding = pipeline.encode_speaker("a同学.wav")
    print(f"声纹向量维度: {embedding.shape}")   # [256]
    print(f"前 5 个值: {embedding[:5].tolist()}")

    # 保存声纹向量 (之后可以直接用，不需要每次都传音频)
    np.save("a同学_embedding.npy", embedding.cpu().numpy())

    # 用保存的向量合成
    saved_embed = np.load("a同学_embedding.npy")
    wav = pipeline.synthesize(
        text="用保存的声纹向量合成的语音。",
        speaker=torch.from_numpy(saved_embed),  # 直接传向量
        output_path="output_from_embedding.wav",
    )
    print("用保存的声纹合成完成!")


def example_4_voice_conversion():
    """示例 4：语音转换 - 把 A 说的话变成 B 的声音，内容不变。"""
    from voiceforge.inference.pipeline import VoiceForgePipeline

    pipeline = VoiceForgePipeline.from_pretrained("./checkpoints/")

    wav = pipeline.convert(
        source_audio="a同学说的话.wav",          # A 的原始语音
        target_speaker="b同学.wav",             # B 的参考音频
        output_path="a说的话_b的声音.wav",       # 内容是 A 说的，声音是 B 的
    )
    print("语音转换完成!")


def example_5_batch_clone():
    """示例 5：批量克隆 - 用同一个声音生成一批语音。"""
    from voiceforge.inference.pipeline import VoiceForgePipeline
    from voiceforge.audio.io import save_wav

    pipeline = VoiceForgePipeline.from_pretrained("./checkpoints/")

    # 先提取一次声纹 (避免重复计算)
    embedding = pipeline.encode_speaker("a同学.wav")

    texts = [
        "第一句话，今天的新闻播报开始了。",
        "第二句话，国内经济持续向好发展。",
        "第三句话，科技创新驱动产业升级。",
        "第四句话，以上就是今天的新闻。",
    ]

    output_dir = Path("batch_output")
    output_dir.mkdir(exist_ok=True)

    for i, text in enumerate(texts):
        wav = pipeline.synthesize(text=text, speaker=embedding)
        save_wav(str(output_dir / f"{i+1:03d}.wav"), wav, sr=22050)
        print(f"  [{i+1}/{len(texts)}] {text}")

    print(f"\n批量生成完成! {len(texts)} 个文件保存在 {output_dir}/")


if __name__ == "__main__":
    print("=" * 60)
    print("  VoiceForge 语音克隆示例")
    print("=" * 60)
    print()
    print("可用示例:")
    print("  1. 语音克隆    (输入录音+文本 → 克隆声音)")
    print("  2. 声纹验证    (判断两段音频是否同一人)")
    print("  3. 声纹提取    (提取并保存声纹向量)")
    print("  4. 语音转换    (A的话用B的声音说)")
    print("  5. 批量克隆    (同一声音生成多段语音)")
    print()
    print("请根据需要调用对应的函数，或直接修改参数运行。")
    print("例如: 修改 example_1_clone_voice() 中的文件路径后运行。")
