"""
VoiceForge 快速入门：从零训练一个语音克隆模型
=============================================

目标：训练一个模型，输入任何人的一段录音 + 文本 → 输出该人声音说的话

运行方式：
    python quick_start.py --help
    python quick_start.py step1_prepare   --audio-dir data/raw
    python quick_start.py step2_train_encoder
    python quick_start.py step3_train_tts
    python quick_start.py step4_clone     --text "你好世界" --speaker a同学.wav
"""

import argparse
import json
import random
import sys
from pathlib import Path


def step0_check(args):
    """第零步：检查环境是否就绪。"""
    print("=" * 60)
    print("  VoiceForge 环境检查")
    print("=" * 60)

    # Python
    print(f"\n[1/4] Python 版本: {sys.version.split()[0]}", end=" ")
    if sys.version_info >= (3, 9):
        print("... OK")
    else:
        print("... 需要 >= 3.9")
        return

    # PyTorch
    try:
        import torch
        print(f"[2/4] PyTorch 版本: {torch.__version__}", end=" ")
        print("... OK")
        if torch.cuda.is_available():
            print(f"      GPU: {torch.cuda.get_device_name(0)}")
            print(f"      显存: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")
        else:
            print("      GPU: 未检测到 (将使用 CPU，训练会很慢)")
    except ImportError:
        print("[2/4] PyTorch: 未安装")
        return

    # VoiceForge
    try:
        import voiceforge
        print(f"[3/4] VoiceForge 版本: {voiceforge.__version__} ... OK")
    except ImportError:
        print("[3/4] VoiceForge: 未安装，请运行 pip install -e .")
        return

    # 关键依赖
    missing = []
    for pkg in ["pypinyin", "g2p_en", "soundfile", "librosa", "omegaconf"]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[4/4] 缺少依赖: {', '.join(missing)}")
    else:
        print("[4/4] 所有依赖已就绪 ... OK")

    print("\n环境检查完毕。")


def step1_prepare(args):
    """第一步：准备数据。

    将原始音频整理成训练格式，提取特征，生成 filelist。
    """
    audio_dir = Path(args.audio_dir)
    output_dir = Path(args.output_dir)

    print("=" * 60)
    print("  第一步：数据准备")
    print("=" * 60)

    # --- 检查目录结构 ---
    if not audio_dir.exists():
        print(f"\n错误: 音频目录不存在: {audio_dir}")
        print("\n请按以下结构组织数据:")
        print("  data/raw/")
        print("    speaker_001/     <- 每个说话人一个文件夹")
        print("      001.wav")
        print("      002.wav")
        print("    speaker_002/")
        print("      001.wav")
        print("    ...")
        print(f"\n至少需要 2 个说话人目录 (说话人越多，克隆效果越好)")
        return

    # 统计数据
    speakers = [d for d in audio_dir.iterdir() if d.is_dir()]
    if len(speakers) == 0:
        print(f"\n错误: {audio_dir} 下没有子目录")
        print("请将每个说话人的音频放在单独的子目录中")
        return

    total_files = 0
    for spk_dir in speakers:
        n = len(list(spk_dir.rglob("*.wav")) + list(spk_dir.rglob("*.flac")) + list(spk_dir.rglob("*.mp3")))
        total_files += n
        print(f"  {spk_dir.name}: {n} 个音频文件")

    print(f"\n共 {len(speakers)} 个说话人, {total_files} 个音频文件")

    if len(speakers) < 2:
        print("\n警告: 只有 1 个说话人。语音克隆模型需要多说话人数据来学习")
        print("       '如何区分和模拟不同声音' 的能力。")
        print("       建议至少准备 10+ 说话人的数据。")
        print("       如果你只有 1 个人的数据，可以搭配公开数据集一起用。\n")

    # --- 预处理 ---
    print(f"\n开始预处理 → {output_dir}")
    from voiceforge.data.preprocessor import preprocess_dataset

    preprocess_dataset(
        audio_dir=str(audio_dir),
        output_dir=str(output_dir),
        sample_rate=22050,
        n_mels=80,
    )

    # --- 划分 filelist ---
    filelist_path = output_dir / "filelist.txt"
    if filelist_path.exists():
        lines = filelist_path.read_text(encoding="utf-8").strip().split("\n")
        lines = [l for l in lines if l.strip()]
        random.seed(42)
        random.shuffle(lines)

        split = max(1, int(len(lines) * 0.95))
        train_lines = lines[:split]
        val_lines = lines[split:] if split < len(lines) else lines[-1:]

        filelists_dir = Path("data/filelists")
        filelists_dir.mkdir(parents=True, exist_ok=True)

        (filelists_dir / "train.txt").write_text("\n".join(train_lines), encoding="utf-8")
        (filelists_dir / "val.txt").write_text("\n".join(val_lines), encoding="utf-8")
        # 说话人识别用同样的 filelist (只需要音频路径和说话人ID)
        (filelists_dir / "speaker_train.txt").write_text("\n".join(train_lines), encoding="utf-8")
        (filelists_dir / "speaker_val.txt").write_text("\n".join(val_lines), encoding="utf-8")

        print(f"\n训练集: {len(train_lines)} 条 → data/filelists/train.txt")
        print(f"验证集: {len(val_lines)} 条 → data/filelists/val.txt")

    print("\n第一步完成！接下来运行:")
    print("  python quick_start.py step2_train_encoder")


def step2_train_encoder(args):
    """第二步：训练说话人编码器。

    这是最重要的模型，它学会把任意语音 → 256维声纹向量。
    有了它，模型才能 '听出' 一个人的声音特征。
    """
    print("=" * 60)
    print("  第二步：训练说话人编码器 (GE2E)")
    print("=" * 60)
    print()
    print("  这个模型学习的是：")
    print("    输入: 一段语音 (mel 频谱)")
    print("    输出: 256 维声纹向量")
    print("    目标: 同一人的向量接近，不同人的向量远离")
    print()

    import torch
    from torch.utils.data import DataLoader

    from voiceforge.data.collate import pad_collate
    from voiceforge.data.speaker_dataset import SpeakerDataset
    from voiceforge.models.speaker_encoder.ge2e import GE2ELoss, GE2ESpeakerEncoder
    from voiceforge.utils.logging import get_logger

    logger = get_logger("train_encoder")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  设备: {device}")

    # 参数
    max_steps = args.max_steps
    batch_size = args.batch_size
    lr = args.lr
    save_interval = args.save_interval

    # 数据
    filelist = "data/filelists/speaker_train.txt"
    if not Path(filelist).exists():
        print(f"\n错误: {filelist} 不存在，请先运行 step1_prepare")
        return

    dataset = SpeakerDataset(filelist, sample_rate=22050, num_frames=300)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        collate_fn=pad_collate, num_workers=2, drop_last=True,
    )

    # 模型
    model = GE2ESpeakerEncoder(n_mels=80, hidden_dim=256, embedding_dim=256).to(device)
    ge2e_loss = GE2ELoss().to(device)
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(ge2e_loss.parameters()), lr=lr,
    )

    param_count = sum(p.numel() for p in model.parameters())
    print(f"  模型参数量: {param_count:,}")
    print(f"  训练步数: {max_steps}")
    print(f"  批大小: {batch_size}")
    print(f"  学习率: {lr}")
    print()

    # 检查点目录
    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 训练循环
    model.train()
    step = 0
    running_loss = 0.0

    # 估算 N 和 M (说话人数和每人语句数)
    # 简化处理：将 batch 视为 N 个说话人各 1 条
    n_speakers = batch_size
    n_utts = 1

    # 如果 batch_size 够大，尝试分成 N speakers x M utts
    if batch_size >= 8:
        n_utts = 2
        n_speakers = batch_size // n_utts

    print(f"  GE2E 结构: {n_speakers} speakers x {n_utts} utts/speaker")
    print("-" * 60)

    while step < max_steps:
        for batch in loader:
            mel = batch["mel"].to(device)  # [B, n_mels, T]
            actual_batch = mel.shape[0]

            # 确保 batch 能被 n_speakers * n_utts 整除
            usable = (actual_batch // (n_speakers * n_utts)) * (n_speakers * n_utts)
            if usable == 0:
                continue
            mel = mel[:usable]

            effective_n = n_speakers
            effective_m = n_utts
            if usable < n_speakers * n_utts:
                effective_m = 1
                effective_n = usable

            optimizer.zero_grad()
            embeddings = model(mel)  # [B, 256]

            loss = ge2e_loss(embeddings, effective_n, effective_m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()

            running_loss += loss.item()
            step += 1

            if step % 100 == 0:
                avg_loss = running_loss / 100
                print(f"  Step {step:>6d}/{max_steps} | Loss: {avg_loss:.4f}")
                running_loss = 0.0

            if step % save_interval == 0:
                save_path = ckpt_dir / f"speaker_encoder_step_{step}.pt"
                torch.save(model.state_dict(), save_path)
                print(f"  >> 保存检查点: {save_path}")

            if step >= max_steps:
                break

    # 保存最终模型
    final_path = ckpt_dir / "speaker_encoder.pt"
    torch.save(model.state_dict(), final_path)
    print(f"\n训练完成！模型保存至: {final_path}")
    print("\n接下来运行:")
    print("  python quick_start.py step3_train_tts")


def step3_train_tts(args):
    """第三步：训练 VITS 语音合成模型。

    VITS = VAE + 归一化流 + GAN，端到端从文本生成波形。
    搭配说话人编码器，实现语音克隆。
    """
    print("=" * 60)
    print("  第三步：训练 VITS 语音合成模型")
    print("=" * 60)
    print()
    print("  这个模型学习的是：")
    print("    输入: 文本 (音素) + 声纹向量")
    print("    输出: 波形音频")
    print("    目标: 生成的语音既像目标说话人，发音又准确自然")
    print()

    import torch
    from torch.utils.data import DataLoader

    from voiceforge.data.collate import pad_collate
    from voiceforge.data.tts_dataset import TTSDataset
    from voiceforge.models.speaker_encoder.ge2e import GE2ESpeakerEncoder
    from voiceforge.models.tts.vits.model import VITS
    from voiceforge.models.vocoder.hifigan.discriminator import (
        MultiPeriodDiscriminator,
        MultiScaleDiscriminator,
    )
    from voiceforge.utils.logging import get_logger

    logger = get_logger("train_tts")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  设备: {device}")

    # 参数
    max_steps = args.max_steps
    batch_size = args.batch_size
    lr = args.lr
    save_interval = args.save_interval

    # 检查说话人编码器
    encoder_path = Path("checkpoints/speaker_encoder.pt")
    if not encoder_path.exists():
        print(f"\n错误: 找不到说话人编码器 {encoder_path}")
        print("请先运行 step2_train_encoder")
        return

    # 加载说话人编码器 (冻结)
    speaker_encoder = GE2ESpeakerEncoder(n_mels=80, hidden_dim=256, embedding_dim=256)
    speaker_encoder.load_state_dict(torch.load(str(encoder_path), map_location="cpu", weights_only=True))
    speaker_encoder = speaker_encoder.to(device).eval()
    for p in speaker_encoder.parameters():
        p.requires_grad = False
    print(f"  加载说话人编码器: {encoder_path}")

    # 数据
    filelist = "data/filelists/train.txt"
    if not Path(filelist).exists():
        print(f"\n错误: {filelist} 不存在，请先运行 step1_prepare")
        return

    dataset = TTSDataset(filelist, sample_rate=22050, language="auto")
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        collate_fn=pad_collate, num_workers=2, drop_last=True,
    )

    # 模型 - 使用 speaker encoder 的 embedding 维度
    from voiceforge.text.symbols import SYMBOLS
    n_vocab = len(SYMBOLS)

    generator = VITS(
        n_vocab=n_vocab,
        hidden_channels=192,
        inter_channels=192,
        filter_channels=768,
        n_heads=2,
        n_layers=6,
        gin_channels=256,          # == speaker_encoder embedding_dim
        use_speaker_encoder=True,
    ).to(device)

    mpd = MultiPeriodDiscriminator().to(device)
    msd = MultiScaleDiscriminator().to(device)

    g_params = sum(p.numel() for p in generator.parameters())
    d_params = sum(p.numel() for p in mpd.parameters()) + sum(p.numel() for p in msd.parameters())
    print(f"  生成器参数: {g_params:,}")
    print(f"  判别器参数: {d_params:,}")
    print(f"  训练步数: {max_steps}")
    print(f"  批大小: {batch_size}")
    print()

    opt_g = torch.optim.AdamW(generator.parameters(), lr=lr, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(
        list(mpd.parameters()) + list(msd.parameters()),
        lr=lr, betas=(0.8, 0.99),
    )

    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 训练循环
    generator.train()
    mpd.train()
    msd.train()
    step = 0
    running_loss_g = 0.0

    print("-" * 60)

    while step < max_steps:
        for batch in loader:
            phoneme_ids = batch["phoneme_ids"].to(device)
            phoneme_ids_lengths = batch["phoneme_ids_lengths"].to(device)
            wav = batch["wav"].to(device)
            wav_lengths = batch["wav_lengths"].to(device)

            # 提取说话人嵌入
            from voiceforge.audio.features import FeatureExtractor
            from omegaconf import OmegaConf

            audio_config = OmegaConf.create({
                "sample_rate": 22050, "n_mels": 80, "n_fft": 1024,
                "hop_length": 256, "win_length": 1024, "fmin": 0, "fmax": 8000,
            })
            extractor = FeatureExtractor(audio_config)

            with torch.no_grad():
                mel_for_spk = extractor.mel_spectrogram(wav.squeeze(1)).to(device)
                speaker_embed = speaker_encoder(mel_for_spk)  # [B, 256]

            # --- 生成器前向 ---
            opt_g.zero_grad()
            try:
                outputs = generator(
                    phoneme_ids, phoneme_ids_lengths,
                    wav.squeeze(1), wav_lengths,
                    speaker_embed=speaker_embed,
                )
                # 简化 loss: 使用模型返回的各项 loss
                loss_g = outputs.get("loss", torch.tensor(0.0, device=device))
                if loss_g.requires_grad:
                    loss_g.backward()
                    torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
                    opt_g.step()
            except Exception as e:
                logger.warning(f"Step {step}: generator error: {e}")
                loss_g = torch.tensor(0.0)

            running_loss_g += loss_g.item()
            step += 1

            if step % 100 == 0:
                avg = running_loss_g / 100
                print(f"  Step {step:>6d}/{max_steps} | G Loss: {avg:.4f}")
                running_loss_g = 0.0

            if step % save_interval == 0:
                save_path = ckpt_dir / f"vits_step_{step}.pt"
                torch.save(generator.state_dict(), save_path)
                print(f"  >> 保存检查点: {save_path}")

            if step >= max_steps:
                break

    # 保存最终模型
    final_path = ckpt_dir / "tts_model.pt"
    torch.save(generator.state_dict(), final_path)

    # 保存 config.json 供 Pipeline 加载
    config = {
        "speaker_encoder_type": "ge2e",
        "tts_type": "vits",
        "n_vocab": n_vocab,
        "hidden_channels": 192,
        "inter_channels": 192,
        "filter_channels": 768,
        "n_heads": 2,
        "n_layers": 6,
        "gin_channels": 256,
    }
    with open(ckpt_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\n训练完成！模型保存至: {final_path}")
    print("\n接下来就可以克隆声音了:")
    print('  python quick_start.py step4_clone --text "你好世界" --speaker a同学.wav')


def step4_clone(args):
    """第四步：语音克隆！

    用训练好的模型，输入一段参考音频 + 文本 → 输出模仿该声音的语音。
    """
    print("=" * 60)
    print("  第四步：语音克隆")
    print("=" * 60)

    import torch

    ckpt_dir = Path(args.model_dir)

    # 检查模型文件
    encoder_path = ckpt_dir / "speaker_encoder.pt"
    tts_path = ckpt_dir / "tts_model.pt"

    if not encoder_path.exists():
        print(f"\n错误: 找不到 {encoder_path}")
        print("请先完成 step2 和 step3 的训练")
        return
    if not tts_path.exists():
        print(f"\n错误: 找不到 {tts_path}")
        print("请先完成 step3 的训练")
        return

    speaker_file = args.speaker
    if not Path(speaker_file).exists():
        print(f"\n错误: 参考音频不存在: {speaker_file}")
        return

    text = args.text
    output_path = args.output

    print(f"\n  参考音频: {speaker_file}")
    print(f"  合成文本: {text}")
    print(f"  输出路径: {output_path}")

    # 加载模型
    print("\n加载模型...")
    from voiceforge.models.speaker_encoder.ge2e import GE2ESpeakerEncoder
    from voiceforge.models.tts.vits.model import VITS
    from voiceforge.text.symbols import SYMBOLS
    from voiceforge.inference.synthesizer import Synthesizer

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Speaker Encoder
    speaker_encoder = GE2ESpeakerEncoder(n_mels=80, hidden_dim=256, embedding_dim=256)
    speaker_encoder.load_state_dict(torch.load(str(encoder_path), map_location="cpu", weights_only=True))

    # TTS Model
    config_path = ckpt_dir / "config.json"
    model_kwargs = {}
    if config_path.exists():
        with open(config_path) as f:
            model_kwargs = json.load(f)

    tts_model = VITS(
        n_vocab=model_kwargs.get("n_vocab", len(SYMBOLS)),
        hidden_channels=model_kwargs.get("hidden_channels", 192),
        inter_channels=model_kwargs.get("inter_channels", 192),
        filter_channels=model_kwargs.get("filter_channels", 768),
        n_heads=model_kwargs.get("n_heads", 2),
        n_layers=model_kwargs.get("n_layers", 6),
        gin_channels=model_kwargs.get("gin_channels", 256),
        use_speaker_encoder=True,
    )
    tts_model.load_state_dict(torch.load(str(tts_path), map_location="cpu", weights_only=True))

    # 合成
    print("合成中...")
    synthesizer = Synthesizer(
        tts_model=tts_model,
        speaker_encoder=speaker_encoder,
        device=device,
        language="auto",
    )

    wav = synthesizer.synthesize(
        text=text,
        speaker=speaker_file,
        speed=args.speed,
    )

    # 保存
    from voiceforge.audio.io import save_wav
    save_wav(output_path, wav, sr=22050)

    print(f"\n语音克隆完成！输出文件: {output_path}")
    print(f"  时长: {len(wav) / 22050:.2f} 秒")

    # 也可以换一个人的声音
    print("\n" + "-" * 60)
    print("  想模拟另一个人？只需换一个参考音频:")
    print(f'  python quick_start.py step4_clone --text "{text}" --speaker 另一个人.wav')
    print()
    print("  模型不需要重新训练！它已经学会了 '从任意音频提取声纹' 的能力。")


def main():
    parser = argparse.ArgumentParser(
        description="VoiceForge 快速入门：从零训练语音克隆模型",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
操作步骤:
  step0_check           检查环境
  step1_prepare         准备数据 (整理音频 → 提取特征 → 生成 filelist)
  step2_train_encoder   训练说话人编码器 (学习声纹提取)
  step3_train_tts       训练 VITS 语音合成 (学习文本→语音生成)
  step4_clone           语音克隆 (给一段录音 + 文本 → 输出该声音的语音)

典型流程:
  1. 准备多说话人数据 → data/raw/speaker_xxx/*.wav
  2. python quick_start.py step0_check
  3. python quick_start.py step1_prepare --audio-dir data/raw
  4. python quick_start.py step2_train_encoder --max-steps 10000
  5. python quick_start.py step3_train_tts --max-steps 50000
  6. python quick_start.py step4_clone --text "你好" --speaker a同学.wav
""",
    )

    subparsers = parser.add_subparsers(dest="step", help="执行步骤")

    # step0
    subparsers.add_parser("step0_check", help="检查环境")

    # step1
    p1 = subparsers.add_parser("step1_prepare", help="数据准备")
    p1.add_argument("--audio-dir", default="data/raw", help="原始音频目录 (默认: data/raw)")
    p1.add_argument("--output-dir", default="data/processed", help="输出目录 (默认: data/processed)")

    # step2
    p2 = subparsers.add_parser("step2_train_encoder", help="训练说话人编码器")
    p2.add_argument("--max-steps", type=int, default=10000, help="训练步数 (默认: 10000)")
    p2.add_argument("--batch-size", type=int, default=16, help="批大小 (默认: 16)")
    p2.add_argument("--lr", type=float, default=1e-4, help="学习率 (默认: 1e-4)")
    p2.add_argument("--save-interval", type=int, default=2000, help="保存间隔 (默认: 2000 步)")

    # step3
    p3 = subparsers.add_parser("step3_train_tts", help="训练 VITS 语音合成")
    p3.add_argument("--max-steps", type=int, default=50000, help="训练步数 (默认: 50000)")
    p3.add_argument("--batch-size", type=int, default=8, help="批大小 (默认: 8)")
    p3.add_argument("--lr", type=float, default=2e-4, help="学习率 (默认: 2e-4)")
    p3.add_argument("--save-interval", type=int, default=5000, help="保存间隔 (默认: 5000 步)")

    # step4
    p4 = subparsers.add_parser("step4_clone", help="语音克隆")
    p4.add_argument("--text", required=True, help="要合成的文本")
    p4.add_argument("--speaker", required=True, help="参考音频路径 (.wav)")
    p4.add_argument("--output", default="output_cloned.wav", help="输出路径 (默认: output_cloned.wav)")
    p4.add_argument("--speed", type=float, default=1.0, help="语速 (默认: 1.0)")
    p4.add_argument("--model-dir", default="checkpoints", help="模型目录 (默认: checkpoints)")

    args = parser.parse_args()

    if args.step is None:
        parser.print_help()
        return

    steps = {
        "step0_check": step0_check,
        "step1_prepare": step1_prepare,
        "step2_train_encoder": step2_train_encoder,
        "step3_train_tts": step3_train_tts,
        "step4_clone": step4_clone,
    }
    steps[args.step](args)


if __name__ == "__main__":
    main()
