"""Data preprocessing script."""

import argparse

from voiceforge.data.preprocessor import preprocess_dataset


def main():
    parser = argparse.ArgumentParser(description="Preprocess audio dataset")
    parser.add_argument("--audio-dir", required=True, help="Raw audio directory")
    parser.add_argument("--output-dir", required=True, help="Output directory for features")
    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument("--n-mels", type=int, default=80)
    parser.add_argument("--filelist-output", default=None, help="Output filelist path")
    args = parser.parse_args()

    preprocess_dataset(
        audio_dir=args.audio_dir,
        output_dir=args.output_dir,
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
        filelist_output=args.filelist_output,
    )


if __name__ == "__main__":
    main()
