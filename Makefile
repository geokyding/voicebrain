.PHONY: install dev test lint clean preprocess train-spk train-tts train-vc demo

install:
	pip install -e .

dev:
	pip install -e ".[dev,demo,export]"

test:
	pytest tests/ -v --cov=voiceforge

lint:
	ruff check voiceforge/ scripts/ tools/ tests/

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	find . -type f -name "*.pyc" -delete 2>/dev/null; true
	rm -rf build/ dist/ *.egg-info

preprocess:
	python scripts/preprocess.py --config configs/base.yaml

train-spk:
	python scripts/train_speaker_encoder.py --config configs/speaker/ecapa_tdnn.yaml

train-tts:
	python scripts/train_tts.py --config configs/tts/vits_base.yaml

train-vc:
	python scripts/train_vc.py --config configs/vc/autovc.yaml

demo:
	python tools/demo_gradio.py
