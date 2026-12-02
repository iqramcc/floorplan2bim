PYTHON ?= .venv/bin/python
RUN ?= checkpoints/hrnet_seed8964
CKPT ?= $(RUN)/best.pt
OUT ?= results/segmentation-val.json

.PHONY: help doctor audit cache weights preview shapes overfit train resume eval-val eval-test test smoke jetson web test-web studio test-studio
help:
	@echo "doctor audit cache weights preview shapes overfit train resume eval-val eval-test test smoke jetson web test-web"
	@echo "Override PYTHON, RUN, CKPT, OUT; training configuration uses FP_* environment variables."
	@echo "studio: open Training Studio without starting a run; test-studio: browser integration test"
doctor:
	$(PYTHON) -m src.doctor
audit:
	$(PYTHON) -m src.audit_labels --split all
cache:
	$(PYTHON) -m src.build_lmdb --dataset cubicasa5k
weights:
	$(PYTHON) -m src.download_model
preview:
	$(PYTHON) -m src.sanity_checks --check svg
shapes:
	$(PYTHON) -m src.sanity_checks --check shapes
overfit:
	$(PYTHON) -m src.doctor --require-cache
	$(PYTHON) -m src.sanity_checks --check overfit
train:
	$(PYTHON) -m src.doctor --require-cuda --require-cache
	FP_CKPT_DIR=$(RUN) $(PYTHON) -u -m src.train
resume:
	$(PYTHON) -m src.doctor --require-cuda --require-cache
	FP_CKPT_DIR=$(RUN) $(PYTHON) -u -m src.train --resume
eval-val:
	$(PYTHON) -m src.evaluate --ckpt $(CKPT) --split val --out $(OUT)
eval-test:
	$(PYTHON) -m src.evaluate --ckpt $(CKPT) --split test --out $(OUT)
test:
	$(PYTHON) -m unittest discover -s tests -v

smoke:
	OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $(PYTHON) -m scripts.smoke_hrnet

jetson:
	FP_PYTHON=$(PYTHON) bash scripts/train_jetson.sh --run $(RUN)
web:
	$(PYTHON) web2/run.py --checkpoint $(CKPT)
test-web:
	$(PYTHON) -m scripts.test_web_browser
studio:
	FP_PYTHON=$(PYTHON) bash scripts/train_dashboard.sh --no-train
test-studio:
	$(PYTHON) -m scripts.test_training_dashboard
