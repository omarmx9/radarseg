.PHONY: download extract prepare explore train train-no-vel eval eval-viz

PYTHON  := python3
SCRIPTS := scripts
DATA    := $(HOME)/Autonomy/radarseg/data/radarscenes

download:
	bash $(SCRIPTS)/download.sh

# unzip the downloaded archive (run once after download completes)
extract:
	@ZIP="$(DATA)/RadarScenes.zip"; \
	if [ ! -f "$$ZIP" ]; then echo "Not found: $$ZIP  --  run: make download"; exit 1; fi; \
	echo "Extracting $$ZIP ..."; \
	cd $(DATA) && unzip -q "$$ZIP"; \
	echo "Done -- run: make prepare"

prepare:
	$(PYTHON) $(SCRIPTS)/prepare.py

explore:
	$(PYTHON) $(SCRIPTS)/explore.py $(ARGS)

# train with all 5 features: x, y, z, vr_compensated, rcs
train:
	$(PYTHON) $(SCRIPTS)/train.py

# ablation: drop vr channel to measure Doppler contribution
train-no-vel:
	$(PYTHON) $(SCRIPTS)/train.py --no-velocity

eval:
	$(PYTHON) $(SCRIPTS)/train.py --eval-only

# model-output report: confusion matrix, per-class IoU, feature space, error BEV
# → work_dirs/viz/eval_report.png + eval_errors.png
eval-viz:
	$(PYTHON) $(SCRIPTS)/visualize_eval.py $(ARGS)
