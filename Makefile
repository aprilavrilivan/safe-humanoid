PYTHON ?= python3
BATCH ?= time-safe-v1

.PHONY: test test-sim doctor smoke smoke-safety smoke-scenarios smoke-projection smoke-safe-rl smoke-frequency-safe-rl train train-safe safe-plan safe-status frequency-plan frequency-status safe-plot

test:
	$(PYTHON) -m unittest discover -s tests/unit -v

test-sim:
	$(PYTHON) -m unittest discover -s tests/sim -v

doctor:
	$(PYTHON) scripts/doctor.py

smoke:
	$(PYTHON) scripts/smoke_env.py --headless --num-envs 4 --steps 32

smoke-safety:
	$(PYTHON) scripts/smoke_safety.py --headless --num-envs 2 --steps 64

smoke-scenarios:
	$(PYTHON) -m unittest discover -s tests/sim -p test_scenarios.py -v

smoke-projection:
	$(PYTHON) scripts/smoke_action_projection.py --headless --mode position_target_rate_torque --num-envs 2 --steps 16

smoke-safe-rl:
	$(PYTHON) scripts/train_time_safe_rl.py --headless --scenario nominal --num-envs 16 --max-iterations 2

smoke-frequency-safe-rl:
	$(PYTHON) scripts/smoke_time_cost.py --headless --profile load_hf --num-envs 2 --steps 16
	$(PYTHON) scripts/train_time_safe_rl.py --headless --scenario nominal --num-envs 16 --max-iterations 2 --safe-rl-config configs/experiments/velocity_load_hf_safe_rl.yaml

train:
	$(PYTHON) scripts/train.py --scenario nominal --num-envs 512

train-safe:
	$(PYTHON) scripts/train_time_safe_rl.py --scenario nominal --num-envs 512

safe-plan:
	$(PYTHON) scripts/safe_experiment_matrix.py plan --batch-name $(BATCH)

safe-status:
	$(PYTHON) scripts/safe_experiment_matrix.py status --batch-name $(BATCH)

frequency-plan:
	$(PYTHON) scripts/safe_experiment_matrix.py plan --batch-name $(BATCH) --manifest configs/experiments/velocity_frequency_safe_matrix.yaml --methods ppo_lagrangian_hf ppo_lagrangian_load_hf

frequency-status:
	$(PYTHON) scripts/safe_experiment_matrix.py status --batch-name $(BATCH) --manifest configs/experiments/velocity_frequency_safe_matrix.yaml --methods ppo_lagrangian_hf ppo_lagrangian_load_hf

safe-plot:
	$(PYTHON) scripts/plot_safe_rl_results.py --evaluation-root outputs/safe_matrix/$(BATCH) --output results/locomotion_baselines/time_safe_v1_final
