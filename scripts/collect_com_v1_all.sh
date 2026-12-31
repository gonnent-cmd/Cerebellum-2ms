#!/usr/bin/env bash
# Full com_v1 collection: identical collectors/seeds as merged v3
# composition + 3 perturbation batches. Serial, skip-if-exists so a
# restart/relaunch resumes at the first missing source (per-cell
# partials inside collectors resume finer).
set -u
cd /home/hatch/workspace/robot-control-training
PY=.venv-mujoco/bin/python
run() {  # run <outfile> <cmd...>
  local out="$1"; shift
  if [ -f "$out" ]; then echo "skip existing $out"; return 0; fi
  echo "=== collect $out : $* ==="
  "$@" || { echo "FAILED $out"; exit 1; }
}
run data/g1_babbling_v1_com_v1.npz $PY -u -m scripts.collect_mujoco_data --body g1 --episodes 400 --max-steps 1000 --target-vx-min 0.0 --seed 0 --com-v1 --out data/g1_babbling_v1_com_v1.npz
run data/g1_stage3_curriculum_v1_com_v1.npz $PY -u scripts/collect_stage3_curriculum.py --episodes-per-cell 25 --seed 0 --com-v1 --out data/g1_stage3_curriculum_v1_com_v1.npz
run data/g1_babbling_v2_com_v1.npz $PY -u -m scripts.collect_mujoco_data --body g1 --episodes 400 --max-steps 1000 --target-vx-min 0.0 --seed 101 --com-v1 --out data/g1_babbling_v2_com_v1.npz
run data/g1_stage3_curriculum_v2_com_v1.npz $PY -u scripts/collect_stage3_curriculum.py --episodes-per-cell 25 --seed 101 --com-v1 --out data/g1_stage3_curriculum_v2_com_v1.npz
run data/g1_phase3_push_v1_com_v1.npz $PY -u scripts/collect_phase3_push.py --episodes-per-cell 25 --seed 20261219 --com-v1 --out data/g1_phase3_push_v1_com_v1.npz
run data/g1_phase3_initstate_v1_com_v1.npz $PY -u scripts/collect_phase3_initstate.py --episodes-per-cell 40 --seed 20261221 --com-v1 --out data/g1_phase3_initstate_v1_com_v1.npz
run data/g1_phase3_domain_v1_com_v1.npz $PY -u scripts/collect_phase3_domain.py --episodes-per-cell 40 --seed 20261223 --com-v1 --out data/g1_phase3_domain_v1_com_v1.npz
run data/g1_phase3_curriculum_v1_com_v1.npz $PY -u scripts/collect_phase3_curriculum.py --episodes-per-cell 40 --seed 20261225 --com-v1 --out data/g1_phase3_curriculum_v1_com_v1.npz
run data/g1_phase3_target_v1_com_v1.npz $PY -u scripts/collect_phase3_target.py --episodes-per-cell 60 --seed 20261227 --com-v1 --out data/g1_phase3_target_v1_com_v1.npz
run data/g1_com_perturb_mass_v1.npz $PY -u scripts/collect_com_perturb.py --mode mass --episodes-per-cell 30 --seed 20261229 --out data/g1_com_perturb_mass_v1.npz
run data/g1_com_perturb_passive_v1.npz $PY -u scripts/collect_com_perturb.py --mode passive --episodes-per-cell 30 --seed 20261230 --out data/g1_com_perturb_passive_v1.npz
run data/g1_com_perturb_missing_v1.npz $PY -u scripts/collect_com_perturb.py --mode missing --episodes-per-cell 30 --seed 20261231 --out data/g1_com_perturb_missing_v1.npz
echo "=== ALL COLLECTION DONE ==="
