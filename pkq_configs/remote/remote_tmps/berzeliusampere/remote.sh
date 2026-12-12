
set -e
# set following vars based on your setting, and then make sure this repo is cloned to /proj/berzelius-aiics-real/users/x_jinma/project_remote_pkq/llm2vec_pikaq
export RUN_DIR_HOME=
export RUN_PROJ=

cd ${RUN_DIR_HOME}/project_remote_pkq/${RUN_PROJ}
export PKQ_PYTHON="3.10"
export PKQ_SERVER_NAME=berzeliusampere
export PKQ_GPU_NUM=2
export PKQ_NODES_NUM=1
export PKQ_RUN_TIME="3-00:00:00"
export PKQ_SLURM_FILE=slurm.sh
export PKQ_RUN_COMMAND="python experiments/mteb_eval_qrouter_forced.py --trained_checkpoint_path ${PKQ_DATA_DIR}/backup/20261208193502/output/qrouter_sup/Meta-Llama-3.1-8B-msmarco-mntp-L16+26-r10/checkpoint-3929 --force_layer 26 --task_name SciFact NFCorpus ArguAna SCIDOCS --query_top_k 40 --doc_top_k 400"
