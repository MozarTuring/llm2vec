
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
export PKQ_RUN_COMMAND="torchrun --nproc_per_node=${PKQ_GPU_NUM} experiments/run_qrouter_sup_finetune.py --config train_configs/qrouter_sup/MetaLlama3.1-mntp-qrouter-sup-L16_26.json --hard_negatives_file ${PKQ_DATA_DIR}/reranker_parts/ --per_device_train_batch_size 32 --gradient_accumulation_steps 4"
