export PKQ_PYTHON="3.10"
export PKQ_SERVER_NAME=berzeliushopper
export PKQ_GPU_NUM=1
export PKQ_NODES_NUM=1
export PKQ_RUN_TIME="3-00:00:00"
export PKQ_SLURM_FILE=slurm.sh
export PKQ_RUN_COMMAND="torchrun --nproc_per_node=${PKQ_GPU_NUM} experiments/run_shared_finetune.py --config train_configs/shared/MetaLlama3.1-mntp-shared-L16_26.json --hard_negatives_file ${PKQ_DATA_DIR}/reranker_parts/ --per_device_train_batch_size 32 --gradient_accumulation_steps 4"
