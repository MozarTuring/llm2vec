export PKQ_PYTHON="3.10"
export PKQ_SERVER_NAME=berzeliushopper
export PKQ_GPU_NUM=1
export PKQ_NODES_NUM=1
export PKQ_RUN_TIME="3-00:00:00"
export PKQ_SLURM_FILE=slurm.sh
export PKQ_RUN_COMMAND="python experiments/mteb_eval_qrouter.py --trained_checkpoint_path ${PKQ_DATA_DIR}/backup/20261208193502/output/qrouter_sup/Meta-Llama-3.1-8B-msmarco-mntp-L16+26-r10/checkpoint-3929 --task_name SciFact NFCorpus ArguAna SCIDOCS --query_top_k 40 --doc_top_k 400 --output_dir results_routed"
