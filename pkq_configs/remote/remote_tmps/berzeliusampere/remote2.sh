if [[ -z ${PKQ_MODULES} ]]; then
export PKQ_MODULES="Miniforge3 buildenv-gcccuda/12.4.1-gcc13.3.0"
fi
export PKQ_LOGIN_MODULES=${PKQ_MODULES}
module --force purge
module load ${PKQ_LOGIN_MODULES}
PKQTMP=${RUN_DIR_HOME}/pkqcondaenv/pkqbase
if [[ ! -d ${PKQTMP} ]]; then
    conda create -p ${PKQTMP} pip -y
fi
conda activate ${PKQTMP}
which python
python --version
which pip
pip install huggingface_hub
if [ -z ${PKQ_CONDAENV} ]; then
    export PKQ_CONDAENV=${RUN_DIR_HOME}/pkqcondaenv/${RUN_PROJ}${PKQ_ARCH}
    export PKQ_WHEELS=${RUN_DIR_HOME}/pkqwheels/${RUN_PROJ}${PKQ_ARCH}
fi
echo "condaenv path ${PKQ_CONDAENV}"
# /proj (and ~/.cache, a link into it) is NFS, where apptainer pull fails with "stale file handle"; /tmp is too small
export APPTAINER_TMPDIR=/dev/shm/${USER}_apptainer_tmp
mkdir -p ${APPTAINER_TMPDIR}
cd ${PKQ_DATA_DIR}
# hf download Tevatron/msmarco-passage-corpus --repo-type dataset
#
# hf download "meta-llama/Meta-Llama-3.1-8B" --exclude "*.pth"
# hf download "OpenMOSS-Team/Llama3_1-8B-Base-LXR-8x" \
#   --include "Llama3_1-8B-Base-L26R-8x/*"
# hf download "OpenMOSS-Team/Llama3_1-8B-Base-LXR-8x" \
#   --include "Llama3_1-8B-Base-L0R-8x/*"
# hf download "naver/trecdl22-crossencoder-debertav3"
#
# hf download OpenMOSS-Team/Llama3_1-8B-Base-LXR-32x --include "Llama3_1-8B-Base-L26R-32x/*"
# hf download naver/splade-v3

# hf download OpenMOSS-Team/Llama3_1-8B-Base-LXR-32x --include "Llama3_1-8B-Base-L0R-32x/*"

# hf download OpenMOSS-Team/Llama3_1-8B-Base-LXR-32x --include "Llama3_1-8B-Base-L16R-32x/*"

# NP_URL=https://neuronpedia-datasets.s3.us-east-1.amazonaws.com/v1/llama3.1-8b/16-llamascope-res-131k
# NP_DIR=./neuronpedia/16-llamascope-res-131k
# mkdir -p ${NP_DIR}/explanations
# curl -fsS -o ${NP_DIR}/source.jsonl ${NP_URL}/source.jsonl
# i=0
# while true; do
#   code=$(curl -sS -o /dev/null -w '%{http_code}' -I ${NP_URL}/explanations/batch-${i}.jsonl.gz)
#   if [ "${code}" = 404 ]; then break; fi                  # past the last batch
#   if [ "${code}" != 200 ]; then echo "batch-${i}: HTTP ${code}" >&2; exit 1; fi
#   curl -fsS -o ${NP_DIR}/explanations/batch-${i}.jsonl.gz ${NP_URL}/explanations/batch-${i}.jsonl.gz
#   i=$((i + 1))
# done
# echo "downloaded ${i} explanation batches to ${NP_DIR}/explanations"

# hf download Qwen/Qwen2.5-72B-Instruct
hf download Qwen/Qwen2.5-32B-Instruct

rm -rf ${APPTAINER_TMPDIR}; unset APPTAINER_TMPDIR
cd /proj/berzelius-aiics-real/users/x_jinma/project_remote_pkq/llm2vec_pikaq
