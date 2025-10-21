DATASET_NAME=random
# DATASET_NAME=burstgpt
# DATASET_PATH=BurstGPT_without_fails_2.csv
# DATASET_NAME=sharegpt
# DATASET_PATH=ShareGPT_V3_unfiltered_cleaned_split.json
LOCAL_MODEL=meta-llama/Llama-3.1-8B-Instruct
SERVE_MODEL=meta-llama/Llama-3.1-8B-Instruct
HOST=localhost
PORT=8000
INPUT_LENGTH=10000
OUTPUT_LENGTH=1000
MIN_CACHE_HIT_PCT=10
PREFIX_LENGTH=$(( INPUT_LENGTH * MIN_CACHE_HIT_PCT / 100 ))
SERVICE_NAME=lmcache


# for request_rate in 512 256 128 96 80 64 48 40 32 24 20 16 8 4; do
for request_rate in 4; do
    echo "Running vLLM bench serve with Request Rate=$request_rate"
    vllm bench serve \
        --dataset-name $DATASET_NAME \
        --random-input-len $INPUT_LENGTH \
        --random-output-len $OUTPUT_LENGTH \
        --random-prefix-len $PREFIX_LENGTH \
        --model $LOCAL_MODEL \
        --request-rate $request_rate \
        --served-model-name $SERVE_MODEL \
        --host $HOST \
        --port $PORT \
        --num-prompts 100 \
        --save-result \
        --result-filename ${SERVICE_NAME}-$(basename $SERVE_MODEL)-request_rate${request_rate}.json \
        --seed 12345 | tee -a ${SERVICE_NAME}-$(basename $SERVE_MODEL)_log.txt
done

# for request_rate in 4; do
#     echo "Running vLLM bench serve with Request Rate=$request_rate"
#     vllm bench serve \
#         --dataset-name $DATASET_NAME \
#         --dataset-path $DATASET_PATH \
#         --model $LOCAL_MODEL \
#         --request-rate $request_rate \
#         --served-model-name $SERVE_MODEL \
#         --host $HOST \
#         --port $PORT \
#         --num-prompts 1000 \
#         --save-result \
#         --result-filename ${SERVICE_NAME}-$(basename $SERVE_MODEL)-request_rate${request_rate}.json \
#         --seed 12345 | tee -a ${SERVICE_NAME}-$(basename $SERVE_MODEL)_log.txt
# done