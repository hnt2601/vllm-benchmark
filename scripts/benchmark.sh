DATASET_NAME=sharegpt
DATASET_PATH=dataset/ShareGPT_V3_unfiltered_cleaned_split.json
LOCAL_MODEL=openai/gpt-oss-120b
SERVE_MODEL=gpt-oss-120b
HOST=localhost
PORT=8001

# Create result directory if not exists
mkdir -p results/$(basename $SERVE_MODEL)

for request_rate in 512 256 128 96 80 64 48 40 32 24 20 16 8 4 2 1; do
    echo "Running vLLM bench serve with Request Rate=$request_rate"
    vllm bench serve \
        --dataset-name $DATASET_NAME \
        --dataset-path $DATASET_PATH \
        --model $LOCAL_MODEL \
        --request-rate $request_rate \
        --served-model-name $SERVE_MODEL \
        --host $HOST \
        --port $PORT \
        --num-prompts 1000 \
        --save-result \
        --result-filename results/$(basename $SERVE_MODEL)/$(basename $SERVE_MODEL)-request_rate${request_rate}.json \
        --seed 12345 | tee results/$(basename $SERVE_MODEL)/$(basename $SERVE_MODEL)_log.txt
done