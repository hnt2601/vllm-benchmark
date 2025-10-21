DATASET_NAME=random
LOCAL_MODEL=google/gemma-3-27b-it
SERVE_MODEL=gemma-3-27b-it-fai
BASE_URL=https://mkp-api.fptcloud.com
INPUT_LENGTH=1200
OUTPUT_LENGTH=500
PREFIX_LENGTH=0
# API_KEY will be read from FPT_API_KEY environment variable
# Set it before running: export FPT_API_KEY=your-valid-api-key

# Create result directory if not exists
mkdir -p results/$(basename $SERVE_MODEL)

for request_rate in 128; do
    echo "Running vLLM bench serve with Request Rate=$request_rate"
    
    # Build command with optional payload-format
    CMD="python3 vllm/benchmarks/benchmark_serving.py \
        --backend openai-chat \
        --dataset-name $DATASET_NAME \
        --random-input-len $INPUT_LENGTH \
        --random-output-len $OUTPUT_LENGTH \
        --random-prefix-len $PREFIX_LENGTH \
        --model $LOCAL_MODEL \
        --request-rate $request_rate \
        --served-model-name $SERVE_MODEL \
        --base-url $BASE_URL \
        --endpoint /v1/chat/completions \
        --num-prompts 1000 \
        --save-result \
        --result-filename results/$(basename $SERVE_MODEL)/$(basename $SERVE_MODEL)-request_rate${request_rate}.json \
        --seed 12345 | tee results/$(basename $SERVE_MODEL)/$(basename $SERVE_MODEL)_log.txt"

    # Run the command
    eval $CMD
done