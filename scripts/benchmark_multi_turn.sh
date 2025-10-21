MODEL_PATH=openai/gpt-oss-20b
DATASET_PATH=dataset/sharegpt_conv_128.json
SERVE_MODEL=gpt-oss-20b
HOST=localhost
PORT=4000
URL=http://${HOST}:${PORT}
API_KEY=sk-6qKqxRpKh3MKtlsSd32RYg
ENDPOINT=${ENDPOINT:-/v1/responses}  # Default endpoint, can be overridden
PAYLOAD_FORMAT=${PAYLOAD_FORMAT:-}  # Optional: "messages" or "input", auto-detect if empty

# Create result directory if not exists
mkdir -p results/$(basename $SERVE_MODEL)

# for request_rate in 512 256 128 96 80 64 48 40 32 24 20 16 8 4; do
for request_rate in 512; do
    echo "Running vLLM bench serve with Request Rate=$request_rate, Endpoint=$ENDPOINT, Payload Format=${PAYLOAD_FORMAT:-auto}"
    
    # Build command with optional payload-format
    CMD="python3 vllm/benchmarks/multi_turn/benchmark_serving_multi_turn.py \
        --model $MODEL_PATH \
        --url $URL \
        --api-key $API_KEY \
        --endpoint $ENDPOINT \
        --served-model-name $SERVE_MODEL \
        --request-rate $request_rate \
        --input-file $DATASET_PATH \
        --num-clients 2 \
        --max-active-conversations 6 \
        --payload-format $PAYLOAD_FORMAT \
        --excel-output \
        --seed 12345 \
        | tee results/$(basename $SERVE_MODEL)/$(basename $SERVE_MODEL)_log_multi_turn.txt"
    
    # Run the command
    eval $CMD
done