# TTS Benchmark Script for Common Voice Vietnamese
# This script benchmarks Text-to-Speech models using Common Voice Vietnamese dataset

DATASET_NAME=hf
DATASET_PATH=mozilla-foundation/common_voice_17_0
HF_SUBSET=vi
HF_SPLIT=train
LOCAL_MODEL=FPT.AI-TTS
SERVE_MODEL=FPT.AI-TTS
HOST=localhost
PORT=8000
BACKEND=openai-audio
ENDPOINT=/v1/chat/completions

# TTS-specific parameters
MAX_TEXT_LENGTH=200
MIN_TEXT_LENGTH=10

# Create result directory if not exists
mkdir -p results/$(basename $SERVE_MODEL)

echo "Starting TTS benchmark for Common Voice Vietnamese dataset..."
echo "Model: $SERVE_MODEL"
echo "Dataset: $DATASET_PATH (subset: $HF_SUBSET, split: $HF_SPLIT)"
echo "Backend: $BACKEND"
echo "Max text length: $MAX_TEXT_LENGTH characters"
echo "Min text length: $MIN_TEXT_LENGTH characters"
echo ""

for request_rate in 512 256 128 96 80 64 48 40 32 24 20 16 8 4; do
    echo "Running benchmark with request rate: $request_rate requests/second"
    
    python3 vllm/benchmarks/benchmark_serving.py \
        --backend $BACKEND \
        --endpoint $ENDPOINT \
        --dataset-name $DATASET_NAME \
        --dataset-path $DATASET_PATH \
        --hf-subset $HF_SUBSET \
        --hf-split $HF_SPLIT \
        --model $LOCAL_MODEL \
        --served-model-name $SERVE_MODEL \
        --request-rate $request_rate \
        --host $HOST \
        --port $PORT \
        --num-prompts 1000 \
        --trust-remote-code \
        --save-result \
        --result-filename results/$(basename $SERVE_MODEL)/$(basename $SERVE_MODEL)-tts-request_rate${request_rate}.json \
        --seed 12345 | tee results/$(basename $SERVE_MODEL)/$(basename $SERVE_MODEL)-tts_log.txt
    
    echo "Completed benchmark for request rate: $request_rate"
    echo "----------------------------------------"
done

echo "TTS benchmark completed!"
echo "Results saved in: results/$(basename $SERVE_MODEL)/"