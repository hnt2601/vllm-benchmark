DATASET_NAME=hf
DATASET_PATH=mozilla-foundation/common_voice_17_0
HF_SUBSET=vi
HF_SPLIT=train
LOCAL_MODEL=openai/whisper-large-v3-turbo
SERVE_MODEL=whisper-large-v3-turbo
HOST=localhost
PORT=8003
BACKEND=openai-audio
ENDPOINT=/v1/audio/transcriptions

# Create result directory if not exists
mkdir -p results/$(basename $SERVE_MODEL)

for request_rate in 512 256 128 96 80 64 48 40 32 24 20 16 8 4; do
    python3 vllm/benchmarks/benchmark_serving.py \
        --backend $BACKEND \
        --endpoint $ENDPOINT \
        --dataset-name $DATASET_NAME \
        --dataset-path $DATASET_PATH \
        --hf-subset $HF_SUBSET \
        --hf-split $HF_SPLIT\
        --model $LOCAL_MODEL \
        --served-model-name $SERVE_MODEL \
        --request-rate $request_rate \
        --host $HOST \
        --port $PORT \
        --num-prompts 1000 \
        --trust-remote-code \
        --save-result \
        --result-filename results/$(basename $SERVE_MODEL)/$(basename $SERVE_MODEL)-request_rate${request_rate}.json \
        --seed 12345 | tee results/$(basename $SERVE_MODEL)/$(basename $SERVE_MODEL)_log.txt
done