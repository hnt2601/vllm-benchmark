LOCAL_MODEL=BAAI/bge-reranker-v2-m3
SERVE_MODEL=bge-reranker-v2-m3
HOST=localhost
PORT=8005
NUM_PROMPT=1000
NUM_DOCUMENTS=10
ENGINE_TYPE=vllm
DATASET_NAME=sentence-transformers/natural-questions
DATASET_SPLIT=train

# Create result directory if not exists
mkdir -p results/$(basename $SERVE_MODEL)

for request_rate in 20 16 8 4; do
    echo "Running rerank benchmark with Request Rate=$request_rate"
    python3 benchmark_rerank_custom.py \
        --model $SERVE_MODEL \
        --endpoint '/v1/rerank' \
        --request-rate $request_rate \
        --host $HOST \
        --port $PORT \
        --num-prompts $NUM_PROMPT \
        --num-documents $NUM_DOCUMENTS \
        --dataset-name $DATASET_NAME \
        --dataset-split $DATASET_SPLIT \
        --result-filename results/$(basename $SERVE_MODEL)/$(basename $SERVE_MODEL)-request_rate${request_rate}-${ENGINE_TYPE}.json \
        --seed 12345 | tee results/$(basename $SERVE_MODEL)/$(basename $SERVE_MODEL)_${ENGINE_TYPE}.txt
done