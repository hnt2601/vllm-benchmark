docker run -it --net=host --rm \
    -e HF_TOKEN={{HF_TOKEN}} \
    nvcr.io/nvidia/tritonserver:25.04-py3-sdk

genai-perf profile \
  -m gemma-3-27b-it \
  --endpoint-type chat \
  --request-count 1000 \
  --synthetic-input-tokens-mean 1200 \
  --synthetic-input-tokens-stddev 0 \
  --output-tokens-mean 500 \
  --output-tokens-stddev 0 \
  --concurrency 70 \
  --tokenizer google/gemma-2-27b-it \
  --url https://mkp-api.fptcloud.com \
  -- -H "Authorization: Bearer sk-tZm6qcIe6M_eLuNEK3H7DQ"


genai-perf profile \
  -m gemma-3-27b-it-fai \
  --endpoint-type chat \
  --request-count 1000 \
  --synthetic-input-tokens-mean 1200 \
  --synthetic-input-tokens-stddev 0 \
  --output-tokens-mean 500 \
  --output-tokens-stddev 0 \
  --concurrency 70 \
  --tokenizer google/gemma-2-27b-it \
  --url https://mkp-api.fptcloud.com \
  -- -H "Authorization: Bearer sk-tZm6qcIe6M_eLuNEK3H7DQ"