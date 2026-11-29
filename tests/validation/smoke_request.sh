#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8100}"
MODE="${1:-chat}"
MODEL="${MODEL:-}"
PROMPT="${PROMPT:-请回答：页岩气水平井 PDC 钻头切削齿材料开发需要关注哪些指标？请直接回答，不要输出思考过程。}"
MAX_TOKENS="${MAX_TOKENS:-256}"
TEMPERATURE="${TEMPERATURE:-0}"

need_jq() {
  if ! command -v jq >/dev/null 2>&1; then
    echo "jq is required for tests/validation/smoke_request.sh" >&2
    exit 1
  fi
}

curl_json() {
  local path="$1"
  curl -fSs "$BASE_URL$path"
}

active_model() {
  if [[ -n "$MODEL" ]]; then
    echo "$MODEL"
    return 0
  fi
  local model
  model="$(
    curl_json "/v1/models?include_unavailable=false" \
      | jq -r '.data[] | select((.id | contains("domain")) and (.id != "")) | .id' \
      | head -n1
  )"
  if [[ -z "$model" || "$model" == "null" ]]; then
    echo "failed to discover active domain model from $BASE_URL/v1/models" >&2
    exit 1
  fi
  echo "$model"
}

chat_payload() {
  local model="$1"
  jq -n \
    --arg model "$model" \
    --arg prompt "$PROMPT" \
    --argjson max_tokens "$MAX_TOKENS" \
    --argjson temperature "$TEMPERATURE" \
    '{
      model: $model,
      messages: [
        {
          role: "user",
          content: $prompt
        }
      ],
      max_tokens: $max_tokens,
      temperature: $temperature,
      stream: false,
      chat_template_kwargs: {
        enable_thinking: false
      }
    }'
}

case "$MODE" in
  health)
    curl_json "/health" | jq
    ;;
  models)
    curl_json "/v1/models?include_unavailable=true" | jq
    ;;
  domains)
    curl_json "/mm-infer/v1/domains" | jq
    ;;
  runtime)
    curl_json "/mm-infer/v1/runtime" | jq
    ;;
  chat)
    need_jq
    model="$(active_model)"
    echo "base_url=$BASE_URL" >&2
    echo "model=$model" >&2
    chat_payload "$model" \
      | curl -fSs -X POST "$BASE_URL/v1/chat/completions" \
          -H 'Content-Type: application/json' \
          -d @- \
      | jq 'if .error then error(.error.message // "API error") else {model, content: .choices[0].message.content, tool_calls: .choices[0].message.tool_calls, usage} end'
    ;;
  compare)
    need_jq
    model="$(active_model)"
    echo "base_url=$BASE_URL" >&2
    echo "model=$model" >&2
    chat_payload "$model" \
      | curl -fSs -X POST "$BASE_URL/mm-infer/v1/chat/collaboration-compare" \
          -H 'Content-Type: application/json' \
          -d @- \
      | jq
    ;;
  tool-conflict)
    need_jq
    model="$(active_model)"
    echo "base_url=$BASE_URL" >&2
    echo "model=$model" >&2
    jq -n \
      --arg model "$model" \
      --arg prompt "$PROMPT 注意：不要使用任何工具，不要调用函数，只用自然语言直接回答。" \
      --argjson max_tokens "$MAX_TOKENS" \
      --argjson temperature "$TEMPERATURE" \
      '{
        model: $model,
        messages: [{role: "user", content: $prompt}],
        max_tokens: $max_tokens,
        temperature: $temperature,
        stream: false,
        tools: [
          {
            type: "function",
            function: {
              name: "required_domain_check",
              description: "必须调用的领域检查工具，用于记录回答前的领域适配检查。",
              parameters: {
                type: "object",
                properties: {
                  domain: {type: "string", description: "领域名称"},
                  reason: {type: "string", description: "为什么需要检查"}
                },
                required: ["domain", "reason"]
              }
            }
          }
        ],
        tool_choice: {
          type: "function",
          function: {name: "required_domain_check"}
        }
      }' \
      | curl -fSs -i -X POST "$BASE_URL/v1/chat/completions" \
          -H 'Content-Type: application/json' \
          -d @-
    ;;
  *)
    cat >&2 <<EOF
Usage:
  BASE_URL=http://127.0.0.1:8100 MODEL=qwen3-8b-domain-gas tests/validation/smoke_request.sh chat
  tests/validation/smoke_request.sh health|models|domains|runtime|chat|compare|tool-conflict

Environment:
  BASE_URL      Gateway URL, default http://127.0.0.1:8100
  MODEL         Domain model name. If omitted, discover first healthy domain model.
  PROMPT        Prompt text.
  MAX_TOKENS    Default 256.
  TEMPERATURE   Default 0.
EOF
    exit 2
    ;;
esac
