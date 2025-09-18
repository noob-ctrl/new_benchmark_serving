
for length in {1..8}; do
    echo "stress_${length}k_data begin to run"
    if [ "$length" -eq 8 ]; then
        num_prompts=14
    else
        num_prompts=100
    fi

    python benchmark_serving.py \
        --base_url http://127.0.0.1:8021 \
        --backend vllm \
        --port 80 \
        --num-prompts $num_prompts \
        --model sql-completion \
        --dataset-name custom \
        --dataset-path /apdcephfs_nj7/share_302310709/inference_speed_test/stress_test_data/stress_${length}k_data.jsonl \
        --tokenizer /apdcephfs_nj7/share_302310709/Wedata_SQL_Completion_14b_0819 \
        --max-concurrency 1 \
        --custom-output-len 30 \
        --custom-skip-chat-template \
        --temperature 0.01 \
        --top_p 0.7 \
        --stop '<|endoftext|>' \
        --percentile-metrics ttft,tpot,itl,e2el \

done
