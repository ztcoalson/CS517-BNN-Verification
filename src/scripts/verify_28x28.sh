#!/bin/bash

image_size=28
n_inputs=50
targets_per_input="all"
time_limit=900
num_shards=5

datasets=("MNIST" "FashionMNIST")
hidden_sizes=(16 32 64 128)
epsilons=(1 2 4 8 16 32 64)
shards=(0 1 2 3 4)

for dataset in "${datasets[@]}"
do
    for hidden_size in "${hidden_sizes[@]}"
    do
        model_path="../weights/dataset=${dataset}_hidden-size=${hidden_size}_image-size=${image_size}.pt"
        save_dir="../results/dataset=${dataset}_hidden-size=${hidden_size}_image-size=${image_size}"

        for epsilon in "${epsilons[@]}"
        do
            for shard in "${shards[@]}"
            do
                python verify.py \
                    --dataset $dataset \
                    --n-inputs $n_inputs \
                    --model-path $model_path \
                    --epsilon $epsilon \
                    --targets-per-input $targets_per_input \
                    --time-limit $time_limit \
                    --save-dir $save_dir \
                    --num-shards $num_shards \
                    --shard-idx $shard &
            done
        done
    done
done

wait
echo "All verification tasks completed."