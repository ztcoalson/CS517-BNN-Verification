#!/bin/bash

for dataset in MNIST FashionMNIST; do
    for hidden_size in 16 32 64 128; do
        for image_size in 14 21 28; do

            save_path="../weights/dataset=${dataset}_hidden-size=${hidden_size}_image-size=${image_size}.pt"

            python train.py \
                --dataset $dataset \
                --hidden-size $hidden_size \
                --image-size $image_size \
                --save-path $save_path
        done
    done
done