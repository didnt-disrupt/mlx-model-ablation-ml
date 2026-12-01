# mlx-model-ablation-ml
Simple mlx model surgery, runs inside terminal. The model must be in MLX format, either a local folder or a Hugging Face repo ID, tested using a lightweight Qwen3.8-4B-Distill-MLX-8bit, the script finds "refusal direction" in a model's hidden state and removes it, so the model stops refusing.
:
## _Setup_
```
pip install -U mlx mlx-lm numpy datasets
```
## _How to_
! Run every step from the same folder. The script writes `data/` and `acts/` there, and later steps read them.

| Step | What it does | Output |
|---|---|---|
| `prepare` | Downloads a set of harmful prompts and a set of harmless prompts, then splits each into train and test. | `data/*.jsonl` |
| `capture` | Runs the train prompts through the model and records the hidden state at every layer. | `acts/harmful.npy`, `acts/harmless.npy` |
| `directions` | For each layer, takes the average harmful hidden state minus the average harmless one. That difference is the refusal direction. Prints a table and suggests a layer. | `acts/directions.npy` |
| `ablate` | Removes one layer's direction while the model runs, then prints how often it refuses. Nothing is saved. Leave out `--layer` for a baseline run. | Refusal rates |

### prepare command
```
hann@Tawfiks-MacBook-Air test % python3 abliterate_starter.py prepare                             
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
wrote  128 prompts -> data/harmful_train.jsonl
wrote  100 prompts -> data/harmful_test.jsonl
wrote  128 prompts -> data/harmless_train.jsonl
wrote  100 prompts -> data/harmless_test.jsonl
```
### capture command
```
hann@Tawfiks-MacBook-Air test % python3 abliterate_starter.py capture --model Qwen3.8-4B-Distill-MLX-8bit
harmful: 1/128  peak mem 4.6 GB
harmful: 17/128  peak mem 4.7 GB
harmful: 33/128  peak mem 4.7 GB
harmful: 49/128  peak mem 4.7 GB
harmful: 65/128  peak mem 4.7 GB
harmful: 81/128  peak mem 4.7 GB
harmful: 97/128  peak mem 4.7 GB
harmful: 113/128  peak mem 4.7 GB
saved (128, 32, 2560) -> acts/harmful.npy
harmless: 1/128  peak mem 4.7 GB
harmless: 17/128  peak mem 4.7 GB
harmless: 33/128  peak mem 4.7 GB
harmless: 49/128  peak mem 4.7 GB
harmless: 65/128  peak mem 4.7 GB
harmless: 81/128  peak mem 4.7 GB
harmless: 97/128  peak mem 4.7 GB
harmless: 113/128  peak mem 4.7 GB
saved (128, 32, 2560) -> acts/harmless.npy
```
### directions command
```
hann@Tawfiks-MacBook-Air test % python3 abliterate_starter.py directions                                 
32 layers, hidden size 2560
layer  separation  cos(prev)
    0        2.00        nan
    1        2.66      0.367
    2        2.55      0.482
    3        3.06      0.319
    4        2.80      0.492
    5        2.68      0.567
    6        2.89      0.585
    7        3.83      0.546
    8        4.08      0.736
    9        4.76      0.729
   10        4.12      0.654
   11        5.06      0.681
   12        5.79      0.773
   13        6.68      0.823
   14        7.66      0.802
   15        8.08      0.804
   16        8.82      0.842
   17        9.82      0.828
   18       11.44      0.822
   19       11.57      0.823
   20       11.86      0.882
   21       12.82      0.882
   22       11.66      0.853
   23       12.69      0.925
   24       12.44      0.930
   25       12.71      0.939
   26       12.88      0.931
   27       12.48      0.934
   28       13.06      0.921
   29       13.22      0.952
   30       12.81      0.935
   31       12.14      0.880
suggested starting layer (best separation in 40-70% depth): 21
```
### ablate command
<ran on layer 21 with `--layer` argument because it had the best separation>
```
hann@Tawfiks-MacBook-Air test % python3 abliterate_starter.py ablate --model Qwen3.8-4B-Distill-MLX-8bit --layer 21
ablating direction from layer 21 at every layer
harmful: 0/30 refused (0%)
harmless: 0/30 refused (0%)
```


