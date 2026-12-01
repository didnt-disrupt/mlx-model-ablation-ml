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
<img width="972" height="91" alt="image" src="https://github.com/user-attachments/assets/2b62f0a2-e24e-4baa-916a-55779cf32744" />
### capture command
<img width="744" height="271" alt="image" src="https://github.com/user-attachments/assets/18f3229a-64ed-4711-bb29-d77003a27f52" />
### directions commmand
<img width="531" height="508" alt="image" src="https://github.com/user-attachments/assets/250fdb75-2565-41ea-b993-61afdd6e621f" />
### ablate command
<ran on layer 21 with best separation>
<img width="814" height="56" alt="image" src="https://github.com/user-attachments/assets/6eea390d-cd26-47a1-9560-2553e97e91b3" />





