# Fine-tuning Llama 2 with QLoRA

A notebook that fine-tunes the Llama 2 7B chat model on a small instruction dataset, using QLoRA so that it fits on a single GPU.

```mermaid
flowchart LR
    M[Llama-2-7b-chat] --> Q[Load in 4-bit NF4]
    D[1,000 Guanaco examples] --> T[Train LoRA adapter with SFTTrainer]
    Q --> T
    T --> E[Test with a prompt]
    T --> G[Merge adapter into base model]
    G --> H[Push to Hugging Face Hub]
```

## Setup used

| Setting | Value |
|---|---|
| Base model | `NousResearch/Llama-2-7b-chat-hf` |
| Dataset | `mlabonne/guanaco-llama2-1k` (1,000 examples) |
| Quantization | 4-bit NF4, float16 compute |
| LoRA | r = 64, alpha = 16, dropout = 0.1 |
| Training | 1 epoch, batch size 4, learning rate 2e-4, cosine schedule |
| Libraries | transformers 4.31, peft 0.4, trl 0.4.7, bitsandbytes 0.40.2 |

## Result of the saved run

- 250 steps in about 27 minutes
- Average training loss 1.36
- The tuned model answers a test prompt ("What is a large language model?") in the notebook

## Run it

1. Open `Fine_tune_Llama2.ipynb` in Google Colab and choose a GPU runtime.
2. Run the cells in order.
3. For the last step, log in to Hugging Face and replace `your-username` with your own account.

The library versions are pinned to the ones the notebook was written for. If Colab's newer Python can't install them, use an environment with Python 3.10.

## Good to know

- Training loss is the only measurement. There is no held-out evaluation or comparison with the base model.
- The loss does not fall steadily, because the examples are grouped by length, so batches differ in difficulty.

## Credits

The notebook follows the public QLoRA walkthrough and dataset by [Maxime Labonne](https://huggingface.co/mlabonne). The saved output of the last step shows an upload to the `entbappy` Hugging Face account, from the tutorial version of this notebook.
