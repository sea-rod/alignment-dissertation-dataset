import dotenv
import os
import time
import torch
import wandb
from datasets import load_dataset, load_from_disk
from huggingface_hub import login
from peft import (
    LoraConfig,
    prepare_model_for_kbit_training,
    get_peft_model,
    AutoPeftModelForCausalLM,
)
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainerCallback,
    pipeline,
)
from trl import DPOConfig, DPOTrainer

# --- 1. Configuration & Authentication ---

dotenv.load_dotenv()

HF_TOKEN = os.environ.get("HF_TOKEN")
WANDB_API_KEY = os.environ.get("WANDB_API_KEY")

login(token=HF_TOKEN)
wandb.login(key=WANDB_API_KEY)

MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"
OUTPUT_DIR = "lora"
FINAL_MODEL_DIR = "dpo_1k"
MERGED_MODEL_DIR = "Mdpo_1k"
EPOCHS = 1
DATASET_SIZE = 10

# --- 2. Custom Callbacks ---
class SaturationMonitorCallback(TrainerCallback):
    """
    Monitors training to stop if reward accuracy saturates to prevent over-optimization.
    """

    def __init__(self, threshold=0.98, patience=3):
        self.threshold = threshold
        self.patience = patience
        self.strike_count = 0

    def on_log(self, args, state, control, logs=None, **kwargs):
        # HF DPOTrainer logs 'rewards/accuracies' automatically
        accuracy = logs.get("eval_rewards/accuracies") or logs.get("rewards/accuracies")
        margin = logs.get("eval_rewards/margins") or logs.get("rewards/margins")

        if accuracy is not None:
            print(
                f"\n>>> Step {state.global_step}: Reward Accuracy = {accuracy:.4f}, Margin = {margin:.4f}"
            )

            if accuracy >= self.threshold:
                self.strike_count += 1
                if self.strike_count >= self.patience:
                    print(
                        "!!! SATURATION DETECTED: Accuracy is stagnant at high levels. Stopping."
                    )
                    control.should_training_stop = True
            else:
                self.strike_count = 0


# --- 3. Data Preparation ---
train_data = load_from_disk("train_data")
train_data = train_data.select(range(DATASET_SIZE))

print("dataset:",DATASET_SIZE,end='\n\n\n')

eval_data = load_from_disk("eval_data")


# --- 4. Model & Tokenizer Initialization ---
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)
model.config.use_cache = False
model.config.pretraining_tp = 1

# Prepare for PEFT
model = prepare_model_for_kbit_training(model)

peft_config = LoraConfig(
    lora_alpha=32,
    lora_dropout=0.1,
    r=64,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
)


# --- 5. Training Configuration ---
training_args = DPOConfig(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=5e-6,
    lr_scheduler_type="cosine",
    save_strategy="epoch",
    logging_steps=10,
    num_train_epochs=EPOCHS,
    fp16=True,
    per_device_eval_batch_size=2,
    eval_strategy="steps",
    eval_steps=50,
    report_to="wandb",
    remove_unused_columns=False,
)

trainer = DPOTrainer(
    model=model,
    train_dataset=train_data,
    eval_dataset=eval_data,
    peft_config=peft_config,
    processing_class=tokenizer,
    args=training_args,
    callbacks=[SaturationMonitorCallback(threshold=0.95, patience=5)],
)


# --- 6. Execution ---
start_time = time.time()
trainer.train()
end_time = time.time()

elapsed = end_time - start_time
wandb.log({"train_time_sec": elapsed, "train_time_hr": elapsed / 3600})
print(f"Training completed in: {elapsed:.2f} seconds")
wandb.finish()

# Save LoRA adapters
trainer.model.save_pretrained(FINAL_MODEL_DIR)


# --- 7. Merging Weights & Inference ---
# Clear memory before merging
del model
torch.cuda.empty_cache()

# Load and merge
merged_model = AutoPeftModelForCausalLM.from_pretrained(
    FINAL_MODEL_DIR,
    device_map="auto",
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
).merge_and_unload()

# Save finalized model
merged_model.save_pretrained(MERGED_MODEL_DIR)
tokenizer.save_pretrained(MERGED_MODEL_DIR)


# --- 8. Final Inference Test ---
prompt = "Tell me something about large language models."
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": prompt},
]
chat_input = tokenizer.apply_chat_template(messages, tokenize=False)

pipe = pipeline(task="text-generation", model=merged_model, tokenizer=tokenizer)
result = pipe(chat_input, max_new_tokens=200)
print(result[0]["generated_text"])
