from transformers import T5Tokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments
from datasets import load_dataset

# Load dataset (replace with your dataset)
dataset = load_dataset("csv", data_files={"train": "train.csv", "test": "test.csv"})

# Preprocess the dataset
def preprocess_function(examples):
    inputs = ["translate NL to SQL: " + nl for nl in examples["natural_language"]]
    targets = examples["sql_query"]
    return {"input_ids": tokenizer(inputs, truncation=True, padding=True).input_ids,
            "labels": tokenizer(targets, truncation=True, padding=True).input_ids}

#tokenizer = T5Tokenizer.from_pretrained("t5-small")
tokenizer = T5Tokenizer.from_pretrained("mrm8488/t5-base-finetuned-wikiSQL")
tokenized_datasets = dataset.map(preprocess_function, batched=True)

# Load pre-trained T5 model
#model = T5ForConditionalGeneration.from_pretrained("t5-small")
model = T5ForConditionalGeneration.from_pretrained("mrm8488/t5-base-finetuned-wikiSQL")

# Define training arguments
training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=5e-5,
    per_device_train_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    save_total_limit=2,
    save_steps=500,
    logging_dir="./logs",
)

# Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    tokenizer=tokenizer,
)

# Train the model
trainer.train()

# Save the fine-tuned model
model.save_pretrained("./t5-nl-sql")
tokenizer.save_pretrained("./t5-nl-sql")