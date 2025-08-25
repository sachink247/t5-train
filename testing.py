from transformers import T5Tokenizer, T5ForConditionalGeneration

# Load fine-tuned model
model = T5ForConditionalGeneration.from_pretrained("./t5-nl-sql")
tokenizer = T5Tokenizer.from_pretrained("./t5-nl-sql")

# Load the juierror/flan-t5-text2sql-spider model
#model = T5ForConditionalGeneration.from_pretrained("mrm8488/t5-base-finetuned-wikiSQL")
#tokenizer = T5Tokenizer.from_pretrained("mrm8488/t5-base-finetuned-wikiSQL")


# Input natural language query
nl_query = "Fetch the email IDs of all employees."

# Tokenize and generate SQL query
input_ids = tokenizer("translate NL to SQL: " + nl_query, return_tensors="pt").input_ids
outputs = model.generate(
    input_ids, 
    max_length=128,
    temperature=0.1,  # Lower temperature for more deterministic outputs
    num_beams=5       # Beam search for better results
)
sql_query = tokenizer.decode(outputs[0], skip_special_tokens=True)

print("Generated SQL Query:", sql_query)
#SELECT Email ID FROM table WHERE Company = all employees