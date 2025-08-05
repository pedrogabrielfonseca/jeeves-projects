import os
import pandas as pd
from llama_index.experimental.query_engine import PandasQueryEngine
from llama_index.llms.google_genai import GoogleGenAI

# --- INITIAL SETUP ---
# export GOOGLE_API_KEY="YOUR_NEW_KEY_HERE"

# --- STEP 1: PREPARE THE DATA ---
print("Criando o DataFrame de exemplo...")
df = pd.DataFrame(
    {
        "cidade": ["São Paulo", "Rio de Janeiro", "Belo Horizonte", "São Paulo"],
        "produto": ["Cartão de Crédito", "Empréstimo", "Seguro", "Empréstimo"],
        "valor_transacao": [1500, 8000, 3000, 5000],
        "mes": ["Janeiro", "Fevereiro", "Janeiro", "Março"]
    }
)
print("DataFrame criado:")
print(df)
print("\n" + "="*30 + "\n")


# --- STEP 2: INITIALIZING THE LLM AND QUERY ENGINE ---
print("Construindo o motor de consulta com Gemini...")

llm = GoogleGenAI(model_name="models/gemini-1.5-flash-latest")

# Query engine initialization now uses the official class
query_engine = PandasQueryEngine(df=df, llm=llm, verbose=True)
print("Motor de consulta pronto!\n")
print("="*30 + "\n")


# --- STEP 3: ASK A QUESTION IN NATURAL LANGUAGE ---
print("Fazendo a primeira pergunta...\n")

pergunta = "Qual o valor total de transações registradas no DataFrame?"
response = query_engine.query(pergunta)

print(f"Pergunta: {pergunta}")
print(f"Resposta do Motor de Consulta: {response}\n")

pergunta_2 = "Quantas transações foram feitas em São Paulo?"
response_2 = query_engine.query(pergunta_2)

print(f"Pergunta: {pergunta_2}")
print(f"Resposta do Motor de Consulta: {response_2}\n")