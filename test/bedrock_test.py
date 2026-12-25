
import os
import json
import boto3
from dotenv import load_dotenv

# Load environment variables
load_dotenv(override=True)

# AWS credentials
aws_access_key = os.getenv("AWS_ACCESS_KEY_ID")
aws_secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")

# Separate regions
embedding_region = os.getenv("AWS_REGION")
chat_region = os.getenv("BEDROCK_CHAT_REGION")

# Test 1: Create Bedrock Runtime client for embeddings
embedding_client = boto3.client(
    "bedrock-runtime",
    region_name=embedding_region,
    aws_access_key_id=aws_access_key,
    aws_secret_access_key=aws_secret_key,
)

# Test 2: Create Bedrock Runtime client for Nova chat
chat_client = boto3.client(
    "bedrock-runtime",
    region_name=chat_region,
    aws_access_key_id=aws_access_key,
    aws_secret_access_key=aws_secret_key,
)

# Test 3: Amazon Titan Embeddings V2
embedding_response = embedding_client.invoke_model(
    modelId=os.getenv("BEDROCK_EMBED_MODEL"),
    body=json.dumps({
        "inputText": "Hello Amazon Bedrock",
        "dimensions": 1024,
        "normalize": True
    }),
    contentType="application/json",
    accept="application/json"
)

embedding_data = json.loads(
    embedding_response["body"].read()
)

print("Embedding dimension:", len(embedding_data["embedding"]))

# Test 4: Amazon Nova Lite
chat_response = chat_client.converse(
    modelId=os.getenv("BEDROCK_CHAT_MODEL"),
    messages=[
        {
            "role": "user",
            "content": [
                {"text": "Explain RAG in one sentence."}
            ]
        }
    ],
    inferenceConfig={
        "maxTokens": 200
    }
)

print(
    "Nova Response:",
    chat_response["output"]["message"]["content"][0]["text"]
)
