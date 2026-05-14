from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *
from pyspark.ml.feature import CountVectorizer, IDF, Normalizer, RegexTokenizer
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.ml import Pipeline
import numpy as np
from typing import List
import requests
import json

# LangChain imports
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma, FAISS
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document

# Azure Databricks imports
from azure.identity import DefaultAzureCredential, ManagedIdentityCredential
from azure.keyvault.secrets import SecretClient
from azure.storage.blob import BlobServiceClient
import os

# Initialize Spark Session for Azure Databricks
spark = SparkSession.builder \
    .appName("Azure_RAG_Document_Processing") \
    .config("spark.sql.adaptive.enabled", "true") \
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
    .config("spark.sql.adaptive.skewJoin.enabled", "true") \
    .config("spark.sql.adaptive.localShuffleReader.enabled", "true") \
    .getOrCreate()

# Azure configuration - Use Key Vault for secrets (Best Practice)
AZURE_KEY_VAULT_URL = "https://your-keyvault.vault.azure.net/"
AZURE_STORAGE_ACCOUNT = "yourstorageaccount"
AZURE_CONTAINER_NAME = "documents"
EMBEDDING_MODEL = "text-embedding-3-small"

# Azure authentication using Managed Identity (Best Practice)
def get_azure_credential():
    """Get Azure credential using Managed Identity in Databricks"""
    try:
        # Use Managed Identity in Azure Databricks
        return ManagedIdentityCredential()
    except Exception:
        # Fallback to default credential chain
        return DefaultAzureCredential()

def get_secret_from_keyvault(secret_name: str):
    """Securely retrieve secrets from Azure Key Vault"""
    try:
        credential = get_azure_credential()
        client = SecretClient(vault_url=AZURE_KEY_VAULT_URL, credential=credential)
        secret = client.get_secret(secret_name)
        return secret.value
    except Exception as e:
        print(f"Error retrieving secret from Key Vault: {e}")
        # Fallback to Databricks secrets (also secure)
        return dbutils.secrets.get("your-scope", secret_name)

# Initialize LangChain components
def get_llm():
    """Get LLM with API key from Azure Key Vault"""
    api_key = get_secret_from_keyvault("openai-api-key")
    return ChatOpenAI(
        api_key=api_key,
        model="gpt-3.5-turbo",
        temperature=0
    )

def get_embeddings():
    """Get embeddings model with API key from Azure Key Vault"""
    api_key = get_secret_from_keyvault("openai-api-key")
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=api_key
    )

def get_azure_blob_client():
    """Get Azure Blob Storage client using Managed Identity"""
    credential = get_azure_credential()
    return BlobServiceClient(
        account_url=f"https://{AZURE_STORAGE_ACCOUNT}.blob.core.windows.net",
        credential=credential
    )
        
def load_documents_from_azure_storage(container_name: str = None, blob_prefix: str = ""):
    """Load documents from Azure Blob Storage using Managed Identity"""
    
    if container_name is None:
        container_name = AZURE_CONTAINER_NAME
    
    all_langchain_docs = []
    
    try:
        # Get Azure Blob client with Managed Identity
        blob_client = get_azure_blob_client()
        container_client = blob_client.get_container_client(container_name)
        
        # List all blobs in the container
        blob_list = container_client.list_blobs(name_starts_with=blob_prefix)
        
        for blob in blob_list:
            blob_name = blob.name
            print(f"Processing blob: {blob_name}")
            
            # Download blob content
            blob_client_instance = container_client.get_blob_client(blob_name)
            blob_data = blob_client_instance.download_blob().readall()
            
            if blob_name.endswith('.pdf'):
                # Save temporarily for PyPDFLoader
                temp_path = f"/tmp/{blob_name}"
                with open(temp_path, 'wb') as f:
                    f.write(blob_data)
                
                loader = PyPDFLoader(temp_path)
                docs = loader.load()
                
                # Update metadata with Azure info
                for doc in docs:
                    doc.metadata['source'] = f"azure://{AZURE_STORAGE_ACCOUNT}/{container_name}/{blob_name}"
                    doc.metadata['azure_blob'] = blob_name
                
                all_langchain_docs.extend(docs)
                
                # Clean up temp file
                os.remove(temp_path)
                
            elif blob_name.endswith(('.txt', '.md')):
                # Process text files directly
                content = blob_data.decode('utf-8')
                doc = Document(
                    page_content=content,
                    metadata={
                        'source': f"azure://{AZURE_STORAGE_ACCOUNT}/{container_name}/{blob_name}",
                        'azure_blob': blob_name
                    }
                )
                all_langchain_docs.append(doc)
        
        return all_langchain_docs
        
    except Exception as e:
        print(f"Error loading documents from Azure Storage: {e}")
        return []

def load_documents_with_langchain(file_paths: List[str]):
    """Load documents using LangChain loaders - supports both local and Azure paths"""
    
    all_langchain_docs = []
    
    for file_path in file_paths:
        try:
            if file_path.startswith('azure://') or file_path.startswith('/dbfs/mnt/'):
                # Handle Azure mounted paths or DBFS paths
                if file_path.endswith('.pdf'):
                    loader = PyPDFLoader(file_path)
                    docs = loader.load()
                    all_langchain_docs.extend(docs)
                    
                elif file_path.endswith(('.txt', '.md')):
                    loader = TextLoader(file_path)
                    docs = loader.load()
                    all_langchain_docs.extend(docs)
                    
            elif file_path.endswith('.pdf'):
                # Use LangChain's PyPDFLoader for better PDF parsing
                loader = PyPDFLoader(file_path)
                docs = loader.load()
                all_langchain_docs.extend(docs)
                
            elif file_path.endswith(('.txt', '.md')):
                # Use LangChain's TextLoader
                loader = TextLoader(file_path)
                docs = loader.load()
                all_langchain_docs.extend(docs)
                
            elif file_path.startswith('/'):
                # For directory loading
                loader = DirectoryLoader(file_path)
                docs = loader.load()
                all_langchain_docs.extend(docs)
                
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            continue
    
    return all_langchain_docs

def langchain_docs_to_spark_df(langchain_docs: List[Document]):
    """Convert LangChain documents to Spark DataFrame"""
    
    # Define schema for documents
    doc_schema = StructType([
        StructField("file_path", StringType(), True),
        StructField("content", StringType(), True),
        StructField("page_number", IntegerType(), True),
        StructField("metadata", MapType(StringType(), StringType()), True)
    ])
    
    # Convert LangChain docs to Spark DataFrame format
    spark_data = []
    for i, doc in enumerate(langchain_docs):
        spark_data.append((
            doc.metadata.get('source', f'doc_{i}'),
            doc.page_content,
            doc.metadata.get('page', i),
            doc.metadata
        ))
    
    docs_df = spark.createDataFrame(spark_data, doc_schema)
    return docs_df
    
def chunk_documents_with_langchain(langchain_docs: List[Document], chunk_size: int = 700, chunk_overlap: int = 0):
    """Use LangChain's RecursiveCharacterTextSplitter for better chunking"""
    
    # Use LangChain's advanced text splitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    
    # Split documents using LangChain
    chunks = splitter.split_documents(langchain_docs)
    
    return chunks

def langchain_chunks_to_spark_df(chunks: List[Document]):
    """Convert LangChain chunks to Spark DataFrame"""
    
    # Define schema for chunks
    chunk_schema = StructType([
        StructField("chunk_id", LongType(), True),
        StructField("file_path", StringType(), True),
        StructField("chunk_text", StringType(), True),
        StructField("page_number", IntegerType(), True),
        StructField("metadata", MapType(StringType(), StringType()), True)
    ])
    
    # Convert LangChain chunks to Spark DataFrame format
    spark_data = []
    for i, chunk in enumerate(chunks):
        spark_data.append((
            i,  # chunk_id
            chunk.metadata.get('source', f'doc_{i}'),
            chunk.page_content,
            chunk.metadata.get('page', 0),
            chunk.metadata
        ))
    
    chunks_df = spark.createDataFrame(spark_data, chunk_schema)
    return chunks_df
    
def get_openai_embeddings(texts: List[str]):
    """Get embeddings from OpenAI API directly"""
    url = "https://api.openai.com/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json"
    }
    
    # Process in batches to handle API limits
    batch_size = 100
    all_embeddings = []
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        
        data = {
            "input": batch_texts,
            "model": EMBEDDING_MODEL
        }
        
        response = requests.post(url, headers=headers, json=data)
        
        if response.status_code == 200:
            result = response.json()
            embeddings = [item['embedding'] for item in result['data']]
            all_embeddings.extend(embeddings)
        else:
            raise Exception(f"OpenAI API error: {response.status_code}")
    
    return all_embeddings
    
def create_embeddings_with_langchain(chunks_df):
    """Create embeddings using LangChain's OpenAI embeddings"""
    
    # Get embedding model
    embeddings = get_embeddings()
    
    # Collect chunks to create embeddings
    chunks_list = chunks_df.select("chunk_id", "chunk_text").collect()
    
    chunk_ids = [row.chunk_id for row in chunks_list]
    chunk_texts = [row.chunk_text for row in chunks_list]
    
    # Use LangChain's embedding model
    embedding_vectors = embeddings.embed_documents(chunk_texts)
    
    # Create DataFrame with embeddings
    embedding_data = [(chunk_ids[i], Vectors.dense(embedding_vectors[i])) 
                     for i in range(len(chunk_ids))]
    
    embedding_schema = StructType([
        StructField("chunk_id", LongType(), True),
        StructField("embedding", VectorUDT(), True)
    ])
    
    embeddings_df = spark.createDataFrame(embedding_data, embedding_schema)
    
    # Join with original chunks
    result_df = chunks_df.join(embeddings_df, on="chunk_id")
    
    return result_df

def create_langchain_vectorstore(chunks: List[Document]):
    """Create a LangChain vector store (FAISS or Chroma)"""
    
    embeddings = get_embeddings()
    
    # Option 1: Use FAISS (local, in-memory)
    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )
    
    # Option 2: Use Chroma (persistent)
    # vectorstore = Chroma.from_documents(
    #     documents=chunks,
    #     embedding=embeddings,
    #     collection_name="my_collection"
    # )
    
    return vectorstore
    
def cosine_similarity(vec1, vec2):
    """Calculate cosine similarity between two vectors"""
    dot_product = float(vec1.dot(vec2))
    norm1 = float(vec1.norm(2))
    norm2 = float(vec2.norm(2))
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)

def similarity_search(embeddings_df, query: str, k: int = 2):
    """Perform similarity search"""
    
    # Get query embedding using LangChain
    embeddings = get_embeddings()
    query_embedding = embeddings.embed_query(query)
    query_vector = Vectors.dense(query_embedding)
    
    # Calculate similarities
    similarity_udf = udf(lambda vec: float(cosine_similarity(query_vector, vec)), DoubleType())
    
    results_df = embeddings_df.withColumn(
        "similarity", 
        similarity_udf(col("embedding"))
    ).orderBy(col("similarity").desc()).limit(k)
    
    return results_df
    
def create_tfidf_vectorizer(chunks_df):
    """Alternative: Create TF-IDF based vectorizer for similarity search"""
    
    # Tokenize text
    tokenizer = RegexTokenizer(inputCol="chunk_text", outputCol="words", pattern="\\W")
    
    # Create TF vectors
    cv = CountVectorizer(inputCol="words", outputCol="rawFeatures", vocabSize=10000, minDF=2.0)
    
    # Create IDF vectors
    idf = IDF(inputCol="rawFeatures", outputCol="features")
    
    # Create pipeline
    pipeline = Pipeline(stages=[tokenizer, cv, idf])
    
    # Fit and transform
    model = pipeline.fit(chunks_df)
    result_df = model.transform(chunks_df)
    
    return result_df, model

# Azure Databricks Setup Functions
def setup_azure_databricks_environment():
    """Setup Azure Databricks environment with required packages"""
    
    # Install required packages (run this in a cell first)
    install_commands = [
        "pip install langchain langchain-openai langchain-community",
        "pip install azure-identity azure-keyvault-secrets azure-storage-blob",
        "pip install faiss-cpu chromadb"
    ]
    
    print("Run these commands in your Databricks notebook first:")
    for cmd in install_commands:
        print(f"%pip install {cmd.replace('pip install ', '')}")
    
    # Configure Spark for better performance with large datasets
    spark.conf.set("spark.sql.adaptive.enabled", "true")
    spark.conf.set("spark.sql.adaptive.coalescePartitions.enabled", "true")
    spark.conf.set("spark.sql.adaptive.skewJoin.enabled", "true")
    spark.conf.set("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
    
    print("Azure Databricks environment configured!")

def create_azure_mount_point(storage_account: str, container_name: str, mount_point: str):
    """Create Azure Storage mount point in Databricks"""
    
    mount_source = f"wasbs://{container_name}@{storage_account}.blob.core.windows.net"
    mount_point_path = f"/mnt/{mount_point}"
    
    try:
        # Check if already mounted
        mounts = dbutils.fs.mounts()
        if any(mount.mountPoint == mount_point_path for mount in mounts):
            print(f"Mount point {mount_point_path} already exists")
            return mount_point_path
        
        # Mount using Managed Identity (Best Practice)
        dbutils.fs.mount(
            source=mount_source,
            mount_point=mount_point_path,
            extra_configs={
                "fs.azure.account.auth.type": "OAuth",
                "fs.azure.account.oauth.provider.type": "org.apache.hadoop.fs.azurebfs.oauth2.MsiTokenProvider",
                "fs.azure.account.oauth2.msi.tenant": dbutils.secrets.get("your-scope", "tenant-id")
            }
        )
        
        print(f"Successfully mounted {mount_source} to {mount_point_path}")
        return mount_point_path
        
    except Exception as e:
        print(f"Error creating mount point: {e}")
        return None

# Usage Example - Azure Databricks Optimized Approach
def main():
    """Main function optimized for Azure Databricks"""
    
    print("Setting up Azure Databricks environment...")
    setup_azure_databricks_environment()
    
    # Option 1: Load from Azure Blob Storage directly
    print("Loading documents from Azure Blob Storage...")
    azure_docs = load_documents_from_azure_storage(
        container_name="documents",
        blob_prefix="pdfs/"  # Optional: filter by folder
    )
    print(f"Loaded {len(azure_docs)} documents from Azure Storage")
    
    # Option 2: Load from mounted Azure Storage
    mount_point = create_azure_mount_point(
        storage_account=AZURE_STORAGE_ACCOUNT,
        container_name=AZURE_CONTAINER_NAME,
        mount_point="documents"
    )
    
    if mount_point:
        file_paths = [
            f"{mount_point}/GATE2026-IB-10102025.pdf",
            f"{mount_point}/doc2.txt",
        ]
        
        print("Loading documents from mounted storage...")
        mounted_docs = load_documents_with_langchain(file_paths)
        print(f"Loaded {len(mounted_docs)} documents from mounted storage")
        
        # Combine documents from both sources
        all_docs = azure_docs + mounted_docs
    else:
        all_docs = azure_docs
    
    if not all_docs:
        print("No documents loaded. Please check your Azure Storage configuration.")
        return
    
    print("Chunking documents with LangChain...")
    chunks = chunk_documents_with_langchain(all_docs, chunk_size=700, chunk_overlap=0)
    print(f"Created {len(chunks)} chunks")
    
    # Convert to Spark DataFrame for distributed processing
    chunks_df = langchain_chunks_to_spark_df(chunks)
    
    print("Creating embeddings with LangChain (using Azure Key Vault for API key)...")
    embeddings_df = create_embeddings_with_langchain(chunks_df)
    embeddings_df.cache()  # Cache for repeated queries
    
    # Save embeddings to Delta table for reuse (Best Practice)
    embeddings_df.write \
        .format("delta") \
        .mode("overwrite") \
        .option("overwriteSchema", "true") \
        .saveAsTable("rag_embeddings")
    
    print("Performing similarity search...")
    query = "What is the syllabus for Computer Science and Information Technology?"
    results_df = similarity_search(embeddings_df, query, k=2)
    
    print("\n=== Search Results ===")
    results = results_df.select("chunk_text", "similarity", "file_path").collect()
    
    for i, result in enumerate(results):
        print(f"\n--- Result {i+1} ---")
        print(f"Similarity: {result.similarity:.4f}")
        print(f"Source: {result.file_path}")
        print(f"Content: {result.chunk_text}")

# Pure LangChain approach (similar to your original code)
def langchain_only_approach():
    """Pure LangChain approach for comparison"""
    
    # Load PDF
    loader = PyPDFLoader("/FileStore/shared_uploads/your_username/GATE2026-IB-10102025.pdf")
    docs = loader.load()
    print(f"Loaded {len(docs)} documents")
    
    # Split documents
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=0,
    )
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks")
    
    # Create embeddings
    embedding_model = get_embeddings()
    
    # Create vector store
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name="my_collection"
    )
    
    # Perform search
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 2})
    query = "What is the syllabus for Computer Science and Information Technology?"
    results = retriever.invoke(query)
    
    for i, doc in enumerate(results):
        print(f"\n--- Result {i+1} ---")
        print(doc.page_content)

# Alternative TF-IDF approach for when OpenAI API is not available
def tfidf_approach():
    """Alternative approach using TF-IDF instead of OpenAI embeddings"""
    
    # Sample data for demonstration
    sample_data = [
        ("doc1.txt", "Computer Science syllabus includes algorithms, data structures, programming languages, and software engineering.", 1),
        ("doc2.txt", "Information Technology curriculum covers networking, databases, web development, and system administration.", 2),
        ("doc3.txt", "Both CS and IT programs require mathematics, statistics, and problem-solving skills.", 3)
    ]
    
    # Create sample DataFrame
    doc_schema = StructType([
        StructField("file_path", StringType(), True),
        StructField("content", StringType(), True),
        StructField("page_number", IntegerType(), True)
    ])
    
    docs_df = spark.createDataFrame(sample_data, doc_schema).withColumn(
        "metadata", create_map(lit("source"), col("file_path"))
    )
    
    print("Sample documents loaded:")
    docs_df.show(truncate=False)
    
    # Chunk documents using LangChain-style approach
    langchain_docs = [Document(page_content=row.content, metadata={"source": row.file_path}) for row in docs_df.collect()]
    chunks = chunk_documents_with_langchain(langchain_docs, chunk_size=200, chunk_overlap=0)
    chunks_df = langchain_chunks_to_spark_df(chunks)
    print(f"Created {chunks_df.count()} chunks")
    
    # Use TF-IDF instead of OpenAI embeddings
    tfidf_df, tfidf_model = create_tfidf_vectorizer(chunks_df)
    
    print("TF-IDF vectorization completed:")
    tfidf_df.select("chunk_text", "features").show(truncate=False)

# Azure Databricks Notebook Usage Guide
def print_azure_databricks_setup_guide():
    """Print step-by-step setup guide for Azure Databricks"""
    
    print("""
    
=== AZURE DATABRICKS SETUP GUIDE ===

Step 1: Configure Azure Resources
---------------------------------
1. Create Azure Key Vault and store OpenAI API key as 'openai-api-key'
2. Create Azure Storage Account with container for documents
3. Enable Managed Identity on your Databricks cluster
4. Grant Storage Blob Data Reader role to Databricks Managed Identity

Step 2: Configure Databricks Secrets (Alternative to Key Vault)
--------------------------------------------------------------
# In Databricks CLI or UI:
databricks secrets create-scope --scope your-scope
databricks secrets put --scope your-scope --key openai-api-key

Step 3: Install Required Libraries
----------------------------------
# Run in Databricks notebook cell:
%pip install langchain langchain-openai langchain-community
%pip install azure-identity azure-keyvault-secrets azure-storage-blob
%pip install faiss-cpu chromadb

Step 4: Update Configuration
---------------------------
# Update these variables in the code:
AZURE_KEY_VAULT_URL = "https://your-keyvault.vault.azure.net/"
AZURE_STORAGE_ACCOUNT = "yourstorageaccount"
AZURE_CONTAINER_NAME = "documents"

Step 5: Run the Pipeline
------------------------
# In Databricks notebook:
main()  # For full Azure integration
# OR
langchain_only_approach()  # For simple LangChain approach
# OR
tfidf_approach()  # For TF-IDF without OpenAI

=== DATABRICKS NOTEBOOK CELL STRUCTURE ===

Cell 1: Install packages
%pip install langchain langchain-openai langchain-community azure-identity azure-keyvault-secrets azure-storage-blob

Cell 2: Import and configure
# Copy all imports and functions from this file

Cell 3: Run setup
setup_azure_databricks_environment()

Cell 4: Execute pipeline
main()

Cell 5: Query your RAG system
query = "Your question here"
results_df = similarity_search(embeddings_df, query, k=3)
results_df.select("chunk_text", "similarity", "file_path").show(truncate=False)

=== SECURITY BEST PRACTICES ===
✅ Uses Managed Identity (no hardcoded credentials)
✅ Stores API keys in Azure Key Vault
✅ Encrypts data in transit and at rest
✅ Uses RBAC for access control
✅ Saves embeddings to Delta tables for reuse
✅ Implements proper error handling

=== PERFORMANCE OPTIMIZATIONS ===
🚀 Adaptive Query Execution enabled
🚀 Partition coalescing for better performance
🚀 Caching for repeated queries
🚀 Delta Lake for fast data access
🚀 Distributed processing with PySpark
🚀 Batch embedding creation

    """)

if __name__ == "__main__":
    print("Azure Databricks RAG Pipeline")
    print("============================")
    
    # Print setup guide
    print_azure_databricks_setup_guide()
    
    # Choose approach based on environment
    try:
        # Try to detect if running in Databricks
        dbutils.fs.ls("/")
        print("✅ Running in Databricks environment")
        print("Run main() to start the Azure-integrated pipeline")
        
    except:
        print("💻 Running in local environment")
        print("Running TF-IDF demo (no Azure services required)...")
        tfidf_approach()