
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
import os
from dotenv import load_dotenv

load_dotenv()

def VideoTranscript(video_id):
    try:
        api = YouTubeTranscriptApi()
        transcript_list = api.fetch(video_id, languages=["en"])
    
        transcript = " ".join(chunk.text for chunk in transcript_list)
        return transcript
    
    except TranscriptsDisabled:
        print("No caption available for this video.")
        return


transcript_text = VideoTranscript("iOdFUJiB0Zc")

splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 200)

splitted_chunks = splitter.create_documents([transcript_text])

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

def embedding_retriver(chunks):
    try:

        vector_store_path = "faiss_index"

        if os.path.exists("faiss_index"):
            print("Loading existing vector store...")

            vector_store = FAISS.load_local(vector_store_path, embedding_model, allow_dangerous_deserialization=True)
        else:
            print("Creating new vector store...")
            vector_store = FAISS.from_documents(
                chunks,
                embedding_model
            )
            vector_store.save_local(vector_store_path)
            print("Vector Store created successfully.")

        retriver = vector_store.as_retriever(search_type="similarity", search_kwargs = {"k":3})
        return retriver
    except Exception as e:
        print(e, "\nEmbedding and Vector Storage failed.")
        return

retriver = embedding_retriver(splitted_chunks)

llm = ChatGoogleGenerativeAI(model = "gemini-3.5-flash", temperature = 0.2)

prompt = PromptTemplate(
    template="""Answer the question using the context below.If the answer is not present in the context, say: "This is out of the context of the documents."
Context:
{context_text}
Question:
{user_query}
""",
    input_variables=["user_query", "context_text"]
)

def formatDocs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

strParser = StrOutputParser()

chain = ({
    "context_text": retriver | RunnableLambda(formatDocs),
    "user_query" : RunnablePassthrough()
} | prompt | llm | strParser)

user_query = input("?? : ")

final_answer = chain.invoke(user_query)

print(final_answer)