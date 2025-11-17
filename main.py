from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

def build_qa_system():
    loader = TextLoader("speech.txt")
    documents = loader.load()

    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=300,
        chunk_overlap=50
    )
    docs = text_splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name="ambedkar_speech"
    )

    retriever = vectordb.as_retriever(search_kwargs={"k": 3})
    llm = Ollama(model="mistral")

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )

    return qa_chain

def main():
    print("\n===== AmbedkarGPT - Command Line Q&A System =====\n")
    qa_chain = build_qa_system()

    while True:
        question = input("\nAsk a question (or type 'exit'): ")

        if question.lower() == "exit":
            print("\nGoodbye!\n")
            break

        result = qa_chain({"query": question})
        print("\nAnswer:\n", result["result"])
        print("\nRelevant Chunks:\n")

        for i, doc in enumerate(result["source_documents"], 1):
            print(f"[{i}] {doc.page_content}\n")

if __name__ == "__main__":
    main()
