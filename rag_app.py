import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.title("Multi-PDF RAG with Gemini")

api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
if not api_key:
    api_key = st.sidebar.text_input("Gemini API Key", type="password")
if not api_key:
    st.info("Set GEMINI_API_KEY (or enter it in the sidebar) to continue.")
    st.stop()

files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
file_names = [f.name for f in files] if files else []

if files and st.session_state.get("indexed_files") != file_names:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = []

    with st.spinner("Indexing PDFs..."):
        for f in files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(f.getvalue())
                tmp_path = tmp.name

            try:
                docs = PyPDFLoader(tmp_path).load()
                for doc in docs:
                    doc.metadata["source"] = f.name
                chunks.extend(splitter.split_documents(docs))
            finally:
                os.remove(tmp_path)

        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=api_key,
        )
        st.session_state.store = FAISS.from_documents(chunks, embeddings)
        st.session_state.indexed_files = file_names

    st.success(f"Indexed {len(chunks)} chunks from {len(files)} PDF(s)")

if "store" in st.session_state:
    question = st.text_input("Ask a question about your uploaded PDFs")
    if question:
        docs = st.session_state.store.as_retriever(search_kwargs={"k": 4}).invoke(question)
        context = "\n\n".join(d.page_content for d in docs)

        llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash",
            google_api_key=api_key,
        )
        prompt = (
            "Answer the question based only on the provided context. "
            "If the answer is not in the context, say you don't know.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}"
        )

        with st.spinner("Generating answer..."):
            response = llm.invoke(prompt)

        st.subheader("Answer")
        st.write(response.content)

        st.subheader("Sources")
        for d in docs:
            page_num = d.metadata.get("page", 0) + 1
            st.caption(f"{d.metadata['source']} - page {page_num}")

