import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()

st.set_page_config(page_title="PDF Research Analyst", page_icon="📄")
st.title("📄 PDF Research Analyst")
st.write("Upload a PDF, then ask a question about its contents.")

if not os.getenv("GROQ_API_KEY"):
    st.error("Add api to the .env file in this folder.")
    st.stop()


@st.cache_resource
def get_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


@st.cache_resource
def get_llm():
    return ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
    )


uploaded_pdf = st.file_uploader("Choose a PDF", type="pdf")

if uploaded_pdf:
    # Rebuild the index only when the uploaded PDF changes.
    pdf_bytes = uploaded_pdf.getvalue()

    if st.session_state.get("pdf_bytes") != pdf_bytes:
        with st.spinner("Reading and indexing the PDF..."):
            try:
                with tempfile.NamedTemporaryFile(
                    suffix=".pdf", delete=False
                ) as temp_file:
                    temp_file.write(pdf_bytes)
                    temp_pdf_path = temp_file.name

                try:
                    pages = PyPDFLoader(temp_pdf_path).load()
                finally:
                    os.remove(temp_pdf_path)

                for page in pages:
                    # PyPDFLoader's page metadata starts at 0.
                    page.metadata["page_number"] = page.metadata["page"] + 1

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=150,
                    add_start_index=True,
                )
                chunks = splitter.split_documents(pages)

                if not chunks or not any(chunk.page_content.strip() for chunk in chunks):
                    st.error(
                        "No selectable text was found. This may be a scanned PDF "
                        "that needs OCR."
                    )
                    st.stop()

                embedding_model = get_embedding_model()

                # FAISS embeds and stores the chunks, text, and metadata.
                vector_store = FAISS.from_documents(
                    documents=chunks,
                    embedding=embedding_model,
                )

                st.session_state["pdf_bytes"] = pdf_bytes
                st.session_state["vector_store"] = vector_store

            except Exception as error:
                st.error(f"Could not process this PDF: {error}")
                st.stop()

    st.success(f"Ready to answer questions about **{uploaded_pdf.name}**.")

    question = st.text_input("Ask a question about the PDF")

    if question:
        with st.spinner("Searching the PDF and preparing an answer..."):
            results = st.session_state["vector_store"].similarity_search(
                question,
                k=4,
            )

            context = "\n\n".join(
                f"[Page {doc.metadata.get('page_number', 'unknown')}]\n"
                f"{doc.page_content}"
                for doc in results
            )

            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "Answer using only the supplied PDF excerpts. "
                        "If the excerpts do not contain the answer, say so. "
                        "Cite supporting pages in the answer like [Page 2].",
                    ),
                    (
                        "human",
                        "Question: {question}\n\nPDF excerpts:\n{context}",
                    ),
                ]
            )

            chain = prompt | get_llm()
            response = chain.invoke(
                {
                    "question": question,
                    "context": context,
                }
            )

        st.subheader("Answer")
        st.write(response.content)

        with st.expander("Retrieved PDF excerpts"):
            for doc in results:
                page = doc.metadata.get("page_number", "unknown")
                st.markdown(f"**Page {page}**")
                st.write(doc.page_content)