"""
Enhanced RAG-Based PDF Chatbot with Groq
Features:
- Multiple PDF upload
- Page count & document statistics
- Visible document preview
- Conversational memory
- Source references (file name + page numbers)
Compatible with Gradio 6.0.1 & Hugging Face Spaces
"""

import gradio as gr
from PyPDF2 import PdfReader
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import os

# Initialize Groq client
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# Global storage
pdf_chunks = []
chunk_sources = []
vectorizer = None
tfidf_matrix = None
full_document_text = ""


def extract_text_from_pdfs(pdf_files):
    chunks = []
    sources = []
    preview_text = ""
    page_stats = {}

    for pdf_file in pdf_files:
        reader = PdfReader(pdf_file.name)
        filename = os.path.basename(pdf_file.name)
        page_stats[filename] = len(reader.pages)

        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text:
                clean_text = " ".join(text.split())
                chunks.append(clean_text)
                sources.append({
                    "filename": filename,
                    "page": page_num
                })
                preview_text += clean_text + "\n\n"

    return chunks, sources, preview_text, page_stats


def process_pdfs(pdf_files):
    global pdf_chunks, chunk_sources, vectorizer, tfidf_matrix, full_document_text

    if not pdf_files:
        return "❌ Please upload at least one PDF file."

    pdf_chunks, chunk_sources, full_document_text, page_stats = extract_text_from_pdfs(pdf_files)

    if not pdf_chunks:
        return "❌ No readable text found in the uploaded PDFs."

    vectorizer = TfidfVectorizer(stop_words="english", max_features=800)
    tfidf_matrix = vectorizer.fit_transform(pdf_chunks)

    total_pages = sum(page_stats.values())

    preview = (
        full_document_text[:800] + "..."
        if full_document_text.strip()
        else "⚠️ No preview text available (PDF may contain scanned images)."
    )

    status = f"""
✅ **PDFs Processed Successfully**
📁 **Files uploaded:** {len(pdf_files)}
📄 **Total pages:** {total_pages}
📚 **Total text chunks:** {len(pdf_chunks)}
### 📄 File-wise Page Count:
"""

    for fname, pages in page_stats.items():
        status += f"- **{fname}**: {pages} pages\n"

    status += f"""
### 👀 Document Preview:
{preview}
💬 You can now ask questions about your documents!
"""

    return status


def retrieve_relevant_chunks(question, top_k=5):
    if vectorizer is None:
        return []

    q_vec = vectorizer.transform([question])
    similarities = cosine_similarity(q_vec, tfidf_matrix).flatten()
    top_indices = np.argsort(similarities)[-top_k:][::-1]

    return [(pdf_chunks[i], chunk_sources[i]) for i in top_indices]


def generate_answer(question, context_data, chat_history):
    context_text = ""
    used_sources = set()

    for text, src in context_data:
        context_text += text + "\n\n"
        used_sources.add((src["filename"], src["page"]))

    history_text = ""
    for msg in chat_history[-6:]:
        history_text += f'{msg["role"].capitalize()}: {msg["content"]}\n'

    prompt = f"""
You are a helpful assistant answering questions based on PDF documents.
Conversation history:
{history_text}
Context from PDFs:
{context_text}
Question:
{question}
Instructions:
- Answer clearly using the context
- If information is missing, say so politely
- Keep the answer concise
Answer:
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.5,
        max_tokens=800,
    )

    answer = response.choices[0].message.content.strip()

    if used_sources:
        answer += "\n\n📄 **Sources:**\n"
        for f, p in sorted(used_sources):
            answer += f"- {f} (Page {p})\n"

    return answer


def answer_question(question, chat_history):
    if not pdf_chunks:
        return chat_history + [{
            "role": "assistant",
            "content": "⚠️ Please upload and process PDF files first."
        }]

    user_msg = {"role": "user", "content": question}
    relevant_data = retrieve_relevant_chunks(question)
    answer = generate_answer(question, relevant_data, chat_history)

    assistant_msg = {"role": "assistant", "content": answer}

    return chat_history + [user_msg, assistant_msg]


# ---------------- UI ---------------- #

with gr.Blocks(title="Enhanced RAG PDF Chatbot", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
# 📚 Enhanced RAG-Based PDF Chatbot
**Includes:**
- PDF statistics & document preview
- Conversational memory
- Source references
""")

    with gr.Row():
        with gr.Column(scale=1):
            pdf_input = gr.File(
                label="Upload PDF Files",
                file_types=[".pdf"],
                file_count="multiple"
            )
            process_btn = gr.Button("Process PDFs", variant="primary")
            status_output = gr.Markdown()

        with gr.Column(scale=2):
            chatbot = gr.Chatbot(height=420)
            question_input = gr.Textbox(
                placeholder="Ask a question about your PDFs...",
                lines=2
            )
            with gr.Row():
                send_btn = gr.Button("Send")
                clear_btn = gr.Button("Clear Chat")

    process_btn.click(process_pdfs, pdf_input, status_output)

    send_btn.click(
        answer_question,
        [question_input, chatbot],
        chatbot
    ).then(lambda: "", None, question_input)

    question_input.submit(
        answer_question,
        [question_input, chatbot],
        chatbot
    ).then(lambda: "", None, question_input)

    clear_btn.click(lambda: [], None, chatbot)

if __name__ == "__main__":
    demo.launch()