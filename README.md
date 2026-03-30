<h1>🚀 RAG Chatbot (Hybrid Search + Local LLM)</h1>
<p>A production-ready RAG chatbot using Streamlit, LangChain, FAISS, BM25, and Ollama.</p>

<h2>🧠 Features</h2>
<ul>
  <li>Multi-file PDF upload</li>
  <li>Hybrid Retrieval (FAISS + BM25)</li>
  <li>Streamlit chat UI</li>
  <li>Streaming responses</li>
  <li>Conversation memory</li>
  <li>Reset knowledge base</li>
  <li>Cached vector DB</li>
  <li>Fully local (no API)</li>
</ul>

<h2>🏗️ Architecture</h2>
<pre>
User Query
  ↓
Hybrid Retriever
 ├─ FAISS
 ├─ BM25
  ↓
LLM (Llama3)
  ↓
Answer
</pre>

<h2>⚙️ Tech Stack</h2>
<ul>
  <li>Streamlit, Python</li>
  <li>Ollama (Llama3 / Mistral)</li>
  <li>FAISS, BM25</li>
  <li>HuggingFace embeddings</li>
  <li>LangChain</li>
</ul>

<h2>📦 Installation</h2>
<pre>
git clone https://github.com/your-username/rag-chatbot.git
cd rag-chatbot
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
</pre>

<p>Install Ollama: <a href="https://ollama.com/download">Download</a></p>
<pre>ollama run llama3.2</pre>

<h2>▶️ Run</h2>
<pre>streamlit run RAG-sys.py</pre>

<h2>📸 Demo</h2>
<p>Upload PDFs → Ask questions → Get answers</p>

<h2>⚡ Optimizations</h2>
<ul>
  <li>FAISS caching</li>
  <li>Hybrid search</li>
  <li>Chunk tuning</li>
  <li>Local LLM</li>
</ul>

<h2>🧠 Workflow</h2>
<ol>
  <li>Upload PDFs</li>
  <li>Chunk documents</li>
  <li>Generate embeddings</li>
  <li>Store in FAISS</li>
  <li>Combine with BM25</li>
  <li>Generate answer</li>
</ol>

<h2>🎯 Use Cases</h2>
<ul>
  <li>Study assistant</li>
  <li>Knowledge base chatbot</li>
  <li>Document Q&A</li>
  <li>AI search engine</li>
</ul>

<h2>🚀 Future Improvements</h2>
<ul>
  <li>Reranking</li>
  <li>Multi-user auth</li>
  <li>Chat history DB</li>
  <li>Cloud deployment</li>
</ul>

<h2>🛡️ Notes</h2>
<ul>
  <li>No API key</li>
  <li>Runs offline</li>
  <li>GPU optional</li>
</ul>

<h2>⭐ Contribute</h2>
<p>Fork and submit PRs!</p>

<h2>📬 Contact</h2>
<p>If useful, give it a ⭐ on GitHub!</p>
