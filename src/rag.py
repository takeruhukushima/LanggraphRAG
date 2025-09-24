import os
import argparse
from typing_extensions import List, TypedDict

# --- 変更点 ---
# from langchain import hub # <- 削除
from prompts import PromptFactory # <- prompts.pyからクラスをインポート
# ---------------

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from langchain_core.language_models import BaseChatModel
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import START, END, StateGraph

# --- settings.py等の読み込み ---
# (注: このコードを実行するには、以前の会話で作成したsettings.pyが必要です)
from settings import get_settings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.document_loaders import PyPDFLoader  # DirectoryLoaderの代わりにPyPDFLoaderを使用
from pathlib import Path

# --- LangGraphのStateを定義 ---
class RAGState(TypedDict):
    question: str
    context: List[Document]
    answer: str

# --- RAGのロジックをまとめたクラス ---
class RAGSystem:
    """
    ドキュメントの検索と回答生成のロジックをカプセル化したクラス。
    """
    def __init__(self, llm: BaseChatModel, vector_store: VectorStore):
        """
        Args:
            llm: 回答生成に使用するLLMのインスタンス。
            vector_store: ドキュメント検索に使用するVectorStoreのインスタンス。
        """
        self.llm = llm
        self.vector_store = vector_store
        
        # --- 変更点 ---
        # self.prompt = hub.pull("rlm/rag-prompt") # <- 変更前
        self.prompt = PromptFactory.get_rag_prompt() # <- 変更後
        # ---------------

        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """LangGraphのワークフローを構築する。"""
        builder = StateGraph(RAGState)
        builder.add_node("retrieve", self.retrieve)
        builder.add_node("generate", self.generate)
        builder.add_edge(START, "retrieve")
        builder.add_edge("retrieve", "generate")
        builder.add_edge("generate", END)
        return builder.compile()

    def retrieve(self, state: RAGState) -> RAGState:
        """VectorStoreから関連文書を検索するノード。"""
        print("--- 1. RETRIEVE ---")
        question = state["question"]
        retrieved_docs = self.vector_store.similarity_search(question)
        return {"context": retrieved_docs}

    def generate(self, state: RAGState) -> RAGState:
        """検索した文書を基に回答を生成するノード。"""
        print("--- 2. GENERATE ---")
        question = state["question"]
        context = state["context"]
        
        docs_content = "\n\n".join(doc.page_content for doc in context)
        messages = self.prompt.invoke({"question": question, "context": docs_content})
        
        response = self.llm.invoke(messages)
        return {"answer": response.content}
        
    def run(self, question: str) -> str:
        """RAGグラフを実行して質問に対する回答を得る。"""
        result = self.graph.invoke({"question": question})
        return result.get("answer", "回答を生成できませんでした。")

def load_documents_from_directory(directory_path: str) -> List[Document]:
    """
    ディレクトリからPDFファイルを読み込む関数（PyPDFLoaderを使用）
    unstructuredパッケージに依存しない軽量な実装
    """
    docs = []
    directory = Path(directory_path)
    
    if not directory.exists():
        print(f"エラー: ディレクトリ '{directory_path}' が見つかりません。")
        return docs
    
    # PDFファイルのみを処理
    pdf_files = list(directory.glob("**/*.pdf"))
    
    if not pdf_files:
        print("警告: PDFファイルが見つかりませんでした。")
        return docs
    
    print(f"{len(pdf_files)}個のPDFファイルを処理しています...")
    
    for pdf_file in pdf_files:
        try:
            print(f"処理中: {pdf_file.name}")
            loader = PyPDFLoader(str(pdf_file))
            pdf_docs = loader.load()
            docs.extend(pdf_docs)
            print(f"✅ {pdf_file.name}: {len(pdf_docs)}ページを読み込みました")
        except Exception as e:
            print(f"⚠️  エラー: {pdf_file.name} の読み込みに失敗しました - {str(e)}")
            continue
    
    return docs

# --- このスクリプトが直接実行された場合の処理 ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="指定されたディレクトリ内のPDFファイルでRAGシステムを構築します。")
    parser.add_argument("target_directory", type=str, help="PDFドキュメントが含まれているディレクトリのパス")
    args = parser.parse_args()

    if not os.path.isdir(args.target_directory):
        print(f"エラー: 指定されたディレクトリ '{args.target_directory}' が見つかりません。")
        exit()

    print("ローカルPDFファイルを用いたRAGシステムを初期化します...")
    
    print("✅ 設定ファイルをロードしました。")
    settings = get_settings()
    llm = settings.gemini_llm
    embeddings = settings.google_embeddings

    print(f"'{args.target_directory}' ディレクトリからPDFドキュメントを読み込んでいます...")
    docs = load_documents_from_directory(args.target_directory)

    if not docs:
        print("エラー: ドキュメントが見つかりませんでした。処理を終了します。")
        exit()
        
    print(f"✅ {len(docs)}個のドキュメントページをロードしました。")

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    all_splits = text_splitter.split_documents(docs)
    print(f"✅ ドキュメントを{len(all_splits)}個のチャンクに分割しました。")

    vector_store = InMemoryVectorStore(embeddings)
    vector_store.add_documents(documents=all_splits)
    print("✅ VectorStoreの準備が完了しました。")

    rag_system = RAGSystem(llm=llm, vector_store=vector_store)
    print("✅ RAGシステムのインスタンスを作成しました。")

    print("\n--- RAGシステム準備完了 ---")
    print("質問を入力してください（終了するには 'exit' または 'quit' と入力）。")
    while True:
        question = input("\n[質問]: ")
        if question.lower() in ["exit", "quit"]:
            break
        answer = rag_system.run(question)
        print(f"\n[回答]:\n{answer}")