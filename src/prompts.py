from langchain_core.prompts import ChatPromptTemplate

class PromptFactory:
    """
    アプリケーションで使用されるプロンプトテンプレートを一元管理するファクトリクラス。
    メソッドはすべて静的メソッドとして定義されているため、インスタンス化は不要です。
    """

    # --- Template Definitions ---
    # プロンプトのテンプレートはクラス変数として定義します。
    # 外部から直接参照する必要がないため、慣習的にアンダースコア(_)を付けます。

    _RAG_PROMPT_TEMPLATE = """
あなたは、提供された文脈情報のみを使って質問に答える、誠実なアシスタントです。
文脈情報に答えが記載されていない場合は、「文脈情報に答えが見つかりませんでした。」と回答してください。

文脈情報:
{context}

質問: {question}
"""

    # 今後追加するプロンプトの例
    _SUMMARY_PROMPT_TEMPLATE = """
以下の文章を、主要なポイントを3つに絞って簡潔に要約してください。

文章:
{text}
"""


    # --- Factory Methods ---
    # 各テンプレートに対応するChatPromptTemplateオブジェクトを生成するメソッド。
    
    @staticmethod
    def get_rag_prompt() -> ChatPromptTemplate:
        """RAG用のChatPromptTemplateを返します。"""
        return ChatPromptTemplate.from_template(PromptFactory._RAG_PROMPT_TEMPLATE)

    @staticmethod
    def get_summary_prompt() -> ChatPromptTemplate:
        """要約用のChatPromptTemplateを返します。"""
        return ChatPromptTemplate.from_template(PromptFactory._SUMMARY_PROMPT_TEMPLATE)


# --- 使用例 ---
if __name__ == "__main__":
    # RAGプロンプトの取得と実行
    rag_prompt = PromptFactory.get_rag_prompt()
    rag_messages = rag_prompt.invoke({
        "context": "LangChainはLLMアプリケーション開発を支援するフレームワークです。",
        "question": "LangChainとは何ですか？"
    })
    print("--- RAG Prompt Output ---")
    print(rag_messages)
    
    print("\n" + "="*30 + "\n")

    # 要約プロンプトの取得と実行
    summary_prompt = PromptFactory.get_summary_prompt()
    summary_messages = summary_prompt.invoke({
        "text": "LangGraphは、状態を持つマルチステップのエージェント実行を構築するためのライブラリです。LangChain Expression Languageを拡張し、循環を含むより複雑なグラフを作成する機能を提供します。主な利点は、エージェントの思考プロセスをより細かく制御できる点にあります。"
    })
    print("--- Summary Prompt Output ---")
    print(summary_messages)