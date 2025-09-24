import os
from functools import lru_cache
from typing import Optional

# --- 必要なライブラリをインポート ---
from pydantic_settings import BaseSettings, SettingsConfigDict
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# --- 個別の設定を管理するモデルクラス ---
class ModelSettings(BaseSettings):
    """LLMとEmbeddingモデルのモデル名やパラメータを一元管理するクラス"""
    # --- Chat Models ---
    openai_model_name: str = "gpt-4o-mini"
    anthropic_model_name: str = "claude-3-5-sonnet-20240620"
    gemini_model_name: str = "gemini-1.5-flash"
    
    # --- Embedding Models ---
    openai_embedding_model: str = "text-embedding-3-large"
    google_embedding_model: str = "models/embedding-001"

    # --- Common Parameters ---
    temperature: float = 0.7
    max_tokens_for_reporting: int = 8192


# --- メインの設定クラス ---
class Settings(BaseSettings):
    """アプリケーション全体の設定を管理するシングルトンクラス"""
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # .envファイルまたは環境変数から読み込むAPIキー (任意)
    OPENAI_API_KEY: Optional[str] = None
    ANTHROPIC_API_KEY: Optional[str] = None
    GOOGLE_API_KEY: Optional[str] = None

    # モデル設定のインスタンス
    model: ModelSettings = ModelSettings()

    @property
    def openai_llm(self) -> ChatOpenAI:
        """OpenAI GPTモデルのインスタンスを返す"""
        if not self.OPENAI_API_KEY:
            raise ValueError("OpenAI API key is not set. Please set the OPENAI_API_KEY environment variable.")
        return ChatOpenAI(
            model=self.model.openai_model_name,
            temperature=self.model.temperature,
            api_key=self.OPENAI_API_KEY
        )

    @property
    def claude_llm(self) -> ChatAnthropic:
        """Anthropic Claudeモデルのインスタンスを返す"""
        if not self.ANTHROPIC_API_KEY:
            raise ValueError("Anthropic API key is not set. Please set the ANTHROPIC_API_KEY environment variable.")
        return ChatAnthropic(
            model=self.model.anthropic_model_name,
            temperature=self.model.temperature,
            max_tokens=self.model.max_tokens_for_reporting,
            api_key=self.ANTHROPIC_API_KEY
        )

    @property
    def gemini_llm(self) -> ChatGoogleGenerativeAI:
        """Google Geminiモデルのインスタンスを返す"""
        if not self.GOOGLE_API_KEY:
            raise ValueError("Google API key is not set. Please set the GOOGLE_API_KEY environment variable.")
        return ChatGoogleGenerativeAI(
            model=self.model.gemini_model_name,
            temperature=self.model.temperature,
            google_api_key=self.GOOGLE_API_KEY
        )

    @property
    def openai_embeddings(self) -> OpenAIEmbeddings:
        """OpenAI Embeddingモデルのインスタンスを返す"""
        if not self.OPENAI_API_KEY:
            raise ValueError("OpenAI API key is not set. Please set the OPENAI_API_KEY environment variable.")
        return OpenAIEmbeddings(
            model=self.model.openai_embedding_model,
            api_key=self.OPENAI_API_KEY
        )

    @property
    def google_embeddings(self) -> GoogleGenerativeAIEmbeddings:
        """Google Embeddingモデルのインスタンスを返す"""
        if not self.GOOGLE_API_KEY:
            raise ValueError("Google API key is not set. Please set the GOOGLE_API_KEY environment variable.")
        return GoogleGenerativeAIEmbeddings(
            model=self.model.google_embedding_model,
            google_api_key=self.GOOGLE_API_KEY
        )


# --- 設定インスタンスの作成 ---
@lru_cache()
def get_settings() -> Settings:
    """キャッシュされたSettingsインスタンスを返すシングルトン関数"""
    return Settings()

# --- 実行テスト ---
if __name__ == '__main__':
    print("Initializing settings...")
    settings = get_settings()
    
    print("\n--- API Key Status ---")
    print(f"OpenAI Key set: {'Yes' if settings.OPENAI_API_KEY else 'No'}")
    print(f"Anthropic Key set: {'Yes' if settings.ANTHROPIC_API_KEY else 'No'}")
    print(f"Google Key set: {'Yes' if settings.GOOGLE_API_KEY else 'No'}")
    
    print("\n--- Trying to initialize models... ---")
    
    # 各モデルを個別にテスト
    try:
        print(f"✅ OpenAI Initialized. Model: {settings.openai_llm.model_name}")
    except ValueError as e:
        print(f"⚠️ OpenAI Skipped: {e}")

    try:
        print(f"✅ Claude Initialized. Model: {settings.claude_llm.model_name}")
    except ValueError as e:
        print(f"⚠️ Claude Skipped: {e}")

    try:
        print(f"✅ Gemini Initialized. Model: {settings.gemini_llm.model}")
    except ValueError as e:
        print(f"⚠️ Gemini Skipped: {e}")

    # Embeddingモデルのテスト
    try:
        print(f"✅ OpenAI Embeddings Initialized. Model: {settings.openai_embeddings.model}")
    except ValueError as e:
        print(f"⚠️ OpenAI Embeddings Skipped: {e}")
        
    try:
        print(f"✅ Google Embeddings Initialized. Model: {settings.google_embeddings.model}")
    except ValueError as e:
        print(f"⚠️ Google Embeddings Skipped: {e}")