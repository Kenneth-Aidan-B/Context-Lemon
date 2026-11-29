use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;

#[derive(Debug, Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum BackendKind {
    #[default]
    Lemonade,
    Ollama,
    Vllm,
    Sglang,
}

impl BackendKind {
    pub const ALL: [BackendKind; 4] = [
        BackendKind::Lemonade,
        BackendKind::Ollama,
        BackendKind::Vllm,
        BackendKind::Sglang,
    ];

    pub fn display_name(self) -> &'static str {
        match self {
            BackendKind::Lemonade => "Lemonade",
            BackendKind::Ollama => "Ollama",
            BackendKind::Vllm => "vLLM",
            BackendKind::Sglang => "SGLang",
        }
    }

    pub fn default_url(self) -> &'static str {
        match self {
            BackendKind::Lemonade => "http://localhost:13305/v1",
            BackendKind::Ollama => "http://localhost:11434/v1",
            BackendKind::Vllm => "http://localhost:8000/v1",
            BackendKind::Sglang => "http://localhost:30000/v1",
        }
    }

    pub fn default_embedding_model(self) -> &'static str {
        match self {
            BackendKind::Lemonade => crate::rag::EMBEDDING_MODEL,
            BackendKind::Ollama => "nomic-embed-text",
            BackendKind::Vllm => "BAAI/bge-small-en-v1.5",
            BackendKind::Sglang => "BAAI/bge-small-en-v1.5",
        }
    }

    pub fn default_chat_model(self) -> &'static str {
        match self {
            BackendKind::Lemonade => crate::rag::DEFAULT_CHAT_MODEL,
            BackendKind::Ollama => "llama3.2:3b",
            BackendKind::Vllm | BackendKind::Sglang => "",
        }
    }

    pub fn next(self) -> Self {
        match self {
            BackendKind::Lemonade => BackendKind::Ollama,
            BackendKind::Ollama => BackendKind::Vllm,
            BackendKind::Vllm => BackendKind::Sglang,
            BackendKind::Sglang => BackendKind::Lemonade,
        }
    }
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct Config {
    pub folders: Vec<String>,
    #[serde(default)]
    pub backend: BackendKind,
    #[serde(default = "default_lemonade_url")]
    pub lemonade_url: String,
    /// The generation model answers are produced with. Defaulted rather than optional
    /// so a config written before the picker existed picks up the current default on
    /// load instead of deserialising into an empty model name.
    #[serde(default = "default_chat_model")]
    pub chat_model: String,
    #[serde(default = "default_embedding_model")]
    pub embedding_model: String,
    #[serde(default)]
    pub api_key: Option<String>,
}

fn default_lemonade_url() -> String {
    BackendKind::Lemonade.default_url().to_string()
}

fn default_chat_model() -> String {
    crate::rag::DEFAULT_CHAT_MODEL.to_string()
}

fn default_embedding_model() -> String {
    crate::rag::EMBEDDING_MODEL.to_string()
}

impl Config {
    pub fn effective_embedding_model(&self) -> &str {
        let trimmed = self.embedding_model.trim();
        if trimmed.is_empty() {
            self.backend.default_embedding_model()
        } else {
            trimmed
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Config {
            folders: Vec::new(),
            backend: BackendKind::Lemonade,
            lemonade_url: default_lemonade_url(),
            chat_model: default_chat_model(),
            embedding_model: default_embedding_model(),
            api_key: None,
        }
    }
}

pub struct ConfigState(pub Mutex<Config>);

pub fn config_dir() -> PathBuf {
    let base = dirs::config_dir().unwrap_or_else(std::env::temp_dir);
    base.join("lemonade-context-engine")
}

fn config_path() -> PathBuf {
    config_dir().join("config.json")
}

pub fn index_path() -> PathBuf {
    config_dir().join("index.bin")
}

pub fn load() -> Config {
    let path = config_path();
    match fs::read_to_string(&path) {
        Ok(raw) => serde_json::from_str(&raw).unwrap_or_default(),
        Err(_) => Config::default(),
    }
}

pub fn save(config: &Config) -> std::io::Result<()> {
    let dir = config_dir();
    fs::create_dir_all(&dir)?;
    let raw = serde_json::to_string_pretty(config)?;
    fs::write(config_path(), raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_config_written_before_the_picker_existed_gains_the_default_model() {
        let old = r#"{"folders":["D:\\notes"],"lemonade_url":"http://localhost:13305/v1"}"#;
        let config: Config = serde_json::from_str(old).expect("old configs must still load");
        assert_eq!(config.chat_model, crate::rag::DEFAULT_CHAT_MODEL);
        assert_eq!(config.backend, BackendKind::Lemonade);
        assert_eq!(config.effective_embedding_model(), crate::rag::EMBEDDING_MODEL);
        assert_eq!(config.folders, vec![r"D:\notes".to_string()]);
    }

    #[test]
    fn a_minimal_config_gets_both_defaults() {
        let config: Config = serde_json::from_str(r#"{"folders":[]}"#).unwrap();
        assert_eq!(config.chat_model, crate::rag::DEFAULT_CHAT_MODEL);
        assert_eq!(config.lemonade_url, default_lemonade_url());
        assert_eq!(config.backend, BackendKind::Lemonade);
    }

    #[test]
    fn a_chosen_model_survives_a_round_trip() {
        let mut config = Config::default();
        config.chat_model = "Qwen3-1.7B-GGUF".to_string();
        config.backend = BackendKind::Ollama;
        config.lemonade_url = BackendKind::Ollama.default_url().to_string();
        config.embedding_model = "nomic-embed-text".to_string();
        let raw = serde_json::to_string(&config).unwrap();
        let restored: Config = serde_json::from_str(&raw).unwrap();
        assert_eq!(restored.chat_model, "Qwen3-1.7B-GGUF");
        assert_eq!(restored.backend, BackendKind::Ollama);
        assert_eq!(restored.effective_embedding_model(), "nomic-embed-text");
    }

    #[test]
    fn empty_embedding_model_falls_back_to_backend_default() {
        let mut config = Config::default();
        config.backend = BackendKind::Ollama;
        config.embedding_model = "   ".to_string();
        assert_eq!(config.effective_embedding_model(), "nomic-embed-text");
    }
}
