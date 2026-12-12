use crossterm::{
    event::{self, Event, KeyCode, KeyEventKind},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use lemonade_context_engine_lib::{
    config::{self, BackendKind, Config},
    indexing::store::{path_key, VectorStore},
    lemonade::{ChatModel, LemonadeClient},
    rag::{self, Source},
};
use ratatui::{
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, List, ListItem, Paragraph, Wrap},
    Terminal,
};
use std::{
    io,
    sync::atomic::AtomicBool,
    time::Duration,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum InputMode {
    Normal,
    AskQuestion,
    AddFolder,
    EditUrl,
    EditEmbedding,
}

struct App {
    config: Config,
    store: VectorStore,
    client: LemonadeClient,
    reachable: bool,
    models: Vec<ChatModel>,
    selected_folder: usize,
    mode: InputMode,
    input: String,
    status: String,
    answer: String,
    sources: Vec<Source>,
    scroll: u16,
}

impl App {
    async fn init() -> Self {
        let config = config::load();
        let store = VectorStore::open(config::index_path());
        let client = LemonadeClient::from_config(&config);
        let reachable = client.is_reachable().await;
        let models = if reachable {
            client.list_chat_models().await.unwrap_or_default()
        } else {
            Vec::new()
        };

        let status = if let Some(err) = store.take_load_error() {
            err
        } else if reachable {
            format!(
                "Connected to {} ({})",
                config.backend.display_name(),
                config.lemonade_url
            )
        } else {
            format!(
                "{} not reachable at {} — press [b] to switch backend or [u] to edit URL",
                config.backend.display_name(),
                config.lemonade_url
            )
        };

        Self {
            config,
            store,
            client,
            reachable,
            models,
            selected_folder: 0,
            mode: InputMode::Normal,
            input: String::new(),
            status,
            answer: "Press [/] to ask a question, [a] to add a folder, [b] to switch backend (Lemonade / Ollama / vLLM / SGLang).".to_string(),
            sources: Vec::new(),
            scroll: 0,
        }
    }

    async fn refresh_backend(&mut self) {
        self.client.configure(
            self.config.backend,
            self.config.lemonade_url.clone(),
            self.config.api_key.clone(),
        );
        self.reachable = self.client.is_reachable().await;
        self.models = if self.reachable {
            self.client.list_chat_models().await.unwrap_or_default()
        } else {
            Vec::new()
        };
        if !self.models.is_empty() && !self.models.iter().any(|m| m.id == self.config.chat_model) {
            self.config.chat_model = self.models[0].id.clone();
            let _ = config::save(&self.config);
        }
        self.status = if self.reachable {
            format!(
                "Connected to {} ({}) — {} model(s) available",
                self.config.backend.display_name(),
                self.config.lemonade_url,
                self.models.len()
            )
        } else {
            format!(
                "{} not reachable at {}",
                self.config.backend.display_name(),
                self.config.lemonade_url
            )
        };
    }

    async fn index_folder(&mut self, folder: &str) {
        self.status = format!("Indexing {folder}...");
        let cancel = AtomicBool::new(false);
        let emb = self.config.effective_embedding_model().to_string();
        match rag::index_folder_with_embedding(
            &self.store,
            &self.client,
            folder,
            &emb,
            &cancel,
            &|_| {},
        )
        .await
        {
            Ok(stats) => {
                self.status = format!(
                    "Indexed {} file(s), {} chunk(s) ({} unchanged, {} failed)",
                    stats.files_indexed,
                    stats.chunks_indexed,
                    stats.files_skipped_unchanged,
                    stats.files_failed
                );
            }
            Err(e) => {
                self.status = format!("Indexing failed: {e}");
            }
        }
    }

    async fn reindex_all(&mut self) {
        let folders = self.config.folders.clone();
        if folders.is_empty() {
            self.status = "No watched folders to index — press [a] to add one.".to_string();
            return;
        }
        self.status = match rag::rebuild(
            &self.store,
            &self.client,
            &folders,
            self.config.effective_embedding_model(),
            &AtomicBool::new(false),
            &|_| {},
        )
        .await
        {
            Ok(s) => format!("Rebuilt {} files", s.files_indexed),
            Err(e) => e,
        };
    }

    async fn ask(&mut self, question: &str) {
        self.status = format!("Thinking with {}...", self.config.chat_model);
        let emb = self.config.effective_embedding_model().to_string();
        match rag::ask_with_embedding(
            &self.store,
            &self.client,
            question,
            &self.config.chat_model,
            &emb,
        )
        .await
        {
            Ok(resp) => {
                self.answer = resp.answer;
                self.sources = resp.sources;
                self.scroll = 0;
                self.status = format!("Answered with {} ({} citation(s))", self.config.chat_model, self.sources.len());
            }
            Err(e) => {
                self.answer = format!("Error: {e}");
                self.sources.clear();
                self.scroll = 0;
                self.status = format!("Query failed: {e}");
            }
        }
    }
}

fn format_bytes(bytes: usize) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

fn print_help() {
    println!(
        "Context-Lemon TUI v{}\n\
         Local folder-aware RAG for Lemonade, Ollama, vLLM, and SGLang.\n\n\
         USAGE:\n\
         \tcontext-lemon-tui                 Launch interactive terminal UI\n\
         \tcontext-lemon-tui --check         Probe server, embeddings and chat\n\
         \tcontext-lemon-tui --rebuild       Replace index from all configured folders\n\
         \tcontext-lemon-tui --status        Show backend, model, and index status\n\
         \tcontext-lemon-tui --index <DIR>   Add and index a folder\n\
         \tcontext-lemon-tui --ask <QUERY>   Ask a question and print cited answer\n\
         \tcontext-lemon-tui --backend <B>   Override backend (lemonade|ollama|vllm|sglang)\n\
         \tcontext-lemon-tui --url <URL>     Override OpenAI-compatible base URL\n",
        env!("CARGO_PKG_VERSION")
    );
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_help();
        return Ok(());
    }

    if !args.is_empty() {
        return run_cli(&args).await;
    }

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let mut app = App::init().await;
    let res = run_tui(&mut terminal, &mut app).await;

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    if let Err(err) = res {
        eprintln!("TUI error: {err}");
    }
    Ok(())
}

async fn run_cli(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut cfg = config::load();
    let mut ask_query: Option<String> = None;
    let mut index_dir: Option<String> = None;
    let mut check = false;
    let mut rebuild = false;
    let mut show_status = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--backend" if i + 1 < args.len() => {
                cfg.backend = match args[i + 1].to_lowercase().as_str() {
                    "lemonade" => BackendKind::Lemonade,
                    "ollama" => BackendKind::Ollama,
                    "vllm" => BackendKind::Vllm,
                    "sglang" => BackendKind::Sglang,
                    other => return Err(format!("Unknown backend: {other}").into()),
                };
                cfg.lemonade_url = cfg.backend.default_url().to_string();
                cfg.embedding_model = cfg.backend.default_embedding_model().to_string();
                i += 2;
            }
            "--url" if i + 1 < args.len() => {
                cfg.lemonade_url = args[i + 1].trim_end_matches('/').to_string();
                i += 2;
            }
            "--index" if i + 1 < args.len() => {
                index_dir = Some(args[i + 1].clone());
                i += 2;
            }
            "--ask" if i + 1 < args.len() => {
                ask_query = Some(args[i + 1].clone());
                i += 2;
            }
            "--check" => {
                check = true;
                i += 1;
            }
            "--rebuild" => {
                rebuild = true;
                i += 1;
            }
            "--status" => {
                show_status = true;
                i += 1;
            }
            other => return Err(format!("Unknown argument: {other}. Try --help.").into()),
        }
    }

    let store = VectorStore::open(config::index_path());
    let client = LemonadeClient::from_config(&cfg);

    eprintln!(
        "Inference destination: {} ({})",
        cfg.lemonade_url,
        client.destination()
    );
    if check {
        println!(
            "{}",
            client
                .setup(cfg.effective_embedding_model(), &cfg.chat_model)
                .await?
        );
    }
    if rebuild {
        let stats = rag::rebuild(
            &store,
            &client,
            &cfg.folders,
            cfg.effective_embedding_model(),
            &AtomicBool::new(false),
            &|_| {},
        )
        .await?;
        println!("Rebuilt {} files", stats.files_indexed);
    }
    if show_status {
        let reachable = client.is_reachable().await;
        let (files, chunks) = store.stats();
        println!("Backend:   {} ({})", cfg.backend.display_name(), cfg.lemonade_url);
        println!("Reachable: {reachable}");
        if !store.compatible(&client.space(cfg.effective_embedding_model())) {
            println!("Incompatible index. Run --rebuild to use these settings.");
        }
        println!("Chat:      {}", cfg.chat_model);
        println!("Embed:     {}", cfg.effective_embedding_model());
        println!(
            "Index:     {} files, {} chunks, {}",
            files,
            chunks,
            format_bytes(store.resident_bytes())
        );
        return Ok(());
    }

    if let Some(dir) = index_dir {
        let key = path_key(&dir);
        if !cfg.folders.iter().any(|f| path_key(f) == key) {
            cfg.folders.push(dir.clone());
            config::save(&cfg)?;
        }
        let cancel = AtomicBool::new(false);
        let stats = rag::index_folder_with_embedding(
            &store,
            &client,
            &dir,
            cfg.effective_embedding_model(),
            &cancel,
            &|_| {},
        )
        .await?;
        println!(
            "Indexed {} file(s), {} chunk(s) ({} unchanged, {} failed)",
            stats.files_indexed,
            stats.chunks_indexed,
            stats.files_skipped_unchanged,
            stats.files_failed
        );
    }

    if let Some(q) = ask_query {
        let resp = rag::ask_with_embedding(
            &store,
            &client,
            &q,
            &cfg.chat_model,
            cfg.effective_embedding_model(),
        )
        .await?;
        println!("{}\n", resp.answer);
        if !resp.sources.is_empty() {
            println!("Sources:");
            for s in resp.sources {
                println!(
                    "  - [Source {}] {} (lines {}-{})",
                    s.id, s.file, s.start_line, s.end_line
                );
            }
        }
    }

    Ok(())
}

async fn run_tui(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    app: &mut App,
) -> io::Result<()> {
    loop {
        terminal.draw(|f| draw_ui(f, app))?;

        if !event::poll(Duration::from_millis(100))? {
            continue;
        }
        let Event::Key(key) = event::read()? else {
            continue;
        };
        if key.kind != KeyEventKind::Press {
            continue;
        }

        match app.mode {
            InputMode::Normal => match key.code {
                KeyCode::Char('q') => return Ok(()),
                KeyCode::Char('/') | KeyCode::Char('i') => {
                    app.mode = InputMode::AskQuestion;
                    app.input.clear();
                }
                KeyCode::Char('a') => {
                    app.mode = InputMode::AddFolder;
                    app.input.clear();
                }
                KeyCode::Char('u') => {
                    app.mode = InputMode::EditUrl;
                    app.input = app.config.lemonade_url.clone();
                }
                KeyCode::Char('e') => {
                    app.mode = InputMode::EditEmbedding;
                    app.input = app.config.effective_embedding_model().to_string();
                }
                KeyCode::Char('b') => {
                    let next = app.config.backend.next();
                    app.config.backend = next;
                    app.config.lemonade_url = next.default_url().to_string();
                    app.config.embedding_model = next.default_embedding_model().to_string();
                    let _ = config::save(&app.config);
                    app.refresh_backend().await;
                }
                KeyCode::Char('m') => {
                    if !app.models.is_empty() {
                        let idx = app
                            .models
                            .iter()
                            .position(|m| m.id == app.config.chat_model)
                            .map(|i| (i + 1) % app.models.len())
                            .unwrap_or(0);
                        app.config.chat_model = app.models[idx].id.clone();
                        let _ = config::save(&app.config);
                        app.status = format!("Switched chat model to {}", app.config.chat_model);
                    } else {
                        app.refresh_backend().await;
                    }
                }
                KeyCode::Char('r') => {
                    app.reindex_all().await;
                }
                KeyCode::Char('d') => {
                    if !app.config.folders.is_empty() {
                        let idx = app.selected_folder.min(app.config.folders.len() - 1);
                        let removed = app.config.folders.remove(idx);
                        let _ = config::save(&app.config);
                        let _ = app.store.remove_folder(&removed, &app.config.folders);
                        if app.selected_folder > 0 {
                            app.selected_folder -= 1;
                        }
                        app.status = format!("Removed folder: {removed}");
                    }
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    app.scroll = app.scroll.saturating_sub(1);
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    app.scroll = app.scroll.saturating_add(1);
                }
                KeyCode::Tab => {
                    if !app.config.folders.is_empty() {
                        app.selected_folder = (app.selected_folder + 1) % app.config.folders.len();
                    }
                }
                _ => {}
            },
            _ => match key.code {
                KeyCode::Esc => {
                    app.mode = InputMode::Normal;
                    app.input.clear();
                }
                KeyCode::Enter => {
                    let val = app.input.trim().to_string();
                    let mode = app.mode;
                    app.mode = InputMode::Normal;
                    app.input.clear();
                    if !val.is_empty() {
                        match mode {
                            InputMode::AskQuestion => {
                                app.ask(&val).await;
                            }
                            InputMode::AddFolder => {
                                let key = path_key(&val);
                                if !app.config.folders.iter().any(|f| path_key(f) == key) {
                                    app.config.folders.push(val.clone());
                                    let _ = config::save(&app.config);
                                }
                                app.index_folder(&val).await;
                            }
                            InputMode::EditUrl => {
                                app.config.lemonade_url = val.trim_end_matches('/').to_string();
                                let _ = config::save(&app.config);
                                app.refresh_backend().await;
                            }
                            InputMode::EditEmbedding => {
                                app.config.embedding_model = val;
                                let _ = config::save(&app.config);
                                app.status = format!(
                                    "Embedding model set to {}",
                                    app.config.effective_embedding_model()
                                );
                            }
                            InputMode::Normal => {}
                        }
                    }
                }
                KeyCode::Backspace => {
                    app.input.pop();
                }
                KeyCode::Char(c) => {
                    app.input.push(c);
                }
                _ => {}
            },
        }
    }
}

fn draw_ui(f: &mut ratatui::Frame, app: &App) {
    let (files, chunks) = app.store.stats();
    let ram = format_bytes(app.store.resident_bytes());

    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(10),
            Constraint::Length(3),
            Constraint::Length(2),
        ])
        .split(f.area());

    let conn_badge = if app.reachable {
        Span::styled(" ONLINE ", Style::default().fg(Color::Black).bg(Color::Green).add_modifier(Modifier::BOLD))
    } else {
        Span::styled(" OFFLINE ", Style::default().fg(Color::White).bg(Color::Red).add_modifier(Modifier::BOLD))
    };

    let header = Paragraph::new(Line::from(vec![
        Span::styled(" Context-Lemon TUI ", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
        conn_badge,
        Span::raw(format!(
            "  {} ({}, {})  |  Chat: {}  |  Embed: {}  |  Index: {} files, {} chunks ({})",
            app.config.backend.display_name(),
            app.config.lemonade_url,
            app.client.destination(),
            app.config.chat_model,
            app.config.effective_embedding_model(),
            files,
            chunks,
            ram
        )),
    ]))
    .block(Block::default().borders(Borders::ALL));
    f.render_widget(header, root[0]);

    let body = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(32), Constraint::Percentage(68)])
        .split(root[1]);

    let left = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
        .split(body[0]);

    let folder_items: Vec<ListItem> = if app.config.folders.is_empty() {
        vec![ListItem::new("No folders yet — press [a] to add")]
    } else {
        app.config
            .folders
            .iter()
            .enumerate()
            .map(|(i, path)| {
                let prefix = if i == app.selected_folder { "> " } else { "  " };
                let style = if i == app.selected_folder {
                    Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)
                } else {
                    Style::default()
                };
                ListItem::new(format!("{prefix}{path}")).style(style)
            })
            .collect()
    };
    let folders_widget = List::new(folder_items)
        .block(Block::default().title("Watched Folders [a/d/r/Tab]").borders(Borders::ALL));
    f.render_widget(folders_widget, left[0]);

    let model_items: Vec<ListItem> = if app.models.is_empty() {
        vec![ListItem::new("No models listed (backend offline)")]
    } else {
        app.models
            .iter()
            .map(|m| {
                let active = m.id == app.config.chat_model;
                let prefix = if active { "* " } else { "  " };
                let label = if m.size_known {
                    format!("{prefix}{} (~{:.1} GB)", m.id, m.estimated_ram_gb)
                } else {
                    format!("{prefix}{}", m.id)
                };
                let style = if active {
                    Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)
                } else {
                    Style::default()
                };
                ListItem::new(label).style(style)
            })
            .collect()
    };
    let models_widget = List::new(model_items)
        .block(Block::default().title("Models [m] / Backend [b]").borders(Borders::ALL));
    f.render_widget(models_widget, left[1]);

    let right = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(70), Constraint::Percentage(30)])
        .split(body[1]);

    let answer_widget = Paragraph::new(app.answer.as_str())
        .wrap(Wrap { trim: false })
        .scroll((app.scroll, 0))
        .block(Block::default().title("Answer [Up/Down scroll]").borders(Borders::ALL));
    f.render_widget(answer_widget, right[0]);

    let source_items: Vec<ListItem> = if app.sources.is_empty() {
        vec![ListItem::new("No citations yet")]
    } else {
        app.sources
            .iter()
            .map(|s| {
                ListItem::new(format!(
                    "[Source {}] {} (lines {}-{})",
                    s.id, s.file, s.start_line, s.end_line
                ))
            })
            .collect()
    };
    let sources_widget = List::new(source_items)
        .block(Block::default().title("Citations").borders(Borders::ALL));
    f.render_widget(sources_widget, right[1]);

    let prompt_title = match app.mode {
        InputMode::Normal => "Status",
        InputMode::AskQuestion => "Ask a Question (Enter to send, Esc to cancel)",
        InputMode::AddFolder => "Add Folder Path (Enter to index, Esc to cancel)",
        InputMode::EditUrl => "Backend Base URL (Enter to save, Esc to cancel)",
        InputMode::EditEmbedding => "Embedding Model ID (Enter to save, Esc to cancel)",
    };
    let prompt_text = if app.mode == InputMode::Normal {
        app.status.as_str()
    } else {
        app.input.as_str()
    };
    let prompt_style = if app.mode == InputMode::Normal {
        Style::default()
    } else {
        Style::default().fg(Color::Yellow)
    };
    let prompt = Paragraph::new(prompt_text)
        .style(prompt_style)
        .block(Block::default().title(prompt_title).borders(Borders::ALL));
    f.render_widget(prompt, root[2]);

    let footer = Paragraph::new(
        " [/] Ask   [a] Add Folder   [d] Remove Folder   [r] Re-index   [b] Cycle Backend   [u] Edit URL   [e] Embed Model   [m] Next Model   [q] Quit",
    )
    .style(Style::default().fg(Color::DarkGray));
    f.render_widget(footer, root[3]);
}
