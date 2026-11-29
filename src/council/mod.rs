//! `bx council` sends one subject to several models in parallel. Each member can search with the
//! Brave Search API. Each reply is checked, then marked delivered or rejected.
//!
//! A member that fails is reported with its reason. Every billed reply is written to disk,
//! rejected ones included, and the manifest's `hint` names the members to run again.

/// Writes one sanitized line and ignores a write error: `println!` panics on a closed pipe, which
/// would abort a run that is already billed. Sanitizing here covers every line, and most carry
/// text from a model, a provider or a file.
macro_rules! emit {
    ($stream:expr, $($t:tt)*) => {{
        use std::io::Write as _;
        let mut line = crate::council::util::sanitize(&format!($($t)*));
        line.push('\n');
        $stream.write_all(line.as_bytes()).ok();
    }};
}

/// One line to stdout.
macro_rules! say {
    ($($t:tt)*) => { emit!(std::io::stdout(), $($t)*) };
}

/// One line to stderr: progress, warnings and errors.
macro_rules! note {
    ($($t:tt)*) => { emit!(std::io::stderr(), $($t)*) };
}

// The modules come after the macros, because `macro_rules!` is textually scoped.
mod cfg;
mod gate;
mod member;
mod output;
mod resolve;
mod run;
mod search;
mod sub;
mod task;
mod types;
/// `pub(crate)`, because `api::Resp::retry_after` reads an HTTP-date with it.
pub(crate) mod util;
mod wire;

use clap::Args;
use serde_json::Value;
use std::path::PathBuf;
use std::sync::mpsc;

use types::Effort;

/// The most bx reads of one response body, for every provider, whatever `Content-Length` says. A
/// parsed `Value` takes several times that in memory.
pub const MAX_BODY: u64 = 8 * 1024 * 1024;
/// The length of the queue the writer drains. When it is full, trace events are dropped and
/// counted, and a finished member's records wait for room.
const QUEUE: usize = 64;

pub struct Event {
    pub model: String,
    pub kind: &'static str,
    pub body: Value,
}

pub struct Trace<'a> {
    pub tx: Option<&'a mpsc::SyncSender<Event>>,
    pub model: String,
    /// The trace events the queue had no room for. They are dropped and counted: waiting for
    /// room could hold a worker past its time limit while the writer is blocked on stderr.
    pub dropped: &'a std::sync::atomic::AtomicU32,
}

// ── CLI ──────────────────────────────────────────────────────────────

/// Shared by -h and --help: `--task` has no possible values and a sub-command is not an option,
/// so the options table cannot show either. A macro because `concat!` takes only literals.
macro_rules! lists {
    () => {
        "\
TASKS (--task)  ask (default) and decide answer a question from the sources members find.
                design-review, code-review, fact-check, audit (time limit 2400 s) and
                second-pass (checks fixes to an earlier run's findings) end in a VERDICT.
                `bx council tasks` describes each and names the directory for your own.
SUB-COMMANDS    doctor · tasks · ls (20 newest) · status|findings [RUN] ·
                useful-yes|useful-no [RUN] records your verdict (`useful` is refused) ·
                set-key stores provider keys · prune deletes runs over 30 days old that are
                finished or hold no reply, except a run in progress (--dry-run lists them).
EXIT            0 quorum met · 2 refused, or a sub-command failed; nothing billed · quorum missed
                with one cause for every rejected member: 3 key refused · 4 rate limit ·
                5 provider error · 8 out of credit (a failed search, by its HTTP status) ·
                7 --max-usd stopped them · 6 otherwise · the free checks before a run exit 3 or 8"
    };
}

/// -h only; --help opens with its own START.
const AFTER_HELP: &str = concat!(
    "\
START   bx council doctor                checks keys and panels; exits 2 if a check fails
        bx council @design.md --task design-review --dry-run   prints the plan; bills nothing
        bx council @design.md --task design-review   waits for the run; --help shows polling
        git diff main | bx council - --task code-review --max-usd 5
        bx council \"Which Rust HTTP clients support HTTP/3?\"   no --task runs the default, ask
",
    lists!()
);

/// --help: the lists alone.
const AFTER_LONG_HELP: &str = lists!();

#[derive(Args)]
// From 6, so the six global flags (orders 0-5) come first as a block.
#[command(after_help = AFTER_HELP, after_long_help = AFTER_LONG_HELP, next_display_order = 6)]
pub struct CouncilArgs {
    /// The subject: @FILE, - for stdin, or quoted text
    ///
    /// @FILE and - read up to 1 MiB; pass a long subject that way, as the OS limits one argument. A
    /// sub-command name here runs it; with -m it is refused. Without -m, any other single ASCII
    /// word is refused. To pass one word, use @FILE.
    subject: Option<String>,

    /// Run for status, findings, useful-yes, useful-no [default: newest]
    ///
    /// A directory, or a run id under the state directory. --out names a directory only; pass
    /// one of the two.
    // After a subject, a second positional is a typo or an unquoted subject, and is refused.
    target: Option<String>,

    // Always refused. Collected so that this module words the refusal and prints it in the
    // caller's `--format`.
    #[arg(hide = true)]
    rest: Vec<String>,

    /// What the panel does, by exact name; see TASKS below [default: ask]
    ///
    /// council.json's default_task replaces the default. A task file can set panel, effort, time
    /// and search limits; flags win.
    #[arg(long)]
    task: Option<String>,

    /// Aliases, model ids or @panels, comma-separated [default: @default]
    ///
    /// Repeatable, up to 32. A model named twice is refused. Aliases: opus, astra, sol, glm, kimi,
    /// deepseek, luna, glm-flash, deepseek-flash, haiku; `bx council doctor` prints them and the
    /// panels (@default, @fast). Prefix direct: or openrouter: to choose a provider. Before the
    /// run, each model is checked against its provider's model list: its id, and effort and output
    /// limit where the list gives them. An unreadable list skips the check.
    #[arg(short = 'm', long = "model", value_delimiter = ',')]
    models: Vec<String>,

    /// Run directory to write, or for a sub-command to read [default: new, under the state dir]
    ///
    /// Name one to poll a run from another shell: `status --out` reads the same directory. A run
    /// refuses a directory holding manifest.json, brief.md, index.md, status.json, sources.json
    /// or trace.jsonl. history.jsonl stays in the state directory.
    #[arg(long)]
    out: Option<PathBuf>,

    /// Stdout format; on a run, json is the whole manifest
    #[arg(long, default_value = "json", value_parser = ["json", "text"])]
    pub format: String,

    /// Progress on stderr; turn off with --progress=false
    ///
    /// Off, stderr does not name the run directory; pass --out to choose it.
    #[arg(long, num_args = 0..=1, default_missing_value = "true",
          default_value = "true", value_parser = clap::builder::BoolishValueParser::new())]
    progress: bool,

    /// Delivered replies needed for exit 0 [default: more than half the panel]
    ///
    /// At 1, one delivered reply gives exit 0; read quorum.delivered. At the panel size, any
    /// rejected member fails the run; larger is refused.
    // `Option`: the default depends on the panel, which clap does not know.
    #[arg(long, value_parser = clap::value_parser!(u16).range(1..))]
    min_quorum: Option<u16>,

    /// Time limit per member, in seconds [default: 900, or the task's; audit: 2400]
    ///
    /// A member that reaches the limit is rejected and its text is kept; raise the limit before
    /// running that member again.
    // `Option`, so a task's time limit applies unless the flag is given. The range excludes 0,
    // which would send no request, and values that overflow `Instant + Duration`.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..=run::MAX_SECONDS))]
    max_seconds: Option<u64>,

    /// Members running at once [default: all]
    ///
    /// Lower it for a provider's concurrency limit. Waiting members start as others finish, so the
    /// run can outlast one --max-seconds.
    // 0 would start no member.
    #[arg(long, value_parser = clap::value_parser!(u16).range(1..))]
    concurrency: Option<u16>,

    /// Call every member through one provider
    ///
    /// Overrides a direct: or openrouter: prefix. A model not on that provider's model list is
    /// refused before the run.
    #[arg(long, value_parser = ["openrouter", "anthropic", "openai"])]
    via: Option<String>,

    /// Print the plan and past cost; call no model
    ///
    /// cost.observed is what past runs of this task with these models cost in model usage, shown
    /// after three runs; set --max-usd above its max plus searches. cost.worst_usd, a high
    /// estimate, covers members called directly with a known rate. With prune, set-key, useful-yes
    /// or useful-no, shows what would change.
    // The dry run reads `history.jsonl`, so two identical invocations can print different plans.
    #[arg(long)]
    dry_run: bool,

    /// Run spending limit [default: council.json's max_usd, else $10]
    ///
    /// Checked before each round and each search, so a run can exceed it by one request or one
    /// search per member in flight. Counts searches and each round's reported or rated price. A
    /// member stops when a billed round reports no price (unpriced_round). A member called
    /// directly with no known rate is refused before the run (add one under "rates" in
    /// council.json). A stopped member's text is kept. Exit 0 if the quorum is met, 7 if the limit
    /// stopped every rejected member. Must be above 0.
    #[arg(long)]
    max_usd: Option<f64>,

    /// Starting output limit per round, in tokens [task default: 64000]
    ///
    /// A cut-off round raises it, up to 128000 or the model's lower published maximum.
    // 0 would be raised to the provider's minimum.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=i64::from(run::MODEL_MAX_OUT)))]
    max_tokens: Option<u32>,

    /// Reasoning effort [task default: high]
    ///
    /// Lower it when the run says a member used its output on reasoning and wrote no reply. none
    /// turns reasoning off on OpenRouter and OpenAI (models that require it refuse); on Anthropic
    /// none is sent as low, adaptive thinking still on. minimal is sent as low.
    #[arg(long, value_parser = clap::builder::PossibleValuesParser::new(Effort::ALL))]
    effort: Option<String>,

    /// Search limit per member [task default: 15]
    ///
    /// Each is a billed Brave Search API request within the member's time limit. At the limit a
    /// member replies from the results it has.
    // With 0, the search tool would refuse every search.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=1_000))]
    max_searches: Option<u32>,

    /// Rounds per member [task default: max-searches + 6]
    // 0 means unset internally.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=1_000))]
    max_steps: Option<u32>,

    /// Whether members can search [task default: auto]
    ///
    /// With none, members reply from what the model knows, no Brave Search API key is needed, and
    /// --max-searches is refused. A refused key or subscription ends search for the run.
    #[arg(long, value_parser = ["auto", "none"])]
    tools: Option<String>,

    /// Also write trace.jsonl and per-member transcripts
    ///
    /// trace.jsonl records rounds, searches, retries and raised output limits.
    /// NN-MODEL.transcript.json is a member's whole conversation, with the subject and search
    /// results. Under load, records are dropped and counted (trace_dropped).
    #[arg(long)]
    trace: bool,
}

/// The sub-commands, which take the subject's position. clap does not report whether `--` was
/// used, so one of these words can be a subject only as `@FILE`. With `-m` the word is refused.
const RESERVED: &[&str] = &[
    "ls",
    "status",
    "tasks",
    "prune",
    "doctor",
    "set-key",
    "findings",
    "useful-yes",
    "useful-no",
    // Reserved so that its refusal can name `useful-yes` and `useful-no`.
    "useful",
];

impl CouncilArgs {
    /// The run a sub-command names, as the positional or as `--out`. Giving both is refused, and
    /// the message prints both.
    fn run_target(&self) -> Result<Option<std::path::PathBuf>, String> {
        let given = match (&self.out, &self.target) {
            (Some(o), Some(t)) => {
                return Err(format!(
                    "--out {} and `{t}` both name the run; pass one of them",
                    o.display()
                ));
            }
            (Some(o), None) => o.clone(),
            (None, Some(t)) => std::path::PathBuf::from(t),
            (None, None) => return Ok(None),
        };
        // An empty string is refused. Only an omitted run means the newest.
        if given.as_os_str().is_empty() {
            return Err(
                "the run is an empty string; name a run id or a directory, or omit it for the \
                 newest run"
                    .into(),
            );
        }
        Ok(Some(given))
    }
}

/// The sub-commands that take a run. The others refuse one, because they would ignore it, and
/// `prune` would then delete from the state root. `useful` is listed because its refusal tells
/// the caller to name a run.
const TARGETED: &[&str] = &["status", "findings", "useful-yes", "useful-no", "useful"];

/// The sub-command in the subject slot, if any.
fn subcommand(a: &CouncilArgs) -> Option<&'static str> {
    if !a.models.is_empty() {
        return None;
    }
    let w = a.subject.as_deref()?;
    RESERVED.iter().copied().find(|&r| r == w)
}

// ── Entry ────────────────────────────────────────────────────────────

/// The error line on stderr and, unless `--format text`, its JSON on stdout.
fn fail(machine: bool, kind: &str, exit: i32, message: &str) {
    note!("error: {message}");
    if machine {
        // Sanitized before serializing, since `serde_json` escapes an ESC into text that `say!`
        // does not strip and a JSON reader decodes back.
        let message = util::sanitize(message);
        say!(
            "{}",
            serde_json::json!({"error": {"kind": kind, "exit": exit, "message": message}})
        );
    }
}

/// A refusal raised in `main.rs`, which validates the global flags. `format` is `--format`.
pub fn refuse(format: &str, message: &str) -> ! {
    fail(format != "text", resolve::INVALID_REQUEST, 2, message);
    std::process::exit(2)
}

pub fn main(a: CouncilArgs, brave_base: &str, brave_key: &str, timeout: u64) -> ! {
    // Read before `a` is moved, so a failure is printed in the caller's format.
    let machine = a.format != "text";
    let code = match subcommand(&a) {
        // A run given either way is refused: `prune --out <run>` would ignore it and prune the
        // state root.
        Some(w) if (a.target.is_some() || a.out.is_some()) && !TARGETED.contains(&w) => {
            Err(resolve::Refusal::from(format!(
                "`{w}` takes no run, as an argument or with --out{}",
                if w == "prune" && !a.dry_run {
                    "; `bx council prune --dry-run` shows what it would remove"
                } else {
                    ""
                }
            )))
        }
        Some(_) if !a.rest.is_empty() => Err(resolve::Refusal::from(format!(
            "unexpected third argument `{}`: a sub-command takes one run",
            a.rest[0]
        ))),
        Some(w) => sub::dispatch(w, &a, brave_key).map_err(resolve::Refusal::from),
        // A second positional after a subject is usually an unquoted subject or a mistyped
        // sub-command.
        None => match a.target.as_deref() {
            Some(extra) => Err(resolve::Refusal::from(format!(
                "unexpected second argument `{extra}`: the subject is one argument. {}",
                // After `--` a flag is a positional, so the advice is to move it.
                if extra.starts_with('-') {
                    "Everything after `--` is an argument, so put flags before `--`"
                } else {
                    "Quote it if it has spaces, or fix the sub-command's spelling"
                }
            ))),
            None => run::run(a, brave_base, brave_key, timeout),
        },
    };
    std::process::exit(match code {
        Ok(c) => c,
        // The refusal carries its exit code: 2, or 3 when a pre-flight rejects a key and 8 when
        // it finds no credit.
        Err(e) => {
            fail(machine, e.kind, e.exit, &e.message);
            e.exit
        }
    })
}

#[cfg(test)]
mod tests;
