use audire::available_models;
use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(name = "audire", version, about = "Local speech recognition")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// List supported and planned model backends.
    Models {
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Command::Models { json } => {
            if json {
                println!("{}", serde_json::to_string_pretty(available_models())?);
            } else {
                for model in available_models() {
                    println!("{:<18} {:<16} {:?}", model.id, model.family, model.status);
                }
            }
        }
    }
    Ok(())
}
