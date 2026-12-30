use anyhow::Result;
use bs_gen::{generate_seed, Campaign};
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliCampaign {
    Soundness,
    Prover,
    AbiDiff,
    EffectsConc,
    EmiInc,
}

impl From<CliCampaign> for Campaign {
    fn from(value: CliCampaign) -> Self {
        match value {
            CliCampaign::Soundness => Campaign::Soundness,
            CliCampaign::Prover => Campaign::Prover,
            CliCampaign::AbiDiff => Campaign::AbiDiff,
            CliCampaign::EffectsConc => Campaign::EffectsConc,
            CliCampaign::EmiInc => Campaign::EmiInc,
        }
    }
}

#[derive(Debug, Parser)]
#[command(name = "bloodsmith", about = "Csmith-like fuzzer and bug hunter for Blood")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Print a single generated Blood program for inspection.
    Emit {
        #[arg(long, value_enum, default_value_t = CliCampaign::Soundness)]
        campaign: CliCampaign,
        #[arg(long, default_value_t = 1)]
        seed: u64,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Emit { campaign, seed } => {
            let prog = generate_seed(campaign.into(), seed);
            print!("{}", prog.source);
        }
    }
    Ok(())
}
