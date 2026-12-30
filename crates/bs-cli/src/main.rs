//! Thin entrypoint dispatching `bloodsmith` CLI subcommands cleanly.

mod blowup;
mod cli;
mod corpus_cmd;
mod hunt_cmd;
mod io;
mod marathon;
mod meta_cmd;
mod toolchain_cmd;
mod verify_cmd;

use anyhow::{bail, Result};
use bs_gen::{generate_case, Campaign};
use clap::Parser;
use cli::{parse_modes, Cli, Command};
use toolchain_cmd::{resolve_runner_config, run_toolchain_cmd};

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Emit {
            campaign,
            seed,
            dump_ast_json,
            stats,
        } => {
            let camp: Campaign = campaign.into();
            let unit = generate_case(camp, seed);
            if dump_ast_json {
                let Some(ref prog) = unit.program else {
                    bail!(
                        "campaign '{}' does not emit a typed Program AST",
                        camp.name()
                    );
                };
                println!("{}", serde_json::to_string_pretty(prog)?);
            } else if stats {
                let Some(st) = unit.ast_stats() else {
                    bail!(
                        "campaign '{}' does not emit AstStats",
                        camp.name()
                    );
                };
                println!("{}", serde_json::to_string_pretty(&st)?);
            } else {
                print!("{}", unit.render_standalone());
            }
            Ok(())
        }

        Command::Toolchain { action } => run_toolchain_cmd(action),

        Command::VerifyGen {
            tc,
            campaign,
            start_seed,
            count,
            workers,
            timeout,
            jobs,
            min_accept_pct,
            min_non_trap_pct,
        } => {
            let runner_cfg = resolve_runner_config(&tc, timeout, jobs)?;
            verify_cmd::run_verify_gen(
                runner_cfg,
                campaign.into(),
                start_seed,
                count,
                workers,
                min_accept_pct,
                min_non_trap_pct,
            )?;
            Ok(())
        }

        Command::Hunt {
            tc,
            campaign,
            start_seed,
            count,
            batch,
            workers,
            modes,
            timeout,
            jobs,
            out,
            resume,
            max_reduce_calls,
            no_reduce,
        } => {
            let runner_cfg = resolve_runner_config(&tc, timeout, jobs)?;
            let parsed_modes = parse_modes(&modes)?;
            hunt_cmd::run_hunt(
                runner_cfg,
                campaign.into(),
                start_seed,
                count,
                batch,
                workers,
                parsed_modes,
                out,
                resume,
                max_reduce_calls,
                no_reduce,
            )
        }

        Command::HuntEmi {
            tc,
            start_seed,
            count,
            variants,
            workers,
            modes,
            timeout,
            jobs,
            out,
            resume,
            max_reduce_calls,
            no_reduce,
        } => {
            let runner_cfg = resolve_runner_config(&tc, timeout, jobs)?;
            let parsed_modes = parse_modes(&modes)?;
            hunt_cmd::run_hunt_emi(
                runner_cfg,
                start_seed,
                count,
                variants,
                workers,
                parsed_modes,
                out,
                resume,
                max_reduce_calls,
                no_reduce,
            )
        }

        Command::HuntMeta {
            tc,
            source,
            start_seed,
            count,
            workers,
            modes,
            no_two_pkg,
            corpus_dir,
            max_corpus,
            timeout,
            jobs,
            out,
            resume,
            max_reduce_calls,
            no_reduce,
        } => {
            let runner_cfg = resolve_runner_config(&tc, timeout, jobs)?;
            let parsed_modes = parse_modes(&modes)?;
            meta_cmd::run_hunt_meta(
                runner_cfg,
                source,
                start_seed,
                count,
                workers,
                parsed_modes,
                !no_two_pkg,
                corpus_dir,
                max_corpus,
                out,
                resume,
                max_reduce_calls,
                no_reduce,
            )
        }

        Command::HuntInc {
            tc,
            start_seed,
            count,
            edits,
            workers,
            modes,
            check_dev_run,
            timeout,
            jobs,
            out,
            resume,
            no_reduce,
        } => {
            let runner_cfg = resolve_runner_config(&tc, timeout, jobs)?;
            let parsed_modes = parse_modes(&modes)?;
            hunt_cmd::run_hunt_inc(
                runner_cfg,
                start_seed,
                count,
                edits,
                workers,
                parsed_modes,
                check_dev_run,
                out,
                resume,
                no_reduce,
            )
        }

        Command::HuntBlowup {
            tc,
            families,
            also_build_ir,
            rss_limit_mb,
            time_limit_ms,
            timeout,
            jobs,
            out,
        } => {
            let runner_cfg = resolve_runner_config(&tc, timeout, jobs)?;
            blowup::run_hunt_blowup(
                runner_cfg,
                families,
                also_build_ir,
                rss_limit_mb,
                time_limit_ms,
                out,
            )?;
            Ok(())
        }

        Command::HuntCorpus(args) => corpus_cmd::run_hunt_corpus(args),

        Command::Marathon(args) => marathon::run_marathon(*args),

        Command::Reduce {
            tc,
            input,
            modes,
            kind,
            sig,
            max_reduce_calls,
            timeout,
            jobs,
            out_blood,
            out_json,
        } => {
            let runner_cfg = resolve_runner_config(&tc, timeout, jobs)?;
            hunt_cmd::run_offline_reduce(
                runner_cfg,
                input,
                modes,
                kind,
                sig,
                max_reduce_calls,
                out_blood,
                out_json,
            )
        }
    }
}
