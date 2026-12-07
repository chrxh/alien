#include "CommandLineParser.h"

#include <CLI/CLI.hpp>

#include <Base/Resources.h>

std::optional<int> CommandLineParser::parse(CommandLineArguments& arguments, int argc, char** argv)
{
    CLI::App app{"Command-line interface for ALIEN v" + Const::ProgramVersion};

    app.add_option("-i", arguments.inputFilename, "Specifies the name of the input file for the simulation to run.");
    app.add_option("-o", arguments.outputFilename, "Specifies the name of the output file for the simulation.");
    app.add_option("--duration-seconds", arguments.durationSeconds, "Stops the simulation loop after N wall-clock seconds, checked between GPU batches.")
        ->check(CLI::PositiveNumber);
    auto recording = app.add_option("--record-dir", arguments.recordingDirectory, "Creates a new directory for streamed statistics and checkpoints.");
    recording->check(CLI::NonexistentPath);
    app.add_option("--stats-every", arguments.statisticsInterval, "Records statistics every N simulated steps (default: 100).")
        ->check(CLI::PositiveNumber)->needs(recording);
    app.add_option("--checkpoint-every", arguments.checkpointInterval, "Saves a checkpoint every N simulated steps. Requires --record-dir.")
        ->check(CLI::PositiveNumber)->needs(recording);
    app.add_option("--keep-checkpoints", arguments.keepCheckpoints, "Retains the latest N periodic checkpoints (default: 3).")
        ->check(CLI::Range(1u, CommandLineArguments::MAX_RETAINED_CHECKPOINTS))->needs(recording);
    app.add_option(
        "-t",
        arguments.timesteps,
        "The number of time steps to be calculated. If it is not specified, the simulation runs until it is stopped with Q or Ctrl+C, which writes the "
        "output file as well.");
    app.add_option("-u,--user", arguments.userName, "The name of the user to log in to the alien server with. Requires a password to be given via -p.");
    app.add_option("-p,--password", arguments.password, "The password of the user given via -u.");
    app.add_option(
        "--upload-name",
        arguments.uploadName,
        "Enables the periodic upload of the running simulation to the alien server and specifies the base name under which it is uploaded. The final name "
        "is the base name followed by a consecutive number. The uploads are stored in the private workspace of the user given via -u and require "
        "--upload-interval to be given as well.");
    app.add_option(
        "--upload-interval", arguments.uploadInterval, "The number of minutes between two periodic uploads. Requires --upload-name to be given as well.");
    app.add_flag(
        "-d,--debug",
        arguments.debugMode,
        "Enables debug mode: this bypasses CUDA graphs and synchronizes after every kernel, so the simulation runs slower than normal but each kernel can "
        "be measured and traced individually. Two files are written: '"
            + Const::ProfileFilename.string() + "' holds the accumulated wall-clock time per kernel and '" + Const::TraceFilename.string()
            + "' holds the last kernel calls, which locates a kernel that hangs or triggers a driver timeout as the entry that is still marked as "
              "running.");
    app.add_flag(
        "--plain",
        arguments.plainOutput,
        "Disables colors, the banner and the live status panel and prints plain lines instead. This is switched on automatically when the output is "
        "redirected. With -t and no recording, uploads, or duration limit, the steps execute in a single run for measuring the TPS.");
    app.add_flag(
        "--no-count-as-active",
        arguments.noCountAsActive,
        "Excludes this run from the number of active simulators shown in the browser of the graphical program. Otherwise it reports to the alien server "
        "every 5 minutes, also without a login, unless 'Count me as active' is disabled in the network settings of the graphical program.");

    try {
        app.parse(argc, argv);
        if (recording->count() != 0 && arguments.recordingDirectory.empty())
        {
            throw CLI::ValidationError("--record-dir", "A nonempty directory is required.");
        }
    } catch (CLI::ParseError const& e) {
        return app.exit(e);
    }
    return std::nullopt;
}
