#pragma once

namespace eng::app {

// `nex serve` and nex_server: runs until SIGINT or SIGTERM. argv[first...] are options and the model.
int serve_command(int argc, char** argv, int first);

} // namespace eng::app
