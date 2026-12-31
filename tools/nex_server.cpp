// The server alone, for machines that need nothing else. `nex serve` is the same.
#include "app/commands.h"

int main(int argc, char** argv) {
    return eng::app::serve_command(argc, argv, 1);
}
