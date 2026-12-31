#include "model/layer.h"
#include "model/loader.h"

namespace eng {

std::unique_ptr<Mixer> load_gated_delta(Loader& f, const Arch&, const Hparams&, uint32_t) {
    f.fail("gated delta net layers are not supported");
    return nullptr;
}

} // namespace eng
