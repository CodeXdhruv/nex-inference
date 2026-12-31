#include "model/layer.h"
#include "model/loader.h"

namespace eng {

std::unique_ptr<Mixer> load_short_conv(Loader& f, const Arch&, const Hparams&, uint32_t) {
    f.fail("short convolution layers are not supported");
    return nullptr;
}

} // namespace eng
