#include "model/layer.h"
#include "model/loader.h"

namespace eng {

std::unique_ptr<Ffn> load_moe(Loader& f, const Arch&, const Hparams&, uint32_t) {
    f.fail("mixture-of-experts layers are not supported");
    return nullptr;
}

} // namespace eng
