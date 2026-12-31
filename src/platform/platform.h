#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace eng::platform {

struct MappedFile {
    const uint8_t* data = nullptr;
    size_t size = 0;
    int fd = -1;

    MappedFile() = default;
    ~MappedFile();

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    bool valid() const { return data != nullptr; }
    void close();
};

bool map_file_readonly(const char* path, MappedFile& out, std::string& err);
uint64_t now_ns();
uint32_t cpu_count();
uint32_t physical_cores(); // without hyperthreads, and not more than this process may use

} // namespace eng::platform
