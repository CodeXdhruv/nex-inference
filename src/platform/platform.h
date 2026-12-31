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

// Gives back the memory of all pages that lie completely inside [p, p + size) of a mapped file. The data
// stays readable; it comes from the file again when it is needed.
void release_file_pages(const void* p, size_t size);

// Zeroed memory straight from the system, in large pages where possible, or nullptr. `size` is rounded up.
void* alloc_pages(size_t& size);
void free_pages(void* p, size_t size);

// Memory that is free, or can be made so by dropping cached files, for this process and the container it is in.
uint64_t available_memory();

uint64_t now_ns();
uint32_t cpu_count();
uint32_t physical_cores(); // without hyperthreads, and not more than this process may use

} // namespace eng::platform
