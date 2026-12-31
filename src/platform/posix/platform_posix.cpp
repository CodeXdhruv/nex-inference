#include "platform/platform.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sched.h>
#endif

namespace eng::platform {

namespace {

// What follows `key` at the start of a line in a small text file, or an empty string.
std::string read_value(const std::string& dir, const char* name, const char* key) {
    std::string value;
    if (std::FILE* f = std::fopen((dir + name).c_str(), "r")) {
        char line[4096];
        while (value.empty() && std::fgets(line, sizeof(line), f) != nullptr) {
            if (std::strncmp(line, key, std::strlen(key)) == 0) {
                value = line + std::strlen(key);
                value.erase(std::min(value.find('\n'), value.size()));
            }
        }
        std::fclose(f);
    }
    return value;
}

uint64_t read_number(const std::string& dir, const char* name, const char* key) {
    return std::strtoull(read_value(dir, name, key).c_str(), nullptr, 10);
}

} // namespace

MappedFile::~MappedFile() {
    close();
}

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data(other.data), size(other.size), fd(other.fd) {
    other.data = nullptr;
    other.size = 0;
    other.fd = -1;
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        close();
        data = other.data;
        size = other.size;
        fd = other.fd;
        other.data = nullptr;
        other.size = 0;
        other.fd = -1;
    }
    return *this;
}

void MappedFile::close() {
    if (data != nullptr && size > 0) {
        ::munmap(const_cast<uint8_t*>(data), size);
    }
    if (fd >= 0) {
        ::close(fd);
    }
    data = nullptr;
    size = 0;
    fd = -1;
}

bool map_file_readonly(const char* path, MappedFile& out, std::string& err) {
    out.close();

    if (path == nullptr || path[0] == '\0') {
        err = "empty file path";
        return false;
    }

    int fd = ::open(path, O_RDONLY);
    if (fd < 0) {
        err = std::string("open failed: ") + std::strerror(errno);
        return false;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        err = std::string("fstat failed: ") + std::strerror(errno);
        ::close(fd);
        return false;
    }

    if (!S_ISREG(st.st_mode)) {
        err = "path is not a regular file";
        ::close(fd);
        return false;
    }

    if (st.st_size <= 0) {
        err = "file is empty";
        ::close(fd);
        return false;
    }

    size_t file_size = static_cast<size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
        err = std::string("mmap failed: ") + std::strerror(errno);
        ::close(fd);
        return false;
    }

    out.data = static_cast<const uint8_t*>(ptr);
    out.size = file_size;
    out.fd = fd;
    return true;
}

void release_file_pages(const void* p, size_t size) {
    const uintptr_t page = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
    const uintptr_t begin = (reinterpret_cast<uintptr_t>(p) + page - 1) / page * page;
    const uintptr_t end = (reinterpret_cast<uintptr_t>(p) + size) / page * page;
    if (begin < end) {
        ::madvise(reinterpret_cast<void*>(begin), end - begin, MADV_DONTNEED);
    }
}

void* alloc_pages(size_t& size) {
    constexpr size_t kLarge = size_t{2} << 20;
    if (size > SIZE_MAX - 2 * kLarge) {
        return nullptr;
    }
    size = (size + kLarge - 1) / kLarge * kLarge;
    // Only addresses that are multiples of kLarge can get large pages, so map more and cut it to size.
    void* p = ::mmap(nullptr, size + kLarge, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        return nullptr;
    }
    uint8_t* begin = static_cast<uint8_t*>(p);
    const size_t before = (kLarge - reinterpret_cast<uintptr_t>(p) % kLarge) % kLarge;
    if (before != 0) {
        ::munmap(begin, before);
    }
    begin += before;
    ::munmap(begin + size, kLarge - before);
#if defined(MADV_HUGEPAGE)
    ::madvise(begin, size, MADV_HUGEPAGE);
#endif
    return begin;
}

void free_pages(void* p, size_t size) {
    ::munmap(p, size);
}

uint64_t available_memory() {
    const std::string proc = "/proc/";
    uint64_t available = read_number(proc, "meminfo", "MemAvailable:") * 1024;
    if (available == 0) { // not Linux
        const long pages = ::sysconf(_SC_PHYS_PAGES);
        return pages > 0 ? static_cast<uint64_t>(pages) * static_cast<uint64_t>(::sysconf(_SC_PAGESIZE)) / 2 : 0;
    }
    // Control groups, version 2: each one on the way to the root may have a limit.
    std::string group = "/sys/fs/cgroup";
    const size_t root = group.size();
    for (group += read_value(proc, "self/cgroup", "0::"); group.size() > root; group.erase(group.rfind('/'))) {
        if (const uint64_t limit = read_number(group, "/memory.max", ""); limit != 0) { // "max" reads as 0
            const uint64_t used = read_number(group, "/memory.current", "");
            const uint64_t cached = read_number(group, "/memory.stat", "inactive_file ") + read_number(group, "/memory.stat", "active_file ");
            available = std::min(available, limit - std::min(limit, used - std::min(used, cached)));
        }
    }
    return available;
}

uint64_t now_ns() {
    struct timespec ts{};
    if (::clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
           static_cast<uint64_t>(ts.tv_nsec);
}

uint32_t cpu_count() {
    long n = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (n <= 0) {
        return 1;
    }
    return static_cast<uint32_t>(n);
}

uint32_t physical_cores() {
    uint32_t cores = 0;
#if defined(__APPLE__)
    int32_t n = 0;
    size_t size = sizeof(n);
    if (::sysctlbyname("hw.physicalcpu", &n, &size, nullptr, 0) == 0 && n > 0) {
        cores = static_cast<uint32_t>(n);
    }
#elif defined(__linux__)
    // A core is counted at the first of its threads.
    cpu_set_t usable;
    CPU_ZERO(&usable);
    if (::sched_getaffinity(0, sizeof(usable), &usable) != 0) {
        return cpu_count();
    }
    cpu_set_t counted;
    CPU_ZERO(&counted);
    for (uint32_t i = 0; i < CPU_SETSIZE; ++i) {
        if (!CPU_ISSET(i, &usable)) {
            continue;
        }
        char path[96];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/topology/thread_siblings_list", i);
        unsigned first = i;
        if (std::FILE* f = std::fopen(path, "r"); f != nullptr) {
            if (std::fscanf(f, "%u", &first) != 1 || first >= CPU_SETSIZE) {
                first = i;
            }
            std::fclose(f);
        }
        if (!CPU_ISSET(first, &counted)) {
            CPU_SET(first, &counted);
            ++cores;
        }
    }
#endif
    return cores != 0 ? cores : cpu_count();
}

} // namespace eng::platform
